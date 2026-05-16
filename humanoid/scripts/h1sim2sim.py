# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2024 Beijing RobotEra TECHNOLOGY CO.,LTD. All rights reserved.

"""
H1 sim-to-sim: deploy a trained Isaac Gym policy in MuJoCo.

Usage:
    python h1sim2sim.py --load_model /path/to/policy_jit.pt

Prerequisites:
    - Export the policy to TorchScript via get_inference_policy:
        policy = ppo_runner.get_inference_policy()
        traced = torch.jit.trace(policy, torch.randn(1, 615).to('cuda:0'))
        torch.jit.save(traced, 'policy_jit.pt')
    - Requires: mujoco, mujoco_viewer, scipy, tqdm
"""

import math
import os
import time
import numpy as np
import mujoco
import mujoco_viewer
from tqdm import tqdm
from collections import deque
from scipy.spatial.transform import Rotation as R
import torch

LEGGED_GYM_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))


class cmd:
    """Velocity commands sent to the policy (same as training command ranges)."""
    vx = 0.4   # forward velocity [m/s]
    vy = 0.0   # lateral velocity [m/s]
    dyaw = 0.0 # yaw angular velocity [rad/s]


def quaternion_to_euler_array(quat):
    """Convert [x, y, z, w] quaternion to [roll, pitch, yaw] array."""
    x, y, z, w = quat
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_x = np.arctan2(t0, t1)
    t2 = +2.0 * (w * y - z * x)
    t2 = np.clip(t2, -1.0, 1.0)
    pitch_y = np.arcsin(t2)
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = np.arctan2(t3, t4)
    return np.array([roll_x, pitch_y, yaw_z])


def get_obs(data):
    """Extract observation from MuJoCo data.

    Returns: (q, dq, quat, v, omega, gvec)
        q:      all joint positions (free joint + actuated)
        dq:     all joint velocities
        quat:   base orientation [x, y, z, w]
        v:      base linear velocity in body frame
        omega:  angular velocity in body frame
        gvec:   projected gravity vector in body frame
    """
    q = data.qpos.astype(np.double)
    dq = data.qvel.astype(np.double)
    # Sensor 'orientation' from framequat → [w, x, y, z], reorder to [x, y, z, w]
    quat = data.sensor('orientation').data[[1, 2, 3, 0]].astype(np.double)
    r = R.from_quat(quat)
    v = r.apply(data.qvel[:3], inverse=True).astype(np.double)  # world → body frame
    omega = data.sensor('angular-velocity').data.astype(np.double)
    gvec = r.apply(np.array([0., 0., -1.]), inverse=True).astype(np.double)
    return (q, dq, quat, v, omega, gvec)


def pd_control(target_q, q, kp, target_dq, dq, kd):
    """Standard PD controller: returns torque = kp * pos_err + kd * vel_err."""
    return (target_q - q) * kp + (target_dq - dq) * kd


def run_mujoco(policy, cfg, device):
    """Main MuJoCo simulation loop.

    Args:
        policy: TorchScript JIT-compiled policy (callable).
        cfg:    Configuration object (H1Sim2SimCfg).
        device: torch device ('cuda:0' or 'cpu').
    """
    # --- MuJoCo setup ---
    model = mujoco.MjModel.from_xml_path(cfg.sim_config.mujoco_model_path)
    model.opt.timestep = cfg.sim_config.dt
    data = mujoco.MjData(model)

    # Set initial joint pose to match training default (H1 has non-zero defaults)
    data.qpos[7:] = cfg.robot_config.default_dof_pos
    mujoco.mj_forward(model, data)


    viewer = mujoco_viewer.MujocoViewer(model, data)

    # --- State buffers ---
    target_q = cfg.robot_config.default_dof_pos.copy()
    action = np.zeros(cfg.env.num_actions, dtype=np.double)

    # Observation history for frame stacking
    hist_obs = deque()
    for _ in range(cfg.env.frame_stack):
        hist_obs.append(np.zeros([1, cfg.env.num_single_obs], dtype=np.double))

    count_lowlevel = 0
    last_render_time = time.time()
    render_interval = 1.0 / 30.0  # target 30 FPS
    wall_start = time.time()       # for real-time pacing

    # --- Main loop ---
    total_steps = int(cfg.sim_config.sim_duration / cfg.sim_config.dt)
    for _ in tqdm(range(total_steps), desc="Simulating H1 in MuJoCo"):

        # Get raw observations from MuJoCo
        q, dq, quat, v, omega, gvec = get_obs(data)

        # Extract only the actuated joint dimensions
        # qpos: [7 free-joint DOFs | 10 joint positions]
        # qvel: [6 free-joint DOFs  | 10 joint velocities]
        q_joints = q[-cfg.env.num_actions:]
        dq_joints = dq[-cfg.env.num_actions:]

        # Policy runs at 100 Hz (decimation=10 from 1000 Hz sim)
        if count_lowlevel % cfg.sim_config.decimation == 0:

            # Build single-frame observation (41 dims)
            obs = np.zeros([1, cfg.env.num_single_obs], dtype=np.float32)
            eu_ang = quaternion_to_euler_array(quat)
            eu_ang[eu_ang > math.pi] -= 2 * math.pi

            phase = count_lowlevel * cfg.sim_config.dt

            obs[0, 0] = math.sin(2 * math.pi * phase / cfg.rewards.cycle_time)
            obs[0, 1] = math.cos(2 * math.pi * phase / cfg.rewards.cycle_time)
            obs[0, 2] = cmd.vx * cfg.normalization.obs_scales.lin_vel
            obs[0, 3] = cmd.vy * cfg.normalization.obs_scales.lin_vel
            obs[0, 4] = cmd.dyaw * cfg.normalization.obs_scales.ang_vel
            # Joint positions relative to default pose (H1 defaults are non-zero)
            obs[0, 5:15] = (q_joints - cfg.robot_config.default_dof_pos) * cfg.normalization.obs_scales.dof_pos
            obs[0, 15:25] = dq_joints * cfg.normalization.obs_scales.dof_vel
            obs[0, 25:35] = action  # previous action
            obs[0, 35:38] = omega * cfg.normalization.obs_scales.ang_vel
            obs[0, 38:41] = eu_ang * cfg.normalization.obs_scales.quat

            obs = np.clip(obs, -cfg.normalization.clip_observations, cfg.normalization.clip_observations)

            # Update observation history (FIFO)
            hist_obs.append(obs)
            hist_obs.popleft()

            # Stack frames: [1, num_observations]
            policy_input = np.zeros([1, cfg.env.num_observations], dtype=np.float32)
            for i in range(cfg.env.frame_stack):
                start = i * cfg.env.num_single_obs
                end = (i + 1) * cfg.env.num_single_obs
                policy_input[0, start:end] = hist_obs[i][0, :]

            # Policy inference (deterministic)
            action[:] = policy(torch.tensor(policy_input, device=device))[0].cpu().detach().numpy()
            action = np.clip(action, -cfg.normalization.clip_actions, cfg.normalization.clip_actions)

            # Scale action to target joint position (matching training: target = action*scale + default_dof_pos)
            target_q = action * cfg.control.action_scale + cfg.robot_config.default_dof_pos

        # --- PD control at 1000 Hz ---
        target_dq = np.zeros(cfg.env.num_actions, dtype=np.double)
        tau = pd_control(target_q, q_joints, cfg.robot_config.kps,
                         target_dq, dq_joints, cfg.robot_config.kds)
        tau = np.clip(tau, -cfg.robot_config.tau_limit, cfg.robot_config.tau_limit)

        # Apply torques and step physics
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        count_lowlevel += 1

        # Render at target FPS (don't block simulation speed)
        now = time.time()
        if now - last_render_time >= render_interval:
            if viewer.is_alive:
                viewer.render()
                last_render_time = now
            else:
                break

        # Real-time pacing: sleep if simulation is ahead of wall clock
        expected_wall = count_lowlevel * cfg.sim_config.dt
        elapsed = time.time() - wall_start
        if elapsed < expected_wall:
            time.sleep(expected_wall - elapsed)

    viewer.close()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='H1 sim-to-sim: deploy trained policy in MuJoCo.')
    parser.add_argument('--load_model', type=str, required=True,
                        help='Path to the TorchScript JIT policy model (.pt)')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Custom MuJoCo XML path (default: resources/robots/h1/scene.xml)')
    args = parser.parse_args()

    class H1Sim2SimCfg:
        """Standalone sim-to-sim config for H1 robot."""
        class sim_config:
            mujoco_model_path = args.model_path or f'{LEGGED_GYM_ROOT_DIR}/resources/robots/h1/scene_mujoco.xml'
            sim_duration = 60.0
            dt = 0.001
            decimation = 10

        class env:
            num_actions = 10
            frame_stack = 15
            num_single_obs = 41
            num_observations = 15 * 41  # frame_stack * num_single_obs

        class rewards:
            cycle_time = 0.64

        class normalization:
            class obs_scales:
                lin_vel = 1.0
                ang_vel = 1.0
                dof_pos = 1.0
                dof_vel = 0.05
                quat = 1.0
            clip_observations = 18.0
            clip_actions = 18.0

        class control:
            action_scale = 0.25

        class robot_config:
            # PD gains: L yaw, L roll, L pitch, L knee, L ankle, R yaw, R roll, R pitch, R knee, R ankle
            kps = np.array([200, 200, 200, 300, 40, 200, 200, 200, 300, 40], dtype=np.double)
            kds = np.array([5, 5, 5, 6, 2, 5, 5, 5, 6, 2], dtype=np.double)
            tau_limit = np.array([200, 200, 200, 300, 40, 200, 200, 200, 300, 40], dtype=np.double)
            default_dof_pos = np.array([0.0, 0.0, -0.4, 0.8, -0.4, 0.0, 0.0, -0.4, 0.8, -0.4], dtype=np.double)

    # Auto-detect device: CUDA if available, else CPU
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    policy = torch.jit.load(args.load_model, map_location=device)
    run_mujoco(policy, H1Sim2SimCfg(), device)
