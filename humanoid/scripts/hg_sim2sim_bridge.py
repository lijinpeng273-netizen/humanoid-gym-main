# -*- coding: utf-8 -*-
"""
hg_sim2sim_bridge.py — 10-DOF Humanoid-Gym 策略桥接层（H1 机器人）
======================================================================
本文件是 hg_sim2sim.py（纯仿真）和 hg_policy_controller.py（sim2real）
公用的核心桥接层，负责：
  · 10 关节（仅腿部、无躯干/手臂）的 MuJoCo 关节地址解析
  · 41 维单帧观测 + 15 帧历史 → 615 维策略输入
  · 欧拉角（roll/pitch/yaw）替代投影重力 —— 这是和 Isaac Lab 19-DOF 桥接层的最大区别
  · PD 力矩控制（训练侧 Kp/Kd 与训练完全一致）
  · 动作延迟缓冲区（可选，用于 domain randomization 复现）
  · 步态相位计算

===== sim2sim 与 sim2real 共用注意事项 =====
1. 关节读取：必须通过 mj_name2id 查询地址后从 qpos/qvel 读取，不能从 sensordata 读。
   10 电机版本的 h1.xml 只有 7 个 sensor 元素（4 个 framequat + 3 个 gyro），
   不包含关节位置/速度传感器。

2. 观测使用欧拉角而非投影重力：humanoid-gym (Isaac Gym) 训练时用的是
   get_euler_xyz() 计算基座姿态，后续观测使用 [roll, pitch, yaw] 三个值。
   Isaac Lab 的 19-DOF 桥接层使用的是 projected_gravity（3 维向量），
   两者不可互换。

3. 步态相位：左右腿共用同一个相位（phase = t / cycle_time），不是左右腿独立相位。
   训练时 H1FreeEnv 就是这么计算的。

4. 降采样（Decimation）：策略每 10 个物理步（0.01s）推理一次，每次推理输出
   10 维 action，转为 PD 目标位置后连续 10 个物理步都用同一个目标值做 PD 控制。
"""

from __future__ import annotations

import argparse
import math
import os
import time

import mujoco
import mujoco_viewer
import numpy as np
import torch
from tqdm import tqdm


# =====================================================================
# 从 hg_config.py 导入所有配置常量
# =====================================================================
# 【说明】为方便集中管理，所有与训练配置相关的常数（维度、关节名称、
# PD 增益、归一化缩放、物理时序等）都已迁移到 hg_config.py。
# 需要修改策略路径或部署参数时，只需编辑 hg_config.py 一处。
# =====================================================================
from hg_config import (
    HG_NUM_ACTION,
    HG_NUM_OBS_PER_STEP,
    HG_ACTOR_OBS_HISTORY_LENGTH,
    HG_POLICY_INPUT_DIM,
    HG_JOINT_NAMES,
    HG_DEFAULT_DOF_POS,
    HG_KPS,
    HG_KDS,
    HG_KP_SCALE,
    HG_KD_SCALE,
    HG_TAU_LIMIT,
    LIN_VEL_SCALE,
    ANG_VEL_SCALE,
    DOF_POS_SCALE,
    DOF_VEL_SCALE,
    QUAT_SCALE,
    CLIP_OBSERVATIONS,
    CLIP_ACTIONS,
    DECIMATION,
    POLICY_DT,
    SIMULATE_DT,
    ACTION_SCALE,
    CYCLE_TIME,
    WARMUP_STEPS,
    VEL_X_MAX, VEL_X_MIN,
    VEL_Y_MAX, VEL_Y_MIN,
    VEL_YAW_MAX, VEL_YAW_MIN,
)


# =====================================================================
# ActionDelayBuffer —— 环形缓冲区，模拟训练时的动作延迟
# =====================================================================
# 训练时 H1FreeEnv.step() 会对每个环境独立采样一个延迟步数，
# 然后用混合策略：action = (1-delay)*new_action + delay*prev_action。
# 这里用环形缓冲区实现同样的效果。
# 注意：sim2sim 默认不启用延迟，需通过 set_action_delay() 手动开启。
# =====================================================================

class ActionDelayBuffer:
    """环形缓冲区，按固定步数延迟动作。"""

    def __init__(self, min_delay=0, max_delay=0, num_actions=10):
        self.min_delay = min_delay
        self.max_delay = max_delay
        self._rng = np.random.RandomState(42)   # 固定种子，确保可复现
        # 每个 episode 随机选一个延迟值，定死
        self._fixed_delay = (
            self._rng.randint(min_delay, max_delay + 1) if max_delay > 0 else 0
        )
        self._size = max_delay + 1 if max_delay > 0 else 1
        self._buffer = [np.zeros(num_actions, dtype=np.float64) for _ in range(self._size)]
        self._idx = 0

    def compute(self, action):
        """存入当前动作，返回延迟后的动作。"""
        if self.max_delay <= 0:
            return action.copy()
        self._buffer[self._idx][:] = action
        return_idx = (self._idx - self._fixed_delay) % self._size
        result = self._buffer[return_idx]
        self._idx = (self._idx + 1) % self._size
        return result

    def reset(self):
        """重置：重新采样延迟值并清空缓冲区（episode 切换时调用）。"""
        self._fixed_delay = (
            self._rng.randint(self.min_delay, self.max_delay + 1) if self.max_delay > 0 else 0
        )
        for buf in self._buffer:
            buf[:] = 0.0
        self._idx = 0


# =====================================================================
# HG10PolicyBridge —— 10-DOF humanoid-gym 策略桥接类
# =====================================================================
# 这个类同时被 hg_sim2sim.py 和 hg_policy_controller.py 使用：
#
#   【sim2sim 用法】hg_sim2sim.py 直接调用 bridge.step()，
#   桥接层内部走完"观测→推理→PD→10个物理步"的完整流程。
#   在 sim2sim 场景下，Bridge 掌握了 mj_model/mj_data 的所有权。
#
#   【sim2real 用法】hg_policy_controller.py 不依赖 MuJoCo 实例，
#   而是用 DDS 从仿真/实机读取低状态。它自己实现观测构建（build_obs）
#   和 lowcmd 打包，不直接使用 Bridge 的 step() 方法。
#   Bridge 中的 compute_pd_torque() 是预留的"外置 PD"接口，但目前
#   sim2real 走的是位置模式（在 lowcmd 中设置 q/kp/kd）。
#
# =====================================================================

class HG10PolicyBridge:
    """10-DOF humanoid-gym 策略桥接。

    职责：
    - 通过 mj_name2id 查询关节地址（对 XML 关节顺序不敏感）
    - 构建 41 维单帧观测（欧拉角版本，非投影重力）
    - 维护 15 帧滚动历史 = 615 维策略输入
    - PD 力矩控制
    - 可选的 action delay 模拟
    - 步态相位计算
    """

    def __init__(self, mj_model, mj_data, policy_path, task_type="walk"):
        """
        参数:
            mj_model: mujoco.MjModel（10 电机版本的 h1.xml）
            mj_data: mujoco.MjData
            policy_path: TorchScript 策略文件路径 (.pt)
        """
        self.mj_model = mj_model
        self.mj_data = mj_data

        # 校验执行器数量：本桥接层只能处理 10 关节模型
        if mj_model.nu != HG_NUM_ACTION:
            raise RuntimeError(
                f"HG10PolicyBridge 期望 {HG_NUM_ACTION} 个执行器，"
                f"但 MuJoCo 模型有 {mj_model.nu} 个"
            )

        # 加载 TorchScript 策略
        if not os.path.isfile(policy_path):
            raise FileNotFoundError(f"策略文件未找到: {policy_path}")
        self.policy = torch.jit.load(policy_path, map_location="cpu")
        self.policy.eval()
        print(f"[HG10PolicyBridge] 已加载策略: {policy_path}")

        # 按名称查询 10 个关节在 qpos/qvel 中的地址
        # 【重要】不能用固定索引，不同 MJCF 文件的关节顺序可能不同
        self._qpos_adrs, self._qvel_adrs = self._get_joint_addresses()
        print(f"[HG10PolicyBridge] 关节地址已解析: "
              f"qpos={self._qpos_adrs.tolist()}, qvel={self._qvel_adrs.tolist()}")

        # 运行时状态
        self.action = np.zeros(HG_NUM_ACTION, dtype=np.float64)  # 上一帧策略输出
        self.command_vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)  # [vx, vy, dyaw]
        self.episode_length_buf = 0    # 策略步数计数器
        self._step_counter = 0         # 物理步子计数器（用于 compute_pd_torque 的节拍判断）

        # 15 帧滚动观测历史 = 615 维
        self.obs_history = np.zeros(HG_POLICY_INPUT_DIM, dtype=np.float32)

        # 步态相位（左右腿共用，与训练一致）
        self.gait_phase = 0.0

        # 动作延迟（默认关闭）
        self.action_buffer = None
        self.action_delay_enable = False

        # 缓存执行器的力矩限制（用于 PD 输出裁剪）
        self._act_forcerange = mj_model.actuator_forcerange[:HG_NUM_ACTION, :].copy().astype(np.float64)
        self._act_forcelimited = mj_model.actuator_forcelimited[:HG_NUM_ACTION].copy()

        # 初始化为默认站立姿态
        self.reset_to_default_pose()

    # ── 动作延迟配置 ────────────────────────────────────────────────

    def set_action_delay(self, min_delay=0, max_delay=0):
        """开启/关闭动作延迟（在启动前调用）。"""
        if max_delay > 0:
            self.action_delay_enable = True
            self.action_buffer = ActionDelayBuffer(min_delay, max_delay, HG_NUM_ACTION)
            print(f"[HG10PolicyBridge] 动作延迟已开启: min={min_delay}, max={max_delay}")
        else:
            self.action_delay_enable = False
            self.action_buffer = None
            print("[HG10PolicyBridge] 动作延迟已关闭")

    # ── 关节地址解析 ────────────────────────────────────────────────

    def _get_joint_addresses(self):
        """通过 mj_name2id 查询 10 个关节在 qpos/qvel 中的索引。

        为什么必须按名字查：
        MuJoCo 的 qpos/qvel 前 7 维是 floating base (3 位置 + 4 四元数 / 6 速度)。
        10 个关节的索引从 7/6 开始。不同版本的 MJCF 如果修改了关节顺序，
        固定偏移会静默读错数据。

        返回:
            qpos_adrs: 每个关节在 qpos 中的索引（10 维）
            qvel_adrs: 每个关节在 qvel 中的索引（10 维）
        """
        qpos_adrs = []
        qvel_adrs = []
        for name in HG_JOINT_NAMES:
            joint_id = mujoco.mj_name2id(
                self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, name
            )
            if joint_id < 0:
                raise RuntimeError(f"关节在 MuJoCo 模型中未找到: {name}")
            qpos_adrs.append(self.mj_model.jnt_qposadr[joint_id])
            qvel_adrs.append(self.mj_model.jnt_dofadr[joint_id])
        return np.array(qpos_adrs), np.array(qvel_adrs)

    # ── IMU 与基座观测 ─────────────────────────────────────────────

    @staticmethod
    def quaternion_to_euler_array(quat):
        """将 [x, y, z, w] 四元数转为 [roll, pitch, yaw] 欧拉角。

        实现和 sim2sim_h1.py 以及 Isaac Gym 的 get_euler_xyz() 一致。
        注意：输入必须是 [x,y,z,w] 顺序！MuJoCo 的 framequat 是 [w,x,y,z]，
        需要在调用前转换顺序。
        """
        x, y, z, w = quat
        # roll (x-axis rotation)
        t0 = 2.0 * (w * x + y * z)
        t1 = 1.0 - 2.0 * (x * x + y * y)
        roll_x = np.arctan2(t0, t1)
        # pitch (y-axis rotation)
        t2 = 2.0 * (w * y - z * x)
        t2 = np.clip(t2, -1.0, 1.0)
        pitch_y = np.arcsin(t2)
        # yaw (z-axis rotation)
        t3 = 2.0 * (w * z + x * y)
        t4 = 1.0 - 2.0 * (y * y + z * z)
        yaw_z = np.arctan2(t3, t4)
        return np.array([roll_x, pitch_y, yaw_z], dtype=np.float64)

    def get_base_obs(self):
        """从 MuJoCo sensor 读取 IMU 数据：framequat → 欧拉角 + 陀螺仪。

        10 电机版本 h1.xml 只有 7 个 sensor 元素：
          - sensor("orientation").data → [w, x, y, z] (4 维 framequat)
          - sensor("angular-velocity").data → [wx, wy, wz] (3 维陀螺仪)

        【重要】不能通过 sensordata 读取关节状态，因为没有对应的传感器。

        返回:
            quat_xyzw: [x, y, z, w] 格式的四元数（给外部使用）
            gyro: 角速度 [wx, wy, wz]
            euler: [roll, pitch, yaw]（弧度，已包裹到 [-π, π]）
        """
        # 读取 framequat：MuJoCo 的 framequat 返回 [w, x, y, z]
        raw_quat = self.mj_data.sensor("orientation").data.copy().astype(np.float64)
        # 转成 [x, y, z, w] 用于欧拉角计算
        quat_xyzw = np.array([raw_quat[1], raw_quat[2], raw_quat[3], raw_quat[0]])
        gyro = self.mj_data.sensor("angular-velocity").data.copy().astype(np.float64)

        euler = self.quaternion_to_euler_array(quat_xyzw)
        # 角度包裹：大于 π 的值减去 2π，确保在 [-π, π] 范围内
        # 匹配 Isaac Gym 的 get_euler_xyz() 行为
        euler[euler > math.pi] -= 2.0 * math.pi

        return quat_xyzw, gyro, euler

    # ── 观测构建（必须与 H1FreeEnv.compute_observations 完全一致） ──

    def get_obs(self):
        """构建 41 维单帧观测并更新 615 维滚动历史。

        观测布局（41 维）:
          [0:2]   sin(2π·phase), cos(2π·phase)           —— 步态相位信号
          [2:5]   指令速度 × [LIN_VEL_SCALE, LIN_VEL_SCALE, ANG_VEL_SCALE]
          [5:15]  (关节位置 - 默认位置) × DOF_POS_SCALE     —— 10 个关节
          [15:25] 关节速度 × DOF_VEL_SCALE                 —— 10 个关节速度
          [25:35] 上一帧策略动作（裁剪后）                    —— 10 维 action
          [35:38] 基座角速度 × ANG_VEL_SCALE                —— 3 维陀螺仪
          [38:41] 基座欧拉角 × QUAT_SCALE                   —— roll/pitch/yaw

        【关键】使用欧拉角而不是投影重力！
        Isaac Lab 的 19-DOF 桥接层用投影重力（3 维向量），而
        humanoid-gym (Isaac Gym) 训练时用的是基座欧拉角。
        这是两个代码栈最根本的观测差异。
        """
        # 从 qpos/qvel 读取 10 个关节的当前状态
        # 注意：不能从 sensordata 读取，10 电机版本 h1.xml 没有关节传感器
        q = self.mj_data.qpos[self._qpos_adrs].copy()
        dq = self.mj_data.qvel[self._qvel_adrs].copy()

        # 从 IMU sensor 读取基座姿态和角速度
        _, gyro, euler = self.get_base_obs()

        # 步态相位 = episode_length * 0.01 / 0.64
        # 与训练时 H1FreeEnv._get_phase() 计算方式一致
        phase = self.episode_length_buf * POLICY_DT / CYCLE_TIME
        sin_pos = math.sin(2.0 * math.pi * phase)
        cos_pos = math.cos(2.0 * math.pi * phase)

        # 构建 41 维观测
        obs = np.zeros(HG_NUM_OBS_PER_STEP, dtype=np.float32)

        # [0:2] 步态相位
        obs[0] = sin_pos
        obs[1] = cos_pos

        # [2:5] 指令速度
        obs[2] = self.command_vel[0] * LIN_VEL_SCALE
        obs[3] = self.command_vel[1] * LIN_VEL_SCALE
        obs[4] = self.command_vel[2] * ANG_VEL_SCALE

        # [5:15] 关节位置相对于默认值的偏移
        obs[5:15] = (q - HG_DEFAULT_DOF_POS) * DOF_POS_SCALE

        # [15:25] 关节速度
        obs[15:25] = dq * DOF_VEL_SCALE

        # [25:35] 上一帧动作（裁剪后）
        # 训练时 H1FreeEnv.step() 会在存储动作前做 clip
        obs[25:35] = np.clip(self.action, -CLIP_ACTIONS, CLIP_ACTIONS)

        # [35:38] 角速度
        obs[35:38] = gyro * ANG_VEL_SCALE

        # [38:41] 欧拉角
        obs[38:41] = euler * QUAT_SCALE

        # 观测裁剪
        obs = np.clip(obs, -CLIP_OBSERVATIONS, CLIP_OBSERVATIONS)

        # 滚动更新 15 帧历史缓冲区
        self.obs_history = np.roll(self.obs_history, shift=-HG_NUM_OBS_PER_STEP)
        self.obs_history[-HG_NUM_OBS_PER_STEP:] = obs

        return np.clip(
            self.obs_history, -CLIP_OBSERVATIONS, CLIP_OBSERVATIONS
        )

    # ── PD 力矩控制 ───────────────────────────────────────────────

    def _pd_control(self, target_q, q, dq):
        """PD 力矩控制：tau = Kp * (target - pos) - Kd * vel。

        这是位置 PD 控制器，输出力矩。与训练时的力矩控制完全一致。
        输出会按执行器的 forcerange 做裁剪。
        """
        tau = (HG_KPS * HG_KP_SCALE) * (target_q - q) - (HG_KDS * HG_KD_SCALE) * dq
        # 如果执行器设了力矩限制，做裁剪
        for i in range(HG_NUM_ACTION):
            if self._act_forcelimited[i]:
                fmin, fmax = self._act_forcerange[i]
                tau[i] = np.clip(tau[i], fmin, fmax)
        return tau

    def _compute_desired_position(self, action):
        """将策略动作转为目标关节角。

        公式：target_q = action * ACTION_SCALE + DEFAULT_DOF_POS

        action 的 tanh 输出范围约为 [-1, 1]，乘以 ACTION_SCALE=0.25 后
        变为 [-0.25, 0.25]，即策略控制的是默认姿态附近的小范围偏移。
        """
        self._q_des = action * ACTION_SCALE + HG_DEFAULT_DOF_POS

    # ── 主步进（sim2sim 使用） ─────────────────────────────────────

    def step(self):
        """执行一个策略周期（1 次推理 + 10 次物理步进）。

        流程：
        1. 构建 615 维观测（含 15 帧滚动历史）
        2. 策略推理 → 10 维动作
        3. 预热：前 WARMUP_STEPS 步线性释放控制
        4. 可选的 action delay
        5. 降采样循环：连续 10 个物理子步用同一组 PD 目标力矩

        【重要】step() 内部已经调用了 mj_step()，调用方不要再额外步进。
        在 sim2sim 场景中，每次调用 step() 消耗 0.01s 仿真时间。
        """
        # 1. 观测 + 策略推理
        obs = self.get_obs()
        self.action[:] = (
            self.policy(torch.tensor(obs, dtype=torch.float32))
            .detach()
            .numpy()[:HG_NUM_ACTION]
        )
        self.action = np.clip(self.action, -CLIP_ACTIONS, CLIP_ACTIONS)

        # 2. 预热：前 50 步逐步释放策略控制
        if WARMUP_STEPS > 0 and self.episode_length_buf < WARMUP_STEPS:
            alpha = float(self.episode_length_buf) / float(WARMUP_STEPS)
            self.action *= alpha

        # 3. 可选的动作延迟
        if self.action_delay_enable and self.action_buffer is not None:
            physics_action = self.action_buffer.compute(self.action.copy())
        else:
            physics_action = self.action

        # 4. 计算目标关节位置
        self._compute_desired_position(physics_action)

        # 5. 降采样循环：10 个物理步用同一目标位置做 PD
        for _ in range(DECIMATION):
            q = self.mj_data.qpos[self._qpos_adrs].copy()
            dq = self.mj_data.qvel[self._qvel_adrs].copy()
            self.mj_data.ctrl[:] = self._pd_control(self._q_des, q, dq)
            mujoco.mj_step(self.mj_model, self.mj_data)

        # 更新计数器
        self.episode_length_buf += 1
        self._step_counter += 1

    def compute_pd_torque(self):
        """外部可调用的 PD 版本：按降采样率触发策略推理，每个子步返回 PD 力矩。

        用法（sim2real / 外部循环）：
          tau = bridge.compute_pd_torque()
          mj_data.ctrl[:] = tau
          mujoco.mj_step(mj_model, mj_data)

        这个方法不调用 mj_step()，由调用方控制步进时序。
        策略推理只在 _step_counter % DECIMATION == 0 时触发。

        返回: (10,) np.array PD 力矩
        """
        # 策略推理（仅降采样时刻触发）
        if self._step_counter % DECIMATION == 0:
            obs = self.get_obs()
            self.action[:] = (
                self.policy(torch.tensor(obs, dtype=torch.float32))
                .detach()
                .numpy()[:HG_NUM_ACTION]
            )
            self.action = np.clip(self.action, -CLIP_ACTIONS, CLIP_ACTIONS)

            if WARMUP_STEPS > 0 and self.episode_length_buf < WARMUP_STEPS:
                alpha = float(self.episode_length_buf) / float(WARMUP_STEPS)
                self.action *= alpha

            if self.action_delay_enable and self.action_buffer is not None:
                physics_action = self.action_buffer.compute(self.action.copy())
            else:
                physics_action = self.action

            self._compute_desired_position(physics_action)
            self.episode_length_buf += 1

        self._step_counter += 1

        # 用最新传感器数据计算 PD 力矩
        q = self.mj_data.qpos[self._qpos_adrs].copy()
        dq = self.mj_data.qvel[self._qvel_adrs].copy()
        return self._pd_control(self._q_des, q, dq)

    # ── 步态相位 ──────────────────────────────────────────────────

    def _calculate_gait_phase(self):
        """更新步态相位（左右腿共用同一相位，匹配训练）。"""
        self.gait_phase = (self.episode_length_buf * POLICY_DT / CYCLE_TIME) % 1.0

    # ── 指令速度 ──────────────────────────────────────────────────

    def adjust_command_vel(self, idx, increment):
        """调整指令速度，按配置限幅。"""
        limits = [
            (VEL_X_MIN, VEL_X_MAX),
            (VEL_Y_MIN, VEL_Y_MAX),
            (VEL_YAW_MIN, VEL_YAW_MAX),
        ]
        self.command_vel[idx] += increment
        lo, hi = limits[idx]
        self.command_vel[idx] = np.clip(self.command_vel[idx], lo, hi)

    # ── 重置 ──────────────────────────────────────────────────────

    def reset_to_default_pose(self):
        """将 MuJoCo 状态重置为默认站立姿态并填充观测历史。

        重置内容：
        - floating base：位置 (0, 0, 1.0)，姿态单位四元数 (w=1)
        - 10 个关节：设为 HG_DEFAULT_DOF_POS
        - 所有速度归零
        - 用 15 帧有效观测填满 obs_history
        """
        # 浮动基座
        self.mj_data.qpos[:] = 0.0
        self.mj_data.qpos[2] = 1.0  # z 高度
        self.mj_data.qpos[3] = 1.0  # 四元数 w
        # 关节位置
        self.mj_data.qpos[self._qpos_adrs] = HG_DEFAULT_DOF_POS
        self.mj_data.qvel[:] = 0.0
        mujoco.mj_forward(self.mj_model, self.mj_data)

        # 用 15 帧有效观测填充历史（训练 reset 时用 0 填充历史，
        # 但这里用实际观测填充，让策略在初始时刻就有有效的相位信号）
        self.obs_history[:] = 0.0
        for _ in range(HG_ACTOR_OBS_HISTORY_LENGTH):
            self.get_obs()

    def reset(self):
        """重置 episode：清空状态、填充观测历史、置零动作。"""
        self.action[:] = 0.0
        self.episode_length_buf = 0
        self._step_counter = 0
        self.command_vel[:] = 0.0
        self.gait_phase = 0.0
        if self.action_buffer is not None:
            self.action_buffer.reset()
        self.reset_to_default_pose()
        print("[HG10PolicyBridge] Episode 重置完成。")


# =====================================================================
# 速度指令（与 h1sim2sim.py 的 cmd 类一致）
# =====================================================================

class cmd:
    vx = 0.4
    vy = 0.0
    dyaw = 0.0


# =====================================================================
# run_mujoco —— 主仿真循环
# =====================================================================
# 从 h1sim2sim.py 采纳三个方案：
#   1. mujoco_viewer.MujocoViewer 启动可视化
#   2. 挂钟时间驱动渲染（30 FPS）+ viewer.is_alive 存活检查
#   3. 实时调速：sleep 等待物理时间追上挂钟时间
#
# 与 h1sim2sim.py 的区别：
#   策略桥接层 HG10PolicyBridge.step() 内聚了"观测→推理→PD→10子步"，
#   外层循环只需调用 bridge.step()，不再手动处理观测和力矩。
# =====================================================================

def run_mujoco(policy_path, model_path, sim_duration=60.0):
    """主 MuJoCo 仿真循环。

    Args:
        policy_path:  TorchScript JIT 策略文件路径 (.pt)
        model_path:   MuJoCo XML 模型路径
        sim_duration: 仿真时长 [s]，默认 60
    """
    # --- MuJoCo 初始化 ---
    model = mujoco.MjModel.from_xml_path(model_path)
    model.opt.timestep = SIMULATE_DT
    data = mujoco.MjData(model)

    # --- 策略桥接层（内部调用 reset_to_default_pose 设置初始姿态） ---
    bridge = HG10PolicyBridge(model, data, policy_path)
    bridge.command_vel[:] = [cmd.vx, cmd.vy, cmd.dyaw]

    # --- Viewer（h1sim2sim 方案） ---
    viewer = mujoco_viewer.MujocoViewer(model, data)

    # --- 状态追踪 ---
    count_lowlevel = 0
    last_render_time = time.time()
    render_interval = 1.0 / 30.0
    wall_start = time.time()

    # --- 主循环 ---
    # bridge.step() 每次消耗 DECIMATION * SIMULATE_DT = 0.01s 仿真时间
    total_steps = int(sim_duration / POLICY_DT)
    for _ in tqdm(range(total_steps), desc="Simulating H1 in MuJoCo"):
        bridge.step()
        count_lowlevel += DECIMATION

        # 时间驱动渲染（30 FPS，与 h1sim2sim 一致）
        now = time.time()
        if now - last_render_time >= render_interval:
            if viewer.is_alive:
                viewer.render()
                last_render_time = now
            else:
                break

        # 实时调速（与 h1sim2sim 一致）
        expected_wall = count_lowlevel * SIMULATE_DT
        elapsed = time.time() - wall_start
        if elapsed < expected_wall:
            time.sleep(expected_wall - elapsed)

    viewer.close()
    print(f"仿真完成: {count_lowlevel} 物理步, "
          f"实际用时 {time.time() - wall_start:.1f}s")


# =====================================================================
# 命令行入口（与 h1sim2sim.py 一致）
# =====================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="H1 sim-to-sim: 在 MuJoCo 中部署 humanoid-gym 策略"
    )
    parser.add_argument(
        "--load_model", type=str, required=True,
        help="TorchScript JIT 策略文件路径 (.pt)",
    )
    parser.add_argument(
        "--model_path", type=str, default=None,
        help="MuJoCo XML 路径（默认: resources/robots/h1/scene_mujoco.xml）",
    )
    parser.add_argument(
        "--duration", type=float, default=60.0,
        help="仿真时长 [s]（默认: 60）",
    )
    args = parser.parse_args()

    LEGGED_GYM_ROOT_DIR = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    )
    model_path = args.model_path or os.path.join(
        LEGGED_GYM_ROOT_DIR, "resources", "robots", "h1", "scene_mujoco.xml"
    )

    print(f"策略文件: {args.load_model}")
    print(f"模型文件: {model_path}")
    print(f"仿真时长: {args.duration}s")
    print(f"速度指令: vx={cmd.vx}, vy={cmd.vy}, dyaw={cmd.dyaw}")

    run_mujoco(args.load_model, model_path, args.duration)
