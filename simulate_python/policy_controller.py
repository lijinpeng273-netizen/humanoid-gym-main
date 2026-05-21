#!/usr/bin/env python3
"""
H1 策略控制器 —— sim2real 核心组件
=====================================
通过 DDS 与机器人（仿真或真实）通信，运行策略推理闭环控制。

同一份代码，两种用法：
  - 连仿真：先启动 unitree_mujoco.py (BRIDGE_MODE="sim2real")，再启动本脚本
  - 连真机：直接启动本脚本（真机 IP 配置见下方）

数据流：
  rt/lowstate (订阅) → 观测构建 → 策略推理 → PD 目标计算 → rt/lowcmd (发布)

控制频率：
  - 策略推理：50Hz（每 4 步 = 0.02s）
  - PD 指令发布：200Hz（每步 = 0.005s）

安全启动流程：
  1. 控制器启动 → PD Hold 模式（默认站立姿态，纯 PD，不推策略）
  2. 按 '1'（键盘）或 'A'（手柄）→ 切入 RL 策略
  3. 按 '0'（键盘）或 'B'（手柄）→ 退回 PD Hold 安全模式

键盘控制：
  1:   切入 RL 策略         0:   退出 RL 策略 / 速度归零
  4/5: 前进速度 ±0.2        6/7: 侧向速度 ±0.2
  8/9: 转向角速度 ±0.2       r:   重置 episode
  q:   退出

手柄控制（Xbox 布局）：
  A:           切入 RL       B:           退出 RL / 速度归零
  左摇杆 Y:    前进/后退     左摇杆 X:    侧向平移
  右摇杆 X:    转向          Start+Select: 退出
"""

import sys
import os
import time
import signal
import struct
import argparse
import threading
import math
import numpy as np
import torch

# =====================================================================
# DDS 初始化（必须在导入依赖 DDS 类型的模块之前！）
# =====================================================================
from unitree_sdk2py.core.channel import (
    ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize,
)

# 注意：ChannelFactoryInitialize 需要在 DDS 相关 import 之前调用。
# 但实际调用在 main() 中——因为我们还需要先解析命令行参数。
# DDS 类型 import 在此只做声明，不会出问题。

from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.utils.crc import CRC

import config

# 从 bridge 导入共享的关节映射和工具
from unitree_sdk2py_bridge import (
    NUM_ACTION, NUM_MJC_ACTUATORS,
    MJC_SENSOR_TO_ISAAC, ISAAC_TO_MJC_CTRL,
    DEFAULT_DOF_POS_ISAAC,
    KP_ISAAC, KD_ISAAC,
    ActionDelayBuffer,
    ISAAC_JOINT_NAMES,
)

# =====================================================================
# 控制器配置（可从命令行覆盖）
# =====================================================================
CONTROL_DT = 0.02                          # PD 指令发布周期 0.02s (50Hz)
DECIMATION = 1                             # 移除降采样，每次循环都推理
POLICY_DT = 0.02                           # 策略推理周期 0.02s
ACTION_SCALE = config.ACTION_SCALE        # 动作缩放 0.25
CLIP_ACTIONS = config.CLIP_ACTIONS        # 动作裁剪（与 deploy 一致）

# PD Hold 启动插值（从当前关节位置平滑过渡到默认姿态）
PD_HOLD_INTERP_S = 2.0                   # 过渡时间（秒）
CLIP_OBSERVATIONS = config.CLIP_OBSERVATIONS  # 观测裁剪 100.0

# 将 ISAAC 顺序的 KP/KD 映射到 MJC 顺序（20 维，用于 lowcmd RL 模式）
KP_MJC = np.zeros(NUM_MJC_ACTUATORS, dtype=np.float64)
KD_MJC = np.zeros(NUM_MJC_ACTUATORS, dtype=np.float64)
Q_DEFAULT_MJC = np.zeros(NUM_MJC_ACTUATORS, dtype=np.float64)
for isaac_idx in range(NUM_ACTION):
    mjc_idx = ISAAC_TO_MJC_CTRL[isaac_idx]
    KP_MJC[mjc_idx] = KP_ISAAC[isaac_idx]
    KD_MJC[mjc_idx] = KD_ISAAC[isaac_idx]
    Q_DEFAULT_MJC[mjc_idx] = DEFAULT_DOF_POS_ISAAC[isaac_idx]

# =====================================================================
# PD Hold 默认姿态 —— 对齐 h1_policy_deploy startup_q_sim
# 使用自然站立姿态（手臂下垂，适度屈膝），而非训练默认姿态（手臂前伸+屈肘）
# 避免小电机（GO）持续对抗重力导致振荡咔咔响。
# MJC 顺序 (与 h1.xml actuator 定义一致，同实机电机顺序):
#   0:右髋横滚, 1:右髋俯仰, 2:右膝, 3:左髋横滚, 4:左髋俯仰, 5:左膝
#   6:躯干, 7:左髋偏航, 8:右髋偏航, 9:not_use
#   10:左踝, 11:右踝
#   12:右肩俯仰, 13:右肩横滚, 14:右肩偏航, 15:右肘
#   16:左肩俯仰, 17:左肩横滚, 18:左肩偏航, 19:左肘
# =====================================================================
PD_HOLD_TARGET_MJC = np.zeros(NUM_MJC_ACTUATORS, dtype=np.float64)
# 髋俯仰: -0.4 rad（对齐 deploy startup_leg_default_angles）
PD_HOLD_TARGET_MJC[1] = -0.4   # R_hip_pitch
PD_HOLD_TARGET_MJC[4] = -0.4   # L_hip_pitch
# 膝: 0.8 rad
PD_HOLD_TARGET_MJC[2] = 0.8    # R_knee
PD_HOLD_TARGET_MJC[5] = 0.8    # L_knee
# 踝: -0.4 rad
PD_HOLD_TARGET_MJC[10] = -0.4  # L_ankle
PD_HOLD_TARGET_MJC[11] = -0.4  # R_ankle
# 其余关节 (hip_yaw, hip_roll, torso, shoulders, elbows) 保持 0

# =====================================================================
# PD Hold 启动抗阻抗参数（绝对硬编码，对齐 deploy startup_kp_sim/startup_kd_sim）
# 彻底规避按比例缩放带来的支撑力不足和关节欠阻尼问题。
# =====================================================================
STARTUP_KP_MJC = np.zeros(NUM_MJC_ACTUATORS, dtype=np.float64)
STARTUP_KD_MJC = np.zeros(NUM_MJC_ACTUATORS, dtype=np.float64)

# 髋部 (hip_roll/hip_pitch/hip_yaw): 0,1,3,4,7,8
# 对齐 h1_policy_deploy 启动增益：髋 150/2
for i in [0, 1, 3, 4, 7, 8]:
    STARTUP_KP_MJC[i] = 150.0
    STARTUP_KD_MJC[i] = 2.0

# 膝部 (knee): 2,5 — 对齐 deploy：膝 200/4
for i in [2, 5]:
    STARTUP_KP_MJC[i] = 200.0
    STARTUP_KD_MJC[i] = 4.0

# 躯干 (torso): 6 — 对齐 deploy：躯干 300/3
STARTUP_KP_MJC[6] = 300.0
STARTUP_KD_MJC[6] = 3.0

# 踝部 (ankle): 10,11 — 对齐 deploy：踝 40/2
for i in [10, 11]:
    STARTUP_KP_MJC[i] = 40.0
    STARTUP_KD_MJC[i] = 2.0

# 肩俯仰+横滚 (shoulder_pitch/roll): 12,13,16,17 — 对齐 deploy：100/2
for i in [12, 13, 16, 17]:
    STARTUP_KP_MJC[i] = 100.0
    STARTUP_KD_MJC[i] = 2.0

# 肩偏航+肘 (shoulder_yaw/elbow): 14,15,18,19 — 对齐 deploy：50/2
for i in [14, 15, 18, 19]:
    STARTUP_KP_MJC[i] = 50.0
    STARTUP_KD_MJC[i] = 2.0

# 关节软限制（与 bridge 端一致，目标位置裁剪用）
JOINT_POS_MIN_MJC = np.full(NUM_MJC_ACTUATORS, -3.0, dtype=np.float64)
JOINT_POS_MAX_MJC = np.full(NUM_MJC_ACTUATORS, 3.0, dtype=np.float64)
for i in range(NUM_MJC_ACTUATORS):
    JOINT_POS_MIN_MJC[i] = max(Q_DEFAULT_MJC[i] - 0.8, -3.0)
    JOINT_POS_MAX_MJC[i] = min(Q_DEFAULT_MJC[i] + 0.8, 3.0)
JOINT_POS_MIN_MJC[9] = 0.0   # not_use
JOINT_POS_MAX_MJC[9] = 0.0

# 安全配置
SAFETY_MAX_ACTION_NORM = 50.0  # 策略输出 L2 范数上限（异常检测）
SAFETY_Q_DES_DELTA_MAX = 1.0   # 单步目标位置最大变化 (rad)

# MJC 顺序的关节名称（调试用）
MJC_JOINT_NAMES = [""] * NUM_MJC_ACTUATORS
for isaac_idx in range(NUM_ACTION):
    mjc_idx = ISAAC_TO_MJC_CTRL[isaac_idx]
    MJC_JOINT_NAMES[mjc_idx] = ISAAC_JOINT_NAMES[isaac_idx]
MJC_JOINT_NAMES[9] = "not_use_joint"


# =====================================================================
# 手柄读取器（零外部依赖，直接读 Linux joystick API）
# =====================================================================

class GamepadReader:
    """Reads /dev/input/js0 via Linux joystick API. Zero external dependencies.

    Usage:
        gamepad = GamepadReader()
        if gamepad.is_connected():
            gamepad.start()
            ...
            gamepad.stop()
    """

    # Xbox controller button/axis IDs (matches bridge's pygame Xbox mapping)
    BUTTON_A = 0
    BUTTON_B = 1
    BUTTON_X = 2
    BUTTON_Y = 3
    BUTTON_LB = 4
    BUTTON_RB = 5
    BUTTON_BACK = 6
    BUTTON_START = 7

    AXIS_LX = 0
    AXIS_LY = 1
    AXIS_LT = 2
    AXIS_RX = 3
    AXIS_RY = 4
    AXIS_RT = 5
    AXIS_DPAD_X = 6
    AXIS_DPAD_Y = 7

    _EVENT_FORMAT = "IhBB"
    _EVENT_SIZE = struct.calcsize(_EVENT_FORMAT)
    _JS_EVENT_BUTTON = 0x01
    _JS_EVENT_AXIS = 0x02

    def __init__(self, device_path="/dev/input/js0"):
        self.device_path = device_path
        self._connected = False
        self._lock = threading.Lock()
        self._buttons = {}
        self._axes = {}
        self._running = False
        self._thread = None
        self._fd = None

        try:
            self._fd = open(device_path, "rb", buffering=0)
            self._connected = True
        except (FileNotFoundError, PermissionError, OSError):
            self._connected = False

    def is_connected(self):
        return self._connected

    def start(self):
        if not self._connected:
            return
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._fd is not None:
            try:
                self._fd.close()
            except OSError:
                pass

    def _read_loop(self):
        while self._running:
            try:
                data = self._fd.read(self._EVENT_SIZE)
                if not data:
                    break
                _, value, ev_type, number = struct.unpack(
                    self._EVENT_FORMAT, data
                )
                with self._lock:
                    if ev_type == self._JS_EVENT_BUTTON:
                        self._buttons[number] = value
                    elif ev_type == self._JS_EVENT_AXIS:
                        self._axes[number] = value
            except (OSError, BlockingIOError):
                time.sleep(0.001)
            except struct.error:
                break

    def get_button(self, btn_id):
        with self._lock:
            return self._buttons.get(btn_id, 0) != 0

    def get_axis(self, axis_id):
        with self._lock:
            return self._axes.get(axis_id, 0)

    def get_axis_normalized(self, axis_id, deadzone=0.15):
        """Return axis value normalized to [-1, 1], with deadzone and linear rescale."""
        raw = self.get_axis(axis_id)
        val = raw / 32767.0
        if abs(val) < deadzone:
            return 0.0
        sign = 1.0 if val > 0 else -1.0
        return (abs(val) - deadzone) / (1.0 - deadzone) * sign


def parse_wireless_remote(wr):
    """Parse wireless_remote byte array from DDS lowstate into gamepad state.

    The bridge (or real robot) packs gamepad data into wireless_remote as:
      wr[2]: buttons (bits: -, -, LT>0, RT>0, SELECT, START, LB, RB)
      wr[3]: buttons (bits: dpad_L, dpad_D, dpad_R, dpad_U, Y, X, B, A)
      wr[4:8]:   lx (float32 LE)
      wr[8:12]:  rx (float32 LE)
      wr[12:16]: -ry (float32 LE)
      wr[20:24]: -ly (float32 LE)

    Returns dict with buttons (bool) and axes (float, normalized to [-1,1]).
    has_data is True when any button or axis is non-zero.
    """
    try:
        raw = bytes(wr[i] if isinstance(wr[i], int) else int(wr[i]) for i in range(24))
    except (IndexError, TypeError, ValueError):
        return {'a': False, 'b': False, 'start': False, 'back': False,
                'lx': 0.0, 'ly': 0.0, 'rx': 0.0, 'ry': 0.0,
                'has_data': False, '_raw': b'\x00' * 24}

    btn2 = raw[2]
    btn3 = raw[3]
    a = bool(btn3 & 0x01)
    b = bool(btn3 & 0x02)
    start = bool(btn2 & 0x04)
    back = bool(btn2 & 0x08)

    try:
        lx = struct.unpack('f', raw[4:8])[0]
        rx = struct.unpack('f', raw[8:12])[0]
        ry = -struct.unpack('f', raw[12:16])[0]
        ly = -struct.unpack('f', raw[20:24])[0]
    except struct.error:
        lx = rx = ry = ly = 0.0

    has_data = any([a, b, start, back, abs(lx) > 0.01, abs(ly) > 0.01,
                    abs(rx) > 0.01, abs(ry) > 0.01])
    return {'a': a, 'b': b, 'start': start, 'back': back,
            'lx': lx, 'ly': ly, 'rx': rx, 'ry': ry,
            'has_data': has_data, '_raw': raw}


class PolicyController:
    """策略控制器：通过 DDS 与机器人（仿真/真实）通信，运行策略闭环控制。"""

    NUM_OBS_PER_STEP = 72
    ACTOR_OBS_HISTORY_LENGTH = 10

    def __init__(self, policy_path, task_type="walk"):
        if not os.path.isfile(policy_path):
            raise FileNotFoundError(f"Policy not found: {policy_path}")
        self.policy = torch.jit.load(policy_path)
        self.policy.eval()
        print(f"[Controller] Loaded policy: {policy_path}")

        # 任务配置
        self.task_type = task_type
        _task_cfg = config.TASK_CONFIGS[task_type]
        self.gait_cycle = _task_cfg.gait_cycle
        self.phase_offset = np.array([
            _task_cfg.gait_phase_offset_l,
            _task_cfg.gait_phase_offset_r,
        ])
        self.phase_ratio = np.array([
            _task_cfg.gait_air_ratio_l,
            _task_cfg.gait_air_ratio_r,
        ])

        # 动作延迟
        self.action_delay_enable = _task_cfg.action_delay_enable
        if self.action_delay_enable:
            self.action_buffer = ActionDelayBuffer(
                min_delay=_task_cfg.action_delay_min,
                max_delay=_task_cfg.action_delay_max,
            )
            print(f"[Controller] Action delay ENABLED: "
                  f"min={_task_cfg.action_delay_min}, max={_task_cfg.action_delay_max}")
        else:
            self.action_buffer = None
            print("[Controller] Action delay DISABLED")

        # 状态变量
        self.action = np.zeros(NUM_ACTION, dtype=np.float64)
        self.last_action = np.zeros(NUM_ACTION, dtype=np.float64)  # EMA 平滑用
        self._q_des_isaac = DEFAULT_DOF_POS_ISAAC.copy()
        self._q_des_mjc = Q_DEFAULT_MJC.copy()
        self._q_des_prev_mjc = Q_DEFAULT_MJC.copy()
        self.command_vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.gait_phase = np.zeros(2)
        self.crc = CRC()

        self._episode_length = 0
        self._warmup_steps = config.WARMUP_STEPS

        self.rl_engaged = False  # 安全启动：默认 PD Hold，等待操作员切入 RL

        # 观测历史缓冲区
        self.obs_history = np.zeros(
            self.NUM_OBS_PER_STEP * self.ACTOR_OBS_HISTORY_LENGTH,
            dtype=np.float32,
        )

        # 传感器数据缓存（MJC 顺序）
        self._dof_pos_mjc = np.zeros(NUM_MJC_ACTUATORS, dtype=np.float64)
        self._dof_vel_mjc = np.zeros(NUM_MJC_ACTUATORS, dtype=np.float64)
        self._dof_tau_mjc = np.zeros(NUM_MJC_ACTUATORS, dtype=np.float64)
        self._imu_quat = np.array([1.0, 0.0, 0.0, 0.0])  # w,x,y,z
        self._imu_gyro = np.zeros(3, dtype=np.float64)

        # 上一次发送的 KP/KD（用于 debug）
        self._last_kp_mjc = STARTUP_KP_MJC.copy()
        self._last_kd_mjc = STARTUP_KD_MJC.copy()

        # 启动姿态平滑插值（PD Hold 从当前关节 → 默认姿态）
        self.initial_q_mjc = None       # 启动时的关节位置快照
        self.pd_start_time = None       # 进入 PD Hold 的起始时间

        # 统计
        self._nan_count = 0
        self._clip_count = 0
        self._debug_obs_count = 0

        print(f"[Controller] Task: {task_type}, gait_cycle={self.gait_cycle}s")
        print(f"[Controller] Warmup: {self._warmup_steps} steps, "
              f"Decimation: {DECIMATION}, Policy dt: {POLICY_DT}s")
        print(f"[Controller] RL gains (MJC order, key joints): "
              f"hip_pitch[1] kp={KP_MJC[1]:.0f}/kd={KD_MJC[1]:.1f}, "
              f"knee[2] kp={KP_MJC[2]:.0f}/kd={KD_MJC[2]:.1f}, "
              f"ankle[10] kp={KP_MJC[10]:.0f}/kd={KD_MJC[10]:.1f}, "
              f"shoulder_pitch[12] kp={KP_MJC[12]:.0f}/kd={KD_MJC[12]:.1f}")
        print(f"[Controller] Startup gains (MJC order, key joints): "
              f"hip_pitch[1] kp={STARTUP_KP_MJC[1]:.0f}/kd={STARTUP_KD_MJC[1]:.1f}, "
              f"knee[2] kp={STARTUP_KP_MJC[2]:.0f}/kd={STARTUP_KD_MJC[2]:.1f}, "
              f"ankle[10] kp={STARTUP_KP_MJC[10]:.0f}/kd={STARTUP_KD_MJC[10]:.1f}, "
              f"shoulder_pitch[12] kp={STARTUP_KP_MJC[12]:.0f}/kd={STARTUP_KD_MJC[12]:.1f}")

    # ──────────────────────────────────────────────────
    # 传感器数据处理
    # ──────────────────────────────────────────────────

    def set_sensor_data(self, dof_pos_mjc, dof_vel_mjc, dof_tau_mjc, imu_quat, imu_gyro):
        """存储并校验传感器数据（从 DDS 消息中预先提取的数组）。

        参数:
            dof_pos_mjc: (20,) float64 关节位置，MJC 顺序
            dof_vel_mjc: (20,) float64 关节速度，MJC 顺序
            dof_tau_mjc: (20,) float64 关节估算力矩，MJC 顺序
            imu_quat: (4,) float64 IMU 四元数 (w,x,y,z)
            imu_gyro: (3,) float64 IMU 角速度
        返回:
            valid: bool, 数据是否有效
        """
        valid = True

        self._dof_tau_mjc = dof_tau_mjc

        # 关节位置和速度 NaN/Inf 过滤
        for i in range(NUM_MJC_ACTUATORS):
            q = dof_pos_mjc[i]
            dq = dof_vel_mjc[i]
            if np.isnan(q) or np.isinf(q):
                q = self._dof_pos_mjc[i]
                valid = False
            if np.isnan(dq) or np.isinf(dq):
                dq = self._dof_vel_mjc[i]
                valid = False
            self._dof_pos_mjc[i] = q
            self._dof_vel_mjc[i] = dq

        # IMU 四元数
        if not (np.isnan(imu_quat).any() or np.isinf(imu_quat).any()) \
           and np.linalg.norm(imu_quat) > 0.1:
            self._imu_quat = imu_quat
        else:
            valid = False

        # IMU 角速度
        if not (np.isnan(imu_gyro).any() or np.isinf(imu_gyro).any()):
            self._imu_gyro = imu_gyro
        else:
            valid = False

        if not valid:
            self._nan_count += 1
            if self._nan_count % 100 == 0:
                print(f"[Controller] NaN/Inf in lowstate (count: {self._nan_count}), "
                      f"using last valid values")

        return valid

    # ──────────────────────────────────────────────────
    # 观测构建
    # ──────────────────────────────────────────────────

    @staticmethod
    def quat_rotate_inverse(q, v):
        """四元数逆旋转：世界系向量 v → 机体坐标系。q 格式 (x,y,z,w)。"""
        q_w = q[-1]
        q_vec = q[:3]
        a = v * (2.0 * q_w**2 - 1.0)
        b = np.cross(q_vec, v) * q_w * 2.0
        c = q_vec * np.dot(q_vec, v) * 2.0
        return a - b + c

    # ── IMU 坐标系补偿：Torso → Pelvis ──
    # H1 的 IMU 安装在 Torso（腰部），而策略在 Pelvis（骨盆）坐标系下训练。
    # 腰部旋转关节（torso yaw）会使 Torso 相对 Pelvis 偏航，导致策略收到的
    # 姿态/角速度观测发生坐标系错位，引发正反馈发散。

    @staticmethod
    def _quat_wxyz_to_rotmat(quat_wxyz):
        """四元数 (w,x,y,z) → 旋转矩阵 (3x3)。"""
        w, x, y, z = quat_wxyz.astype(np.float64)
        norm = math.sqrt(w * w + x * x + y * y + z * z)
        if norm < 1e-8:
            return np.eye(3, dtype=np.float64)
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
        return np.asarray([
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ], dtype=np.float64)

    @staticmethod
    def _rotmat_to_quat_wxyz(rot):
        """旋转矩阵 (3x3) → 四元数 (w,x,y,z)。"""
        r00, r01, r02 = rot[0, 0], rot[0, 1], rot[0, 2]
        r10, r11, r12 = rot[1, 0], rot[1, 1], rot[1, 2]
        r20, r21, r22 = rot[2, 0], rot[2, 1], rot[2, 2]
        trace = r00 + r11 + r22
        if trace > 0.0:
            s = math.sqrt(trace + 1.0) * 2.0
            w, x, y, z = 0.25 * s, (r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s
        elif (r00 > r11) and (r00 > r22):
            s = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
            w, x, y, z = (r21 - r12) / s, 0.25 * s, (r01 + r10) / s, (r02 + r20) / s
        elif r11 > r22:
            s = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
            w, x, y, z = (r02 - r20) / s, (r01 + r10) / s, 0.25 * s, (r12 + r21) / s
        else:
            s = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
            w, x, y, z = (r10 - r01) / s, (r02 + r20) / s, (r12 + r21) / s, 0.25 * s
        quat = np.asarray([w, x, y, z], dtype=np.float64)
        return (quat / np.linalg.norm(quat)).astype(np.float32)

    def _compensate_imu_with_waist(self, quat_wxyz, gyro_xyz, waist_yaw, waist_yaw_omega):
        """将 Torso 坐标系下的 IMU 补偿到 Pelvis 坐标系。

        参数:
            quat_wxyz: IMU 四元数 (w,x,y,z)，Torso 系
            gyro_xyz:  (3,) IMU 角速度，Torso 系
            waist_yaw: 腰部关节角度 (rad)
            waist_yaw_omega: 腰部关节角速度 (rad/s)
        返回:
            comp_quat: Pelvis 系四元数 (w,x,y,z)
            comp_gyro: Pelvis 系角速度 (3,)
        """
        cos_yaw, sin_yaw = math.cos(waist_yaw), math.sin(waist_yaw)
        rz_waist = np.asarray([
            [cos_yaw, -sin_yaw, 0.0],
            [sin_yaw, cos_yaw, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        r_pelvis = np.dot(self._quat_wxyz_to_rotmat(quat_wxyz), rz_waist.T)
        comp_quat = self._rotmat_to_quat_wxyz(r_pelvis)
        comp_gyro = np.dot(rz_waist, gyro_xyz.astype(np.float64)) \
                    - np.asarray([0.0, 0.0, waist_yaw_omega])
        return comp_quat, comp_gyro.astype(np.float32)

    def build_obs(self):
        """构建 72 维观测，更新 720 维历史缓冲区。

        IMU 安装在 Torso（腰部），而策略在 Pelvis（骨盆）坐标系下训练。
        需要将 Torso IMU 读数通过腰部关节角度逆变换到 Pelvis 系，
        否则 yaw 旋转会导致姿态正反馈发散。
        """
        dof_pos_isaac = self._dof_pos_mjc[MJC_SENSOR_TO_ISAAC]
        dof_vel_isaac = self._dof_vel_mjc[MJC_SENSOR_TO_ISAAC]

        # 提取腰部 (torso) 的实际角度和角速度。Isaac 顺序中索引 2 是 torso
        waist_mjc_idx = ISAAC_TO_MJC_CTRL[2]
        waist_yaw = self._dof_pos_mjc[waist_mjc_idx]
        waist_yaw_omega = self._dof_vel_mjc[waist_mjc_idx]

        # IMU 坐标系处理：仿真 IMU 在 pelvis，实机在 torso
        if config.IMU_ON_PELVIS:
            quat_comp = self._imu_quat
            gyro_comp = self._imu_gyro
        else:
            quat_comp, gyro_comp = self._compensate_imu_with_waist(
                self._imu_quat, self._imu_gyro, waist_yaw, waist_yaw_omega,
            )

        ang_vel = gyro_comp
        q_xyzw = np.array([quat_comp[1], quat_comp[2], quat_comp[3], quat_comp[0]])
        projected_gravity = self.quat_rotate_inverse(q_xyzw, np.array([0.0, 0.0, -1.0]))

        obs = np.concatenate([
            ang_vel,                                                       # 3
            projected_gravity,                                             # 3
            self.command_vel,                                              # 3
            (dof_pos_isaac - DEFAULT_DOF_POS_ISAAC),                       # 19
            dof_vel_isaac,                                                 # 19
            np.clip(self.action, -CLIP_ACTIONS, CLIP_ACTIONS),             # 19
            np.sin(2 * np.pi * self.gait_phase),                           # 2
            np.cos(2 * np.pi * self.gait_phase),                           # 2
            self.phase_ratio,                                              # 2
        ]).astype(np.float32)

        self.obs_history = np.roll(self.obs_history, shift=-self.NUM_OBS_PER_STEP)
        self.obs_history[-self.NUM_OBS_PER_STEP:] = obs
        return np.clip(self.obs_history, -CLIP_OBSERVATIONS, CLIP_OBSERVATIONS)

    # ──────────────────────────────────────────────────
    # 策略推理
    # ──────────────────────────────────────────────────

    def policy_step(self):
        """运行一次策略推理（50Hz），更新内部 q_des_mjc。"""
        obs = self.build_obs()
        # 调试：打印观测关键值（前10步）
        if self._debug_obs_count < 10:
            self._debug_obs_count += 1
            obs_2d = obs.reshape(self.ACTOR_OBS_HISTORY_LENGTH, self.NUM_OBS_PER_STEP)
            last_obs = obs_2d[-1]  # 最新一帧 (72维)
            print(f"[DEBUG_OBS] step {self._debug_obs_count}:")
            print(f"  ang_vel       = {last_obs[0:3]}")
            print(f"  proj_gravity  = {last_obs[3:6]}")
            print(f"  command_vel   = {last_obs[6:9]}")
            print(f"  dof_pos_err[0:6] = {last_obs[9:15]}")  # first 6 joints
            print(f"  dof_pos_err[6:12]= {last_obs[15:21]}")
            print(f"  dof_vel[0:6]  = {last_obs[28:34]}")
            print(f"  action[0:6]   = {last_obs[47:53]}")
            print(f"  gait_sin/cos  = {last_obs[66:70]}")
            print(f"  phase_ratio   = {last_obs[70:72]}")
            print(f"  torso_yaw(isaac[2]) = {self._dof_pos_mjc[ISAAC_TO_MJC_CTRL[2]]:.4f}")
            print(f"  imu_quat(wxyz)= {self._imu_quat}")
            print(f"  imu_gyro      = {self._imu_gyro}")
            print(f"  IMU_ON_PELVIS = {config.IMU_ON_PELVIS}")
        with torch.no_grad():
            raw_action = self.policy(
                torch.tensor(obs, dtype=torch.float32)
            ).detach().numpy()[:NUM_ACTION]

        action_norm = np.linalg.norm(raw_action)
        if action_norm > SAFETY_MAX_ACTION_NORM or np.isnan(raw_action).any():
            print(f"[Controller] ⚠️ Abnormal action! Norm={action_norm:.1f}, "
                  f"NaN={np.isnan(raw_action).any()}. Using previous action.")
            raw_action = self.action

        raw_action = np.clip(raw_action, -CLIP_ACTIONS, CLIP_ACTIONS)

        # 预热：将动作衰减（对齐 sim2sim：self.action *= warmup_alpha）
        # self.action 会进入下一帧观测，必须与训练时的 warmup 行为一致
        warmup = self._warmup_steps
        if warmup > 0 and self._episode_length < warmup:
            alpha = float(self._episode_length) / float(warmup)
            raw_action = raw_action * alpha

        # 存储 warmup 后的动作到 self.action（用于下一次观测构建，对齐 sim2sim）
        self.action = raw_action

        # 动作平滑 (EMA) —— 仅影响 PD 指令，不影响观测
        alpha_action = config.RL_ACTION_SMOOTHING
        if alpha_action > 0.0:
            smooth_action = alpha_action * raw_action + (1.0 - alpha_action) * self.last_action
        else:
            smooth_action = raw_action
        self.last_action = smooth_action.copy()

        physics_action = smooth_action

        # 动作延迟
        if self.action_delay_enable and self.action_buffer is not None:
            physics_action = self.action_buffer.compute(physics_action.copy())

        q_des_isaac = physics_action * ACTION_SCALE + DEFAULT_DOF_POS_ISAAC

        # ISAAC → MJC
        q_des_mjc = Q_DEFAULT_MJC.copy()
        for isaac_idx in range(NUM_ACTION):
            mjc_idx = ISAAC_TO_MJC_CTRL[isaac_idx]
            q_des_mjc[mjc_idx] = q_des_isaac[isaac_idx]
        q_des_mjc[9] = 0.0

        # 变化率限制
        delta = q_des_mjc - self._q_des_prev_mjc
        for i in range(NUM_MJC_ACTUATORS):
            if i == 9:
                continue
            if abs(delta[i]) > SAFETY_Q_DES_DELTA_MAX:
                q_des_mjc[i] = (self._q_des_prev_mjc[i]
                                + np.sign(delta[i]) * SAFETY_Q_DES_DELTA_MAX)
                self._clip_count += 1

        # 软限制
        q_des_mjc = np.clip(q_des_mjc, JOINT_POS_MIN_MJC, JOINT_POS_MAX_MJC)
        q_des_mjc[9] = 0.0

        self._q_des_isaac = q_des_isaac
        self._q_des_mjc = q_des_mjc
        self._q_des_prev_mjc = q_des_mjc.copy()

        self._update_gait_phase()
        self._episode_length += 1

        return action_norm, q_des_mjc

    def _update_gait_phase(self):
        t = self._episode_length * POLICY_DT / self.gait_cycle
        self.gait_phase[0] = (t + self.phase_offset[0]) % 1.0
        self.gait_phase[1] = (t + self.phase_offset[1]) % 1.0

    # ──────────────────────────────────────────────────
    # 发布 lowcmd
    # ──────────────────────────────────────────────────

    def get_lowcmd_msg(self):
        """构建 LowCmd_ 消息（每次新建，对齐 h1_policy_deploy:_build_pose_low_cmd）。

        注意：
        - H1 实机固件要求正确的消息头、控制标志和 CRC 校验，否则静默丢弃。
        - 0~9 号电机（髋/膝/腰大电机）为 HG 系列，mode=0x0A
        - 10~19 号电机（踝/臂小电机）为 GO 系列，mode=0x01
        - 每次新建对象，避免 CycloneDDS Write() 修改对象导致状态泄漏。
        - 字段赋值顺序对齐 h1_policy_deploy：mode -> q -> kp -> dq/qd -> kd -> tau
        """
        cmd = unitree_go_msg_dds__LowCmd_()
        cmd.head[0] = 0xFE
        cmd.head[1] = 0xEF
        cmd.level_flag = 0xFF
        cmd.gpio = 0

        for i in range(NUM_MJC_ACTUATORS):
            m = cmd.motor_cmd[i]
            m.mode = 0x0A if i < 10 else 0x01

            if self.rl_engaged:
                m.q = float(self._q_des_mjc[i])
            elif self.initial_q_mjc is not None and self.pd_start_time is not None:
                elapsed = time.perf_counter() - self.pd_start_time
                alpha = min(1.0, elapsed / PD_HOLD_INTERP_S)
                m.q = float(
                    (1.0 - alpha) * self.initial_q_mjc[i] + alpha * PD_HOLD_TARGET_MJC[i]
                )
            else:
                m.q = float(PD_HOLD_TARGET_MJC[i])

            if self.rl_engaged:
                m.kp = float(KP_MJC[i])
            else:
                m.kp = float(STARTUP_KP_MJC[i])

            if hasattr(m, "qd"):
                m.qd = 0.0
            else:
                m.dq = 0.0

            if self.rl_engaged:
                m.kd = float(KD_MJC[i])
            else:
                m.kd = float(STARTUP_KD_MJC[i])

            m.tau = 0.0

        self._last_kp_mjc = np.array([cmd.motor_cmd[i].kp for i in range(NUM_MJC_ACTUATORS)])
        self._last_kd_mjc = np.array([cmd.motor_cmd[i].kd for i in range(NUM_MJC_ACTUATORS)])
        cmd.crc = self.crc.Crc(cmd)
        return cmd

    def print_debug_torque(self, step_count):
        """打印所有关节的力矩、KP、KD（用于调试异响）"""
        tau = self._dof_tau_mjc
        kp = self._last_kp_mjc
        kd = self._last_kd_mjc
        mode = "RL" if self.rl_engaged else "PD Hold"
        print(f"\n{'='*80}")
        print(f"  Debug: Torque / KP / KD  @ step={step_count}, mode={mode}")
        print(f"  {'Idx':<4} {'Joint':<20} {'Torque(N·m)':>12} {'KP':>8} {'KD':>8}")
        print(f"  {'-'*4} {'-'*20} {'-'*12} {'-'*8} {'-'*8}")
        for i in range(NUM_MJC_ACTUATORS):
            name = MJC_JOINT_NAMES[i] if MJC_JOINT_NAMES[i] else f"joint_{i}"
            print(f"  {i:<4} {name:<20} {tau[i]:>12.4f} {kp[i]:>8.1f} {kd[i]:>8.2f}")
        print(f"{'='*80}\n")

    def engage(self):
        """切入 RL 策略（从 PD Hold 切换）。"""
        if self.rl_engaged:
            return
        self.reset()
        self.rl_engaged = True
        print("=" * 60)
        print(f"[Controller] RL policy ENGAGED! (task={self.task_type})")
        print(f"[Controller] Warmup: {self._warmup_steps} steps, "
              f"command_vel={self.command_vel}")
        print("=" * 60)

    def disengage(self):
        """退出 RL 策略，返回 PD Hold 安全模式。"""
        if not self.rl_engaged:
            return
        self.rl_engaged = False
        self._q_des_isaac = DEFAULT_DOF_POS_ISAAC.copy()
        self._q_des_mjc = Q_DEFAULT_MJC.copy()
        self._q_des_prev_mjc = Q_DEFAULT_MJC.copy()
        self._episode_length = 0
        self.command_vel[:] = 0.0
        self.gait_phase[:] = 0.0
        self.obs_history[:] = 0.0
        if self.action_buffer is not None:
            self.action_buffer.reset()
        self._debug_obs_count = 0
        for _ in range(self.ACTOR_OBS_HISTORY_LENGTH):
            self.build_obs()
        # 重置 PD Hold 插值起点，从当前实际位置平滑回归默认姿态
        self.initial_q_mjc = self._dof_pos_mjc.copy()
        self.pd_start_time = time.perf_counter()
        print("=" * 60)
        print("[Controller] RL policy DISENGAGED! Returning to PD Hold.")
        print("=" * 60)

    def reset(self):
        """重置 episode。"""
        self.action[:] = 0.0
        self.last_action[:] = 0.0
        self._q_des_isaac = DEFAULT_DOF_POS_ISAAC.copy()
        self._q_des_mjc = Q_DEFAULT_MJC.copy()
        self._q_des_prev_mjc = Q_DEFAULT_MJC.copy()
        self._episode_length = 0
        self.command_vel[:] = 0.0
        self.gait_phase[:] = 0.0
        self.obs_history[:] = 0.0
        if self.action_buffer is not None:
            self.action_buffer.reset()
        self._debug_obs_count = 0
        for _ in range(self.ACTOR_OBS_HISTORY_LENGTH):
            self.build_obs()
        print("[Controller] Episode reset.")


# =====================================================================
# 键盘控制
# =====================================================================

def start_keyboard_listener(controller):
    from pynput import keyboard

    def on_press(key):
        try:
            if key.char == "1":
                if not controller.rl_engaged:
                    controller.engage()
            elif key.char == "0":
                if controller.rl_engaged:
                    controller.disengage()
                else:
                    controller.command_vel[:] = 0.0
                    print("[CMD] Command velocity reset to [0, 0, 0]")
            elif key.char == "4":
                controller.command_vel[0] = min(controller.command_vel[0] + 0.2, 1.0)
                print(f"[CMD] vel_x = {controller.command_vel[0]:.1f}")
            elif key.char == "5":
                controller.command_vel[0] = max(controller.command_vel[0] - 0.2, -1.0)
                print(f"[CMD] vel_x = {controller.command_vel[0]:.1f}")
            elif key.char == "6":
                controller.command_vel[1] = max(controller.command_vel[1] - 0.2, -0.5)
                print(f"[CMD] vel_y = {controller.command_vel[1]:.1f}")
            elif key.char == "7":
                controller.command_vel[1] = min(controller.command_vel[1] + 0.2, 0.5)
                print(f"[CMD] vel_y = {controller.command_vel[1]:.1f}")
            elif key.char == "8":
                controller.command_vel[2] = max(controller.command_vel[2] - 0.2, -1.57)
                print(f"[CMD] yaw = {controller.command_vel[2]:.1f}")
            elif key.char == "9":
                controller.command_vel[2] = min(controller.command_vel[2] + 0.2, 1.57)
                print(f"[CMD] yaw = {controller.command_vel[2]:.1f}")
            elif key.char == "d":
                global debug_dump_requested
                debug_dump_requested = True
            elif key.char == "r":
                controller.reset()
            elif key.char == "q":
                print("\n[CMD] Quit requested.")
                global running
                running = False
        except AttributeError:
            pass

    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    return listener


# =====================================================================
# 主循环
# =====================================================================

running = True
debug_dump_requested = False  # 'd' 键触发力矩/KP/KD 打印

def signal_handler(signum, frame):
    global running
    print("\n[Controller] Ctrl+C received, shutting down...")
    running = False

signal.signal(signal.SIGINT, signal_handler)


def main():
    global running

    parser = argparse.ArgumentParser(description="H1 Policy Controller (DDS sim2real / real robot)")
    parser.add_argument("--task", type=str, default="walk",
                        choices=list(config.TASK_CONFIGS.keys()))
    parser.add_argument("--no-keyboard", action="store_true")
    parser.add_argument("--no-gamepad", action="store_true")
    parser.add_argument("--domain", type=int, default=config.DOMAIN_ID)
    parser.add_argument("--interface", type=str, default=config.INTERFACE)
    args = parser.parse_args()

    # ──────────────────────────────────────────────────
    # DDS 初始化（必须在创建 DDS 实体之前）
    # ──────────────────────────────────────────────────
    print(f"[Controller] Initializing DDS: domain={args.domain}, "
          f"interface={args.interface}")
    ChannelFactoryInitialize(args.domain, args.interface)

    # ──────────────────────────────────────────────────
    # 创建控制器
    # ──────────────────────────────────────────────────
    task_cfg = config.TASK_CONFIGS[args.task]
    controller = PolicyController(
        policy_path=task_cfg.policy_path,
        task_type=args.task,
    )

    # ──────────────────────────────────────────────────
    # 设置 DDS 订阅/发布
    # ──────────────────────────────────────────────────
    latest_data = None       # (pos, vel, tau, imu_q, imu_g) or None
    latest_data_id = 0       # 递增 ID，用于检测新数据
    latest_gp_data = None    # parsed wireless_remote dict or None (SDK gamepad signal)
    latest_gp_id = 0
    dds_gamepad_active = False  # True when DDS gamepad data is non-zero
    data_lock = threading.Lock()
    lowstate_received = threading.Event()

    def on_lowstate(msg):
        """DDS 回调：深拷贝传感器数据，避免 DDS 消息对象复用导致数据损坏。
        同时解析无线手柄数据（SDK 手柄信号通路）。"""
        nonlocal latest_data, latest_data_id, latest_gp_data, latest_gp_id, dds_gamepad_active
        # 立刻从 DDS 消息中提取所有数据（深拷贝为 numpy 数组）
        pos = np.array([msg.motor_state[i].q for i in range(NUM_MJC_ACTUATORS)],
                       dtype=np.float64)
        vel = np.array([msg.motor_state[i].dq for i in range(NUM_MJC_ACTUATORS)],
                       dtype=np.float64)
        tau = np.array([msg.motor_state[i].tau_est for i in range(NUM_MJC_ACTUATORS)],
                       dtype=np.float64)
        imu_q = np.array([msg.imu_state.quaternion[j] for j in range(4)],
                         dtype=np.float64)
        imu_g = np.array([msg.imu_state.gyroscope[j] for j in range(3)],
                         dtype=np.float64)
        gp = parse_wireless_remote(msg.wireless_remote)
        with data_lock:
            latest_data = (pos, vel, tau, imu_q, imu_g)
            latest_data_id += 1
            latest_gp_data = gp
            latest_gp_id += 1
            if gp['has_data']:
                dds_gamepad_active = True
        lowstate_received.set()

    lowstate_suber = ChannelSubscriber("rt/lowstate", LowState_)
    lowstate_suber.Init(on_lowstate, 10)

    lowcmd_puber = ChannelPublisher("rt/lowcmd", LowCmd_)
    lowcmd_puber.Init()

    # 键盘
    kb_listener = None
    if not args.no_keyboard:
        kb_listener = start_keyboard_listener(controller)
        print("[Controller] Keyboard: "
              "1=engage RL, 0=disengage RL, "
              "4/5=vel_x, 6/7=vel_y, 8/9=yaw, "
              "d=debug torque/KP/KD, r=reset, q=quit")
    else:
        print("[Controller] Keyboard control disabled.")

    # 手柄
    # 两种通路：
    #   1. SDK 信号 (DDS wireless_remote): 手柄接在机器人/桥接端，通过 lowstate 传入
    #   2. 直连 (/dev/input/js0): 手柄接在控制器电脑上
    gamepad = None
    if not args.no_gamepad:
        gamepad = GamepadReader()
        if gamepad.is_connected():
            gamepad.start()
            print("[Controller] Direct gamepad connected (/dev/input/js0, Xbox layout).")
            print("[Controller] Direct gamepad: A=engage, B=disengage, "
                  "Start+Select=quit, "
                  "LeftStick=vel_x/vel_y, RightStickX=vel_yaw")
        else:
            print("[Controller] Direct gamepad not found (/dev/input/js0).")
        print("[Controller] DDS gamepad: will auto-detect from lowstate.wireless_remote "
              "(SDK signal path).")
    else:
        print("[Controller] Gamepad control disabled.")

    # ──────────────────────────────────────────────────
    # 阶段 0：等待第一条 lowstate（不发送 lowcmd——此时 bridge
    # 的看门狗还未激活，standby 策略在维持站立）
    # ──────────────────────────────────────────────────
    print("[Controller] Waiting for first lowstate (not sending lowcmd yet)...")
    while not lowstate_received.is_set() and running:
        time.sleep(0.01)

    if not running:
        print("[Controller] Shutdown before receiving first lowstate.")
        return

    print("[Controller] First lowstate received.")

    # ── 捕获启动姿态快照，用于 PD Hold 平滑插值 ──
    with data_lock:
        init_data = latest_data
    if init_data is not None:
        init_pos = init_data[0]
        controller.initial_q_mjc = init_pos.copy()
        controller.pd_start_time = time.perf_counter()
        print(f"[Controller] PD Hold interpolation: current pose → default pose "
              f"over {PD_HOLD_INTERP_S:.1f}s")
        print(f"[Controller] PD Hold gains: absolute STARTUP_KP/KD (anti-impedance tuning)")

    # ──────────────────────────────────────────────────
    # 阶段 1：填充观测历史 + 同时发送 PD Hold 指令（消除真空期）
    # 关键：捕获位置后立即持续发送 lowcmd，不留间隙。
    # 间隙会导致实机电机漂移，随后第一帧指令的位置偏差 × Kp = 力矩突变 → 咔咔响。
    # ──────────────────────────────────────────────────
    print("[Controller] Pre-filling observation history + sending PD Hold lowcmd...")
    for i in range(controller.ACTOR_OBS_HISTORY_LENGTH):
        with data_lock:
            data = latest_data
        if data is not None:
            pos, vel, tau, imu_q, imu_g = data
            controller.set_sensor_data(pos, vel, tau, imu_q, imu_g)
            controller.build_obs()
        lowcmd_puber.Write(controller.get_lowcmd_msg())
        time.sleep(CONTROL_DT)

    # ──────────────────────────────────────────────────
    # 阶段 2：PD Hold → RL 闭环控制
    # ──────────────────────────────────────────────────
    print("=" * 60)
    print("[Controller] PD HOLD mode active")
    print("[Controller] Robot held at default standing pose (pure PD, no RL)")
    print("[Controller] Engage RL: keyboard '1' | gamepad A (DDS or direct)")
    print("[Controller] Disengage:  keyboard '0' | gamepad B")
    print("=" * 60)

    MAX_GAMEPAD_VEL_X = 1.0
    MAX_GAMEPAD_VEL_Y = 0.5
    MAX_GAMEPAD_VEL_YAW = 1.0

    next_loop_time = time.perf_counter()
    step_count = 0
    last_processed_id = -1
    policy_call_count = 0
    debug_qdes_log_count = 0

    # 手柄按钮边沿检测（每路独立，避免跨路干扰）
    _gp_prev_a_dds = False
    _gp_prev_b_dds = False
    _gp_prev_a_direct = False
    _gp_prev_b_direct = False
    _dds_gp_notified = False  # one-time notification when DDS gamepad is detected
    _gp_debug_last = 0.0       # last debug print time for gamepad state

    # 统计
    stat_loop_count = 0
    stat_lowstate_count = 0
    stat_last_print = time.perf_counter()
    pd_hold_notice = 0

    while running:
        # ── 读取最新低状态数据（含 SDK 手柄信号） ──
        with data_lock:
            data = latest_data
            data_id = latest_data_id
            gp_data = latest_gp_data
            gp_id = latest_gp_id

        new_data = data is not None and data_id != last_processed_id
        if new_data:
            last_processed_id = data_id
            pos, vel, tau, imu_q, imu_g = data
            controller.set_sensor_data(pos, vel, tau, imu_q, imu_g)

            if controller.rl_engaged and step_count % DECIMATION == 0:
                action_norm, q_des_mjc = controller.policy_step()
                policy_call_count += 1

                if debug_qdes_log_count < 10:
                    print(f"[DEBUG] policy_step #{policy_call_count}: "
                          f"action_norm={action_norm:.4f}, "
                          f"q_des[1]={q_des_mjc[1]:.3f}(hip_pitch,def=-0.28), "
                          f"q_des[2]={q_des_mjc[2]:.3f}(knee,def=0.79), "
                          f"q_des[6]={q_des_mjc[6]:.3f}(torso,def=0.0)")
                    debug_qdes_log_count += 1

                if controller._episode_length % 100 == 0:
                    print(f"[Controller] step={controller._episode_length}, "
                          f"cmd_vel={controller.command_vel}, "
                          f"action_norm={action_norm:.2f}, "
                          f"clips={controller._clip_count}")

            step_count += 1
            stat_lowstate_count += 1

            # ── Debug dump（'d' 键触发） ──
            global debug_dump_requested
            if debug_dump_requested:
                controller.print_debug_torque(step_count)
                debug_dump_requested = False

        # ── 手柄输入 ──
        # 两路独立检测 engage/disengage（安全操作不应被任一路阻塞）
        # 速度指令优先级：DDS > 直连
        use_dds_gp = gp_data is not None and gp_data.get('has_data', False)
        direct_ok = gamepad is not None and gamepad.is_connected()

        # ── DDS 手柄信号（Unitree 遥控器，通过 wireless_remote） ──
        if use_dds_gp:
            if not _dds_gp_notified:
                _dds_gp_notified = True
                # 打印 raw bytes 便于现场调试
                try:
                    raw_bytes = bytes(
                        gp_data['_raw'][i] if isinstance(gp_data['_raw'][i], int)
                        else int(gp_data['_raw'][i])
                        for i in range(24)
                    )
                    print(f"[Controller] DDS gamepad detected! raw[0:24]={raw_bytes.hex()}")
                except Exception:
                    print("[Controller] DDS gamepad detected! Using SDK gamepad signal "
                          "(wireless_remote). Keyboard also available.")

            dds_a = gp_data['a']
            dds_b = gp_data['b']
            dds_start = gp_data['start']
            dds_back = gp_data['back']

            if dds_start and dds_back:
                print("\n[DDS Gamepad] Start+Select → Quit requested.")
                running = False

            if dds_a and not _gp_prev_a_dds:
                if not controller.rl_engaged:
                    controller.engage()

            if dds_b and not _gp_prev_b_dds:
                if controller.rl_engaged:
                    controller.disengage()
                else:
                    controller.command_vel[:] = 0.0
                    print("[DDS Gamepad] Command velocity reset to [0, 0, 0]")

            if controller.rl_engaged:
                controller.command_vel[0] = -gp_data['ly'] * MAX_GAMEPAD_VEL_X
                controller.command_vel[1] = gp_data['lx'] * MAX_GAMEPAD_VEL_Y
                controller.command_vel[2] = gp_data['rx'] * MAX_GAMEPAD_VEL_YAW

            _gp_prev_a_dds = dds_a
            _gp_prev_b_dds = dds_b
        else:
            _gp_prev_a_dds = False
            _gp_prev_b_dds = False

        # ── 直连手柄（Xbox 控制器，/dev/input/js0） ──
        if direct_ok:
            dir_a = gamepad.get_button(GamepadReader.BUTTON_A)
            dir_b = gamepad.get_button(GamepadReader.BUTTON_B)
            dir_start = gamepad.get_button(GamepadReader.BUTTON_START)
            dir_back = gamepad.get_button(GamepadReader.BUTTON_BACK)

            if dir_start and dir_back:
                print("\n[Gamepad] Start+Select → Quit requested.")
                running = False

            if dir_a and not _gp_prev_a_direct:
                if not controller.rl_engaged:
                    controller.engage()

            if dir_b and not _gp_prev_b_direct:
                if controller.rl_engaged:
                    controller.disengage()
                else:
                    controller.command_vel[:] = 0.0
                    print("[Gamepad] Command velocity reset to [0, 0, 0]")

            # 速度控制：仅 DDS 未激活时才用直连手柄摇杆
            if controller.rl_engaged and not use_dds_gp:
                ly = gamepad.get_axis_normalized(GamepadReader.AXIS_LY)
                lx = gamepad.get_axis_normalized(GamepadReader.AXIS_LX)
                rx = gamepad.get_axis_normalized(GamepadReader.AXIS_RX)
                controller.command_vel[0] = -ly * MAX_GAMEPAD_VEL_X
                controller.command_vel[1] = lx * MAX_GAMEPAD_VEL_Y
                controller.command_vel[2] = rx * MAX_GAMEPAD_VEL_YAW

            _gp_prev_a_direct = dir_a
            _gp_prev_b_direct = dir_b
        else:
            _gp_prev_a_direct = False
            _gp_prev_b_direct = False

        # ── 手柄状态 debug（PD Hold 时每 2 秒打印一次） ──
        if not controller.rl_engaged:
            now_gp = time.perf_counter()
            if now_gp - _gp_debug_last >= 2.0:
                _gp_debug_last = now_gp
                dds_dbg = gp_data if gp_data is not None else {}
                if direct_ok:
                    print(f"[Gamepad Debug] DDS: a={int(dds_dbg.get('a', 0))} "
                          f"b={int(dds_dbg.get('b', 0))} "
                          f"start={int(dds_dbg.get('start', 0))} "
                          f"back={int(dds_dbg.get('back', 0))} "
                          f"has_data={int(dds_dbg.get('has_data', 0))} | "
                          f"Direct: a={int(gamepad.get_button(GamepadReader.BUTTON_A))} "
                          f"b={int(gamepad.get_button(GamepadReader.BUTTON_B))} "
                          f"start={int(gamepad.get_button(GamepadReader.BUTTON_START))} "
                          f"back={int(gamepad.get_button(GamepadReader.BUTTON_BACK))}")
                else:
                    print(f"[Gamepad Debug] DDS: a={int(dds_dbg.get('a', 0))} "
                          f"b={int(dds_dbg.get('b', 0))} "
                          f"start={int(dds_dbg.get('start', 0))} "
                          f"back={int(dds_dbg.get('back', 0))} "
                          f"has_data={int(dds_dbg.get('has_data', 0))} | "
                          f"Direct: not connected")

        # ── 发送低指令（PD Hold 时发默认姿态，RL 时发 policy 计算的 q_des） ──
        lowcmd_puber.Write(controller.get_lowcmd_msg())

        # ── PD Hold 定期提示 ──
        if not controller.rl_engaged:
            pd_hold_notice += 1
            if pd_hold_notice % 400 == 0:
                print("[Controller] PD Hold: waiting for engage... "
                      "(press '1' or gamepad A)")

        stat_loop_count += 1

        # ── 每秒统计 ──
        now = time.perf_counter()
        if now - stat_last_print >= 1.0:
            rate_lowstate = stat_lowstate_count / (now - stat_last_print)
            rate_loop = stat_loop_count / (now - stat_last_print)
            status = "RL" if controller.rl_engaged else "PD Hold"
            if stat_lowstate_count > 0:
                print(f"[Controller] Stats [{status}]: lowstate={rate_lowstate:.0f}Hz, "
                      f"loop={rate_loop:.0f}Hz, policy_calls={policy_call_count}, "
                      f"steps={step_count}")
            stat_lowstate_count = 0
            stat_loop_count = 0
            stat_last_print = now

        # ── 频率控制 ──
        next_loop_time += CONTROL_DT
        sleep_time = next_loop_time - time.perf_counter()
        if sleep_time > 0:
            time.sleep(sleep_time)
        else:
            if step_count > 0 and step_count % 500 == 0:
                print(f"[Controller] Timing slipped by {-sleep_time*1000:.1f}ms")
            next_loop_time = time.perf_counter() + CONTROL_DT

    # ── 清理 ──
    print("[Controller] Sending final default pose...")
    controller.disengage() if controller.rl_engaged else None
    for _ in range(10):
        lowcmd_puber.Write(controller.get_lowcmd_msg())
        time.sleep(0.005)

    if kb_listener is not None:
        kb_listener.stop()
    if gamepad is not None:
        gamepad.stop()

    print(f"[Controller] Shutdown complete. Total steps: {step_count}, "
          f"policy_calls: {policy_call_count}")
    print(f"[Controller] NaN packets: {controller._nan_count}, "
          f"Position clips: {controller._clip_count}")


if __name__ == "__main__":
    main()
