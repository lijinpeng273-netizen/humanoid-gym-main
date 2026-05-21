import mujoco
import numpy as np
import pygame
import sys
import struct
import os
import torch

# DDS 通信通道：用于发布/订阅消息（sim2real 模式）
from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelPublisher

# Unitree 机器人的 DDS 消息类型
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import WirelessController_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__SportModeState_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__WirelessController_
from unitree_sdk2py.utils.thread import RecurrentThread

import config
# 根据机器人型号选择对应的消息类型
if config.ROBOT=="g1":
    # G1 人形机器人使用 HG 系列的消息定义
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_ as LowState_default
else:
    # H1/Go2 等机器人使用 GO 系列的消息定义
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowState_ as LowState_default

# =====================================================================
#  【关节顺序映射】—— 整个代码库最核心的概念！
#
#  IsaacLab 训练使用的关节顺序（成对左右布局，训练/推理都用这个）：
#    左右配对排列，用于所有观测/动作数据，共 19 个自由度
#       0:左髋偏航   1:右髋偏航   2:躯干   3:左髋横滚   4:右髋横滚
#       5:左肩俯仰   6:右肩俯仰   7:左髋俯仰   8:右髋俯仰
#       9:左肩横滚  10:右肩横滚  11:左膝      12:右膝
#      13:左肩偏航  14:右肩偏航  15:左踝      16:右踝
#      17:左肘      18:右肘
#
#  MuJoCo 执行器顺序（h1.xml 中定义的 ctrl 和 sensordata 顺序）：
#    右腿优先排列，用于 ctrl[] 扭矩控制和 sensordata 传感器读取
#       0:右髋横滚  1:右髋俯仰  2:右膝    3:左髋横滚  4:左髋俯仰
#       5:左膝      6:躯干      7:左髋偏航  8:右髋偏航  9:未使用
#      10:左踝     11:右踝     12:右肩俯仰 13:右肩横滚
#      14:右肩偏航 15:右肘     16:左肩俯仰 17:左肩横滚
#      18:左肩偏航 19:左肘
#
# 【为什么需要映射？】
#  - 训练时 IsaacLab 用 19 维的配对顺序（便于对称特征提取）
#  - MuJoCo XML 按建模时的深度优先顺序排列（右腿先）
#  - 两者不一致，必须在传感器读取和控制指令写入时进行转换
# =====================================================================

NUM_ACTION = 19           # IsaacLab 策略输出的动作维度
NUM_MJC_ACTUATORS = 20    # MuJoCo h1.xml 有 20 个执行器（含一个 unused）

# ──────────────────────────────────────────────────────────
# MJC 传感器顺序 → IsaacLab 顺序（用于从仿真读取观测）
# 用法：sensordata[ MJC_SENSOR_TO_ISAAC[isaac_idx] ] 得到 ISAAC 顺序的关节位置
# ──────────────────────────────────────────────────────────
MJC_SENSOR_TO_ISAAC = [
    7,   # ISAAC[0]  L_hip_yaw         <- MJC 传感器[7]
    8,   # ISAAC[1]  R_hip_yaw         <- MJC 传感器[8]
    6,   # ISAAC[2]  torso             <- MJC 传感器[6]
    3,   # ISAAC[3]  L_hip_roll        <- MJC 传感器[3]
    0,   # ISAAC[4]  R_hip_roll        <- MJC 传感器[0]
    16,  # ISAAC[5]  L_shoulder_pitch  <- MJC 传感器[16]
    12,  # ISAAC[6]  R_shoulder_pitch  <- MJC 传感器[12]
    4,   # ISAAC[7]  L_hip_pitch       <- MJC 传感器[4]
    1,   # ISAAC[8]  R_hip_pitch       <- MJC 传感器[1]
    17,  # ISAAC[9]  L_shoulder_roll   <- MJC 传感器[17]
    13,  # ISAAC[10] R_shoulder_roll   <- MJC 传感器[13]
    5,   # ISAAC[11] L_knee            <- MJC 传感器[5]
    2,   # ISAAC[12] R_knee            <- MJC 传感器[2]
    18,  # ISAAC[13] L_shoulder_yaw    <- MJC 传感器[18]
    14,  # ISAAC[14] R_shoulder_yaw    <- MJC 传感器[14]
    10,  # ISAAC[15] L_ankle           <- MJC 传感器[10]
    11,  # ISAAC[16] R_ankle           <- MJC 传感器[11]
    19,  # ISAAC[17] L_elbow           <- MJC 传感器[19]
    15,  # ISAAC[18] R_elbow           <- MJC 传感器[15]
]

# ──────────────────────────────────────────────────────────
# IsaacLab 顺序 → MJC ctrl 顺序（用于将 PD 扭矩写入仿真）
# 用法：ctrl[ ISAAC_TO_MJC_CTRL[isaac_idx] ] = tau_isaac[isaac_idx]
# 注意：MJC[9]（unused）被跳过，不在 19 维动作中
# ──────────────────────────────────────────────────────────
ISAAC_TO_MJC_CTRL = [
    7,   # MJC ctrl[7]  L_hip_yaw         <- ISAAC 动作[0]
    8,   # MJC ctrl[8]  R_hip_yaw         <- ISAAC 动作[1]
    6,   # MJC ctrl[6]  torso             <- ISAAC 动作[2]
    3,   # MJC ctrl[3]  L_hip_roll        <- ISAAC 动作[3]
    0,   # MJC ctrl[0]  R_hip_roll        <- ISAAC 动作[4]
    16,  # MJC ctrl[16] L_shoulder_pitch  <- ISAAC 动作[5]
    12,  # MJC ctrl[12] R_shoulder_pitch  <- ISAAC 动作[6]
    4,   # MJC ctrl[4]  L_hip_pitch       <- ISAAC 动作[7]
    1,   # MJC ctrl[1]  R_hip_pitch       <- ISAAC 动作[8]
    17,  # MJC ctrl[17] L_shoulder_roll   <- ISAAC 动作[9]
    13,  # MJC ctrl[13] R_shoulder_roll   <- ISAAC 动作[10]
    5,   # MJC ctrl[5]  L_knee            <- ISAAC 动作[11]
    2,   # MJC ctrl[2]  R_knee            <- ISAAC 动作[12]
    18,  # MJC ctrl[18] L_shoulder_yaw    <- ISAAC 动作[13]
    14,  # MJC ctrl[14] R_shoulder_yaw    <- ISAAC 动作[14]
    10,  # MJC ctrl[10] L_ankle           <- ISAAC 动作[15]
    11,  # MJC ctrl[11] R_ankle           <- ISAAC 动作[16]
    19,  # MJC ctrl[19] L_elbow           <- ISAAC 动作[17]
    15,  # MJC ctrl[15] R_elbow           <- ISAAC 动作[18]
]

# IsaacLab 顺序的默认关节位置（站立姿态，与训练代码 tienkung.py 一致）
DEFAULT_DOF_POS_ISAAC = np.array([
    0.0,   # ISAAC[0]  L_hip_yaw     左髋偏航
    0.0,   # ISAAC[1]  R_hip_yaw     右髋偏航
    0.0,   # ISAAC[2]  torso         躯干
    0.0,   # ISAAC[3]  L_hip_roll    左髋横滚
    0.0,   # ISAAC[4]  R_hip_roll    右髋横滚
    0.2,   # ISAAC[5]  L_shoulder_pitch  左肩俯仰（向前抬）
    0.2,   # ISAAC[6]  R_shoulder_pitch  右肩俯仰（向前抬）
    -0.28, # ISAAC[7]  L_hip_pitch   左髋俯仰（膝盖向后弯）
    -0.28, # ISAAC[8]  R_hip_pitch   右髋俯仰（膝盖向后弯）
    0.0,   # ISAAC[9]  L_shoulder_roll  左肩横滚
    0.0,   # ISAAC[10] R_shoulder_roll  右肩横滚
    0.79,  # ISAAC[11] L_knee        左膝（向前跪）
    0.79,  # ISAAC[12] R_knee        右膝（向前跪）
    0.0,   # ISAAC[13] L_shoulder_yaw  左肩偏航
    0.0,   # ISAAC[14] R_shoulder_yaw  右肩偏航
    -0.52, # ISAAC[15] L_ankle       左踝（足尖抬）
    -0.52, # ISAAC[16] R_ankle       右踝（足尖抬）
    0.32,  # ISAAC[17] L_elbow       左肘（手臂弯曲）
    0.32,  # ISAAC[18] R_elbow       右肘（手臂弯曲）
], dtype=np.float64)

# PD 增益 —— config.py 中的值已经是 ISAAC 分组顺序
KP_ISAAC = np.array(config.KP, dtype=np.float64) * config.KP_SCALE
KD_ISAAC = np.array(config.KD, dtype=np.float64) * config.KD_SCALE

# IsaacLab 顺序的关节名称（调试打印用）
ISAAC_JOINT_NAMES = [
    "left_hip_yaw_joint", "right_hip_yaw_joint", "torso_joint",
    "left_hip_roll_joint", "right_hip_roll_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_hip_pitch_joint", "right_hip_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_knee_joint", "right_knee_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_ankle_joint", "right_ankle_joint",
    "left_elbow_joint", "right_elbow_joint",
]

# MuJoCo qpos（运动树）的默认值 —— 仅用于内部 reset
# qpos 使用深度优先的树顺序（左腿先），与 ISAAC 顺序不同！
_QPOS_TREE_DEFAULTS = np.array([
    0.0, 0.0, -0.28, 0.79, -0.52,  # left leg  左腿
    0.0, 0.0, -0.28, 0.79, -0.52,  # right leg 右腿
    0.0,                             # torso     躯干
    0.2, 0.0, 0.0, 0.32,            # left arm  左臂
    0.2, 0.0, 0.0, 0.32,            # right arm 右臂
    0.0,                             # not_use   未使用
], dtype=np.float64)

# 步态参数从 config.TASK_CONFIGS[task_type] 读取（见 H1PolicyBridge.__init__）


# =====================================================================
#  ActionDelayBuffer: 环形缓冲，模拟真实机器人的动作延迟
#
# 【为什么需要延迟？】
# 真实机器人中，策略输出的动作不会立即生效，存在：
# 1. 通信延迟：DDS/以太网传输延迟 (~几 ms)
# 2. 计算延迟：电机控制器的 PD 计算周期
# 3. 机械延迟：电机扭矩建立的物理过程
# 如果训练时不考虑延迟，sim2real 效果会很差
#
# 【实现原理】
# 1. 固定大小的环形缓冲区，reset 时预填充零
# 2. 每个 episode 随机选择一个固定延迟（在 [min, max] 范围内）
# 3. compute() 存入最新动作，返回 `delay` 步之前的旧动作
# 4. 这与 IsaacLab 训练中的 set_time_lag 行为完全一致
# =====================================================================
class ActionDelayBuffer:
    """环形缓冲，模拟 IsaacLab 的 DelayBuffer 实现动作延迟。

    与训练行为完全一致：
    - 固定大小环形缓冲区，初始化/重置时预填充零
    - 每 episode 固定延迟：重置时在 [min_delay, max_delay] 中随机选择
      然后整个 episode 都使用这个延迟值（与训练的 set_time_lag 一致）
    - compute() 存入最新动作，返回 `delay` 步之前的旧动作

    参数:
        min_delay: 最小延迟步数（含）
        max_delay: 最大延迟步数（含）
        num_actions: 动作向量维度（默认 19）
    """

    def __init__(self, min_delay=0, max_delay=0, num_actions=19):
        self.min_delay = min_delay
        self.max_delay = max_delay
        # 使用固定种子的随机数生成器（保证可复现）
        self._rng = np.random.RandomState(42)
        # 每个 episode 随机选择一个固定延迟步
        self._fixed_delay = self._rng.randint(min_delay, max_delay + 1) if max_delay > 0 else 0
        # 预分配环形缓冲区（max_delay+1 足够，因为只需回溯到 max_delay 步前）
        self._size = max_delay + 1 if max_delay > 0 else 1
        self._buffer = [np.zeros(num_actions, dtype=np.float64) for _ in range(self._size)]
        self._idx = 0

    def compute(self, action):
        """存入最新动作，返回延迟后的动作用于物理仿真。

        训练时：每个环境在 reset 时设置固定的 time_lag。缓冲区
        存入最新动作，返回 fixed_delay 步之前的旧动作。

        参数:
            action: 策略最新输出的动作 (np.ndarray, shape=(num_actions,)).

        返回:
            延迟后的动作 (np.ndarray).
        """
        if self.max_delay <= 0:
            return action.copy()

        # 存入当前索引，环形前进
        self._buffer[self._idx][:] = action
        # 返回 fixed_delay 步之前的动作
        return_idx = (self._idx - self._fixed_delay) % self._size
        result = self._buffer[return_idx]
        self._idx = (self._idx + 1) % self._size
        return result

    def reset(self):
        """重置缓冲区：重新随机选择延迟，重新用零填充缓冲区。"""
        self._fixed_delay = self._rng.randint(self.min_delay, self.max_delay + 1) if self.max_delay > 0 else 0
        for buf in self._buffer:
            buf[:] = 0.0
        self._idx = 0


# =====================================================================
#  H1PolicyBridge: sim2sim 桥接，直接在 MuJoCo 中运行策略推理
#
# 【核心功能】
# 1. 关节顺序映射：MuJoCo 20 执行器 ↔ IsaacLab 19 自由度
# 2. 观测构建：每步 72 维 × 10 步历史 = 720 维输入给策略
# 3. PD 扭矩控制：策略输出动作 → 目标位置 → PD 计算扭矩 → MuJoCo
# 4. 步态相位计算：用于支持周期性运动（如走/跑）
#
# 【数据流】
# MuJoCo sensordata → MJC_SENSOR_TO_ISAAC → dof_pos/dof_vel → 观测构建
#    ↓ (720 维历史)
# 策略网络 (TorchScript .pt)
#    ↓ (19 维动作)
# 动作延迟缓冲 → action_scale → 目标位置 → PD 计算扭矩
#    ↓ (ISAAC_TO_MJC_CTRL 映射)
# MuJoCo ctrl[] → 物理步进
# =====================================================================
class H1PolicyBridge:
    """
    H1 的 Sim2Sim 桥接：加载训练好的 TorchScript 策略，
    直接在 MuJoCo 中运行推理。

    处理内容：
    - 关节顺序重映射（MuJoCo 20 执行器 ↔ IsaacLab 19 自由度）
    - 观测构建（每步 72 维，10 步历史 = 720 维）
    - PD 扭矩控制 + 动作平滑滤波
    - 步态相位计算
    """

    NUM_OBS_PER_STEP = 72           # 每步观测维度
    ACTOR_OBS_HISTORY_LENGTH = 10    # 策略输入的历史步数

    def __init__(self, mj_model, mj_data, policy_path, task_type="walk"):
        self.mj_model = mj_model
        self.mj_data = mj_data

        # 验证执行器数量匹配 H1 的 20 个
        assert self.mj_model.nu == NUM_MJC_ACTUATORS, (
            f"Expected {NUM_MJC_ACTUATORS} actuators for H1, got {self.mj_model.nu}"
        )

        # ──────────────────────────────────────────────────────────
        # 加载 TorchScript 策略模型（.pt 文件，训练时导出）
        # ──────────────────────────────────────────────────────────
        if not os.path.isfile(policy_path):
            raise FileNotFoundError(f"Policy not found: {policy_path}")
        self.policy = torch.jit.load(policy_path)
        self.policy.eval()  # 评估模式（关闭 dropout/batch norm 训练行为）
        self.device = torch.device("cpu")  # CPU 推理即可
        print(f"[H1PolicyBridge] Loaded policy: {policy_path}")

        # ──────────────────────────────────────────────────────────
        # 控制参数
        # ──────────────────────────────────────────────────────────
        self.dt = config.SIMULATE_DT          # 物理仿真步长
        self.decimation = config.DECIMATION    # 策略执行频率（每 decimation 步物理执行一次策略）
        self.policy_dt = self.decimation * self.dt  # 策略执行周期
        self.action_scale = config.ACTION_SCALE      # 动作缩放系数（策略输出为 tanh 归一化）
        self.clip_actions = config.CLIP_ACTIONS      # 动作裁剪阈值
        self.clip_observations = config.CLIP_OBSERVATIONS  # 观测裁剪阈值
        self.use_pd_torque = config.USE_PD_TORQUE    # 是否使用 PD 扭矩控制（推荐 True）
        self.action_smoothing = config.ACTION_SMOOTHING  # 一阶低通滤波系数（sim2real 鲁棒性）

        # ──────────────────────────────────────────────────────────
        # 状态变量
        # ──────────────────────────────────────────────────────────
        self.action = np.zeros(NUM_ACTION, dtype=np.float64)           # 策略最新输出动作
        self.action_filtered = DEFAULT_DOF_POS_ISAAC.copy()            # 滤波后的目标位置
        self.dof_pos = np.zeros(NUM_ACTION, dtype=np.float64)          # 当前关节位置（ISAAC 顺序）
        self.dof_vel = np.zeros(NUM_ACTION, dtype=np.float64)          # 当前关节速度（ISAAC 顺序）
        self.command_vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)  # 指令速度 [vx, vy, yaw]
        self.episode_length_buf = 0                                      # 当前 episode 步数
        self._step_counter = 0                                         # 子步计数器（用于策略频率降采样）

        # ──────────────────────────────────────────────────────────
        # 动作延迟（从任务配置读取）
        # ──────────────────────────────────────────────────────────
        _task_cfg = config.TASK_CONFIGS[task_type]
        self.action_delay_enable = _task_cfg.action_delay_enable
        if self.action_delay_enable:
            self.action_buffer = ActionDelayBuffer(
                min_delay=_task_cfg.action_delay_min,
                max_delay=_task_cfg.action_delay_max,
            )
            print(f"[H1PolicyBridge] Action delay ENABLED: min={_task_cfg.action_delay_min}, max={_task_cfg.action_delay_max}")
        else:
            self.action_buffer = None
            print("[H1PolicyBridge] Action delay DISABLED")

        # ──────────────────────────────────────────────────────────
        # 观测历史缓冲区（展平，最旧在前，最新在后）
        # 大小：72 × 10 = 720 维 —— 这是策略的输入维度
        # ──────────────────────────────────────────────────────────
        self.obs_history = np.zeros(
            self.NUM_OBS_PER_STEP * self.ACTOR_OBS_HISTORY_LENGTH, dtype=np.float32
        )

        # ──────────────────────────────────────────────────────────
        # 步态参数（从任务配置读取）
        # 用于给策略提供周期性提示，支持不同频率的走/跑
        # ──────────────────────────────────────────────────────────
        self.gait_cycle = _task_cfg.gait_cycle  # 步态周期（秒）
        self.gait_phase = np.zeros(2)            # 左右脚相位 [0, 1)
        self.phase_offset = np.array([
            _task_cfg.gait_phase_offset_l,  # 左脚相位偏移
            _task_cfg.gait_phase_offset_r,  # 右脚相位偏移
        ])
        self.phase_ratio = np.array([
            _task_cfg.gait_air_ratio_l,  # 左脚空中比例
            _task_cfg.gait_air_ratio_r,  # 右脚空中比例
        ])
        print(f"[H1PolicyBridge] Task: {task_type}, gait_cycle={self.gait_cycle}s")

        # 缓存 MuJoCo 执行器参数用于 PD 控制
        self._cache_actuator_params()

        # 重置到训练时的默认站立姿态
        self.reset_to_default_pose()

        if config.PRINT_SCENE_INFORMATION:
            self._print_mapping_info()

    def _cache_actuator_params(self):
        """缓存 MuJoCo 执行器的扭矩限制参数，用于 PD 输出时的裁剪。"""
        self.act_forcerange = self.mj_model.actuator_forcerange[:NUM_MJC_ACTUATORS, :].copy().astype(np.float64)
        self.act_forcelimited = self.mj_model.actuator_forcelimited[:NUM_MJC_ACTUATORS].copy()
        self._sat_count = 0  # 扭矩饱和的关节计数（用于调试）

    def reset_to_default_pose(self):
        """重置 MuJoCo qpos/qvel 到训练时的默认站立姿态。

        注意：qpos 使用运动树的深度优先顺序（与 ISAAC 顺序不同），
        然后填充 obs_history 缓冲区，确保策略在第 0 步就看到有效的 720 维输入
        （而不是 90% 的零）。
        """
        # 基座：xyz 位置 + wxyz 四元数（高度 0.98m，站立姿态）
        self.mj_data.qpos[:7] = [0, 0, 0.98, 1, 0, 0, 0]
        # 关节位置（运动树顺序，非 ISAAC 顺序）
        self.mj_data.qpos[7:7 + NUM_MJC_ACTUATORS] = _QPOS_TREE_DEFAULTS
        self.mj_data.qvel[:] = 0.0
        mujoco.mj_forward(self.mj_model, self.mj_data)  # 前向运动学计算

        # 用初始观测填充历史缓冲区
        self.obs_history[:] = 0.0
        for _ in range(self.ACTOR_OBS_HISTORY_LENGTH):
            self.get_obs()

    def _print_mapping_info(self):
        """打印 MuJoCo <-> ISAAC 关节映射表，用于调试验证。"""
        print("\n[H1PolicyBridge] Joint mapping (MJC sensor -> ISAAC order):")
        for isaac_idx in range(NUM_ACTION):
            mjc_idx = MJC_SENSOR_TO_ISAAC[isaac_idx]
            print(f"  ISAAC[{isaac_idx:2d}] {ISAAC_JOINT_NAMES[isaac_idx]:30s} <- MJC sensor[{mjc_idx:2d}]")
        print("\nISAAC order -> MJC ctrl order:")
        for isaac_idx in range(NUM_ACTION):
            mjc_idx = ISAAC_TO_MJC_CTRL[isaac_idx]
            print(f"  ISAAC[{isaac_idx:2d}] -> MJC ctrl[{mjc_idx:2d}]")
        print()

    # ──────────────────────────────────────────────────────────
    # 观测构建
    # ──────────────────────────────────────────────────────────

    def get_obs(self):
        """
        从 MuJoCo 传感器和内部状态构建 72 维观测，
        然后更新 10 步历史缓冲区（总共 720 维）。
        所有关节数据使用 ISAAC 分组顺序，与训练格式完全一致。

        【观测组成（72 维）】
         3 维：角速度（IMU 陀螺仪）
         3 维：重力投影向量（姿态估计）
         3 维：指令速度 [vx, vy, yaw]
        19 维：关节位置偏差（当前 - 默认，ISAAC 顺序）
        19 维：关节速度（ISAAC 顺序）
        19 维：上一步动作（裁剪后）
         2 维：sin(2π·步态相位)
         2 维：cos(2π·步态相位)
         2 维：空中时间比例
        ---
        72 维 × 10 步历史 = 720 维策略输入
        """
        # 读取电机传感器：sensordata 布局 = [位置(20), 速度(20), 扭矩(20), IMU...]
        raw_pos = self.mj_data.sensordata[:NUM_MJC_ACTUATORS]
        raw_vel = self.mj_data.sensordata[NUM_MJC_ACTUATORS:2 * NUM_MJC_ACTUATORS]

        # 从 MJC 传感器顺序重映射到 ISAAC 分组顺序
        dof_pos_isaac = raw_pos[MJC_SENSOR_TO_ISAAC]
        dof_vel_isaac = raw_vel[MJC_SENSOR_TO_ISAAC]
        self.dof_pos = dof_pos_isaac
        self.dof_vel = dof_vel_isaac

        # 读取 IMU 数据（传感器偏移 = 3×20 = 60）
        imu_base = 3 * NUM_MJC_ACTUATORS
        imu_quat = self.mj_data.sensordata[imu_base:imu_base + 4]  # 四元数 (w,x,y,z)
        imu_gyro = self.mj_data.sensordata[imu_base + 4:imu_base + 7]  # 陀螺仪（角速度）

        ang_vel = imu_gyro.astype(np.float64)

        # 重力投影向量：将世界系 [0,0,-1] 旋转到机体坐标系
        # MuJoCo 的 framequat 是 wxyz 格式，我们需要转为 xyzw 供四元数运算
        q_xyzw = np.array([imu_quat[1], imu_quat[2], imu_quat[3], imu_quat[0]])
        projected_gravity = self.quat_rotate_inverse(q_xyzw, np.array([0.0, 0.0, -1.0]))

        # 拼接完整观测向量（72 维）
        obs = np.concatenate([
            ang_vel,                                                              # 3
            projected_gravity,                                                    # 3
            self.command_vel,                                                     # 3
            (dof_pos_isaac - DEFAULT_DOF_POS_ISAAC),                             # 19（ISAAC 顺序）
            dof_vel_isaac,                                                        # 19（ISAAC 顺序）
            np.clip(self.action, -self.clip_actions, self.clip_actions),          # 19（ISAAC 顺序）
            np.sin(2 * np.pi * self.gait_phase),                                  # 2
            np.cos(2 * np.pi * self.gait_phase),                                  # 2
            self.phase_ratio,                                                     # 2
        ]).astype(np.float32)

        # 滚动历史缓冲区：最旧数据移出，最新数据追加到末尾
        self.obs_history = np.roll(self.obs_history, shift=-self.NUM_OBS_PER_STEP)
        self.obs_history[-self.NUM_OBS_PER_STEP:] = obs

        # 返回裁剪后的完整历史观测
        return np.clip(self.obs_history, -self.clip_observations, self.clip_observations)

    # ──────────────────────────────────────────────────────────
    # 控制相关
    # ──────────────────────────────────────────────────────────

    def _read_motor_state_isaac(self):
        """从 sensordata 读取最新的关节位置/速度，重映射到 ISAAC 顺序。"""
        pos = self.mj_data.sensordata[:NUM_MJC_ACTUATORS]
        vel = self.mj_data.sensordata[NUM_MJC_ACTUATORS:2 * NUM_MJC_ACTUATORS]
        return pos[MJC_SENSOR_TO_ISAAC], vel[MJC_SENSOR_TO_ISAAC]

    def _position_control(self, action_isaac):
        """
        位置控制模式：动作 → 缩放后的目标位置 → PD 扭矩 → MJC ctrl 顺序。

        h1.xml 使用 <motor> 执行器（ctrl = 扭矩），所以必须从目标位置
        计算 PD 扭矩，然后将扭矩写入 ctrl。使用 KP_ISAAC/KD_ISAAC 增益。
        所有内部计算使用 ISAAC 分组顺序。
        """
        q_des = action_isaac * self.action_scale + DEFAULT_DOF_POS_ISAAC
        dof_pos, dof_vel = self._read_motor_state_isaac()

        # PD 扭矩：τ = Kp·(q_des - q) - Kd·q_dot
        tau = KP_ISAAC * (q_des - dof_pos) - KD_ISAAC * dof_vel

        # 转换到 MuJoCo ctrl 顺序
        ctrl = np.zeros(NUM_MJC_ACTUATORS, dtype=np.float64)
        for isaac_idx in range(NUM_ACTION):
            ctrl[ISAAC_TO_MJC_CTRL[isaac_idx]] = tau[isaac_idx]
        return ctrl

    def _smooth_action(self, action_isaac):
        """一阶指数平滑滤波，提升 sim2real 鲁棒性（避免动作突变）。"""
        alpha = self.action_smoothing
        if alpha <= 0.0:
            self.action_filtered = action_isaac.copy()
        else:
            self.action_filtered = (1.0 - alpha) * self.action_filtered + alpha * action_isaac
        return self.action_filtered

    def _pd_control(self):
        """
        PD 外环控制：ISAAC 顺序计算扭矩，按执行器限制裁剪，直接写入 ctrl。
        每次子步都重新读取传感器数据，保证 decimation 循环中的正确性。
        使用 _compute_desired_position() 设置的 _q_des_isaac_smooth。
        """
        # 每次都读取最新传感器数据，映射到 ISAAC 顺序
        dof_pos, dof_vel = self._read_motor_state_isaac()

        # PD 扭矩计算（ISAAC 顺序）
        # sim2real 模式下额外乘以安全裕度，防止真实电机过载
        kp = KP_ISAAC * config.TORQUE_SAFETY_MARGIN if config.BRIDGE_MODE == "sim2real" else KP_ISAAC
        kd = KD_ISAAC * config.TORQUE_SAFETY_MARGIN if config.BRIDGE_MODE == "sim2real" else KD_ISAAC

        q_des = self._q_des_isaac_smooth  # 每策略步计算一次，带平滑
        tau = kp * (q_des - dof_pos) - kd * dof_vel

        # 从 ISAAC 顺序转换到 MuJoCo 执行器顺序
        tau_mjc = np.zeros(NUM_MJC_ACTUATORS, dtype=np.float64)
        for isaac_idx in range(NUM_ACTION):
            tau_mjc[ISAAC_TO_MJC_CTRL[isaac_idx]] = tau[isaac_idx]

        # 按执行器扭矩限制裁剪
        sat = np.zeros(NUM_MJC_ACTUATORS, dtype=bool)
        for i in range(NUM_MJC_ACTUATORS):
            if self.act_forcelimited[i]:
                fmin, fmax = self.act_forcerange[i]
                if config.BRIDGE_MODE == "sim2real":
                    margin = config.TORQUE_SAFETY_MARGIN
                    fmin *= margin
                    fmax *= margin
                if tau_mjc[i] < fmin + 1e-6 or tau_mjc[i] > fmax - 1e-6:
                    sat[i] = True
                tau_mjc[i] = np.clip(tau_mjc[i], fmin, fmax)
        self._sat_count = int(np.sum(sat))  # 记录饱和的执行器数量

        # 对于 h1.xml 中的 <motor> 执行器：ctrl = τ（直接扭矩命令）
        return tau_mjc

    # ──────────────────────────────────────────────────────────
    # 主步进函数
    # ──────────────────────────────────────────────────────────

    def _compute_desired_position(self, action_isaac):
        """从动作计算带平滑的目标位置（ISAAC 顺序）。
        每策略步调用一次，在 decimation 循环之前。"""
        q_des = action_isaac * self.action_scale + DEFAULT_DOF_POS_ISAAC
        self._q_des_isaac_smooth = self._smooth_action(q_des)

    def step(self):
        """
        执行一次策略-decimation 周期：
        1. 构建观测（720 维历史）
        2. 策略网络推理
        3. 预热阶段：前 N 步逐渐释放策略控制权（避免起步摔倒）
        4. 计算目标位置（带平滑，每策略步一次）
        5. decimation 次物理子步：每步都重新计算 PD 扭矩
        """
        import torch

        # ──────────────────────────────────────────────────────────
        # 1. 构建观测 + 策略推理
        # ──────────────────────────────────────────────────────────
        obs = self.get_obs()
        self.action[:] = self.policy(
            torch.tensor(obs, dtype=torch.float32)
        ).detach().numpy()[:NUM_ACTION]
        self.action = np.clip(self.action, -self.clip_actions, self.clip_actions)

        # ──────────────────────────────────────────────────────────
        # 2. 预热：前 N 步将动作向零（默认姿态）混合
        #    防止策略在 episode 开始时输出过激动作导致摔倒
        # ──────────────────────────────────────────────────────────
        warmup = config.WARMUP_STEPS
        if warmup > 0 and self.episode_length_buf < warmup:
            alpha = float(self.episode_length_buf) / float(warmup)  # 0 → 1 线性增加
            self.action *= alpha  # 逐渐释放策略控制权

        # ──────────────────────────────────────────────────────────
        # 3. 动作延迟：存入最新动作，取出延迟后的动作用于物理控制
        #    注意：self.action 保持最新用于下一次观测构建
        # ──────────────────────────────────────────────────────────
        if self.action_delay_enable and self.action_buffer is not None:
            physics_action = self.action_buffer.compute(self.action.copy())
        else:
            physics_action = self.action

        # 计算目标位置（带平滑）—— 每策略步只计算一次
        self._compute_desired_position(physics_action)

        # ──────────────────────────────────────────────────────────
        # 4. decimation 次物理子步：每步都重新读取传感器并计算 PD 扭矩
        #    这模拟真实机器人：策略 50Hz，PD 控制器 500Hz
        # ──────────────────────────────────────────────────────────
        for _ in range(self.decimation):
            if self.use_pd_torque:
                self.mj_data.ctrl[:] = self._pd_control()
            else:
                self.mj_data.ctrl[:] = self._position_control(physics_action)
            mujoco.mj_step(self.mj_model, self.mj_data)

        # 更新 episode 计数器和步态相位
        self.episode_length_buf += 1
        self._calculate_gait_para()

        # 可选：打印扭矩饱和警告
        if config.ENABLE_TORQUE_SATURATION_LOG and self._sat_count > 0:
            print(f"[PD] step={self.episode_length_buf} torque saturation: {self._sat_count}/{NUM_MJC_ACTUATORS}")

    def compute_pd_torque(self):
        """
        供外部仿真循环（如 sim2real）调用：按策略频率（decimation）降采样推理，
        每次调用都使用最新 sensordata 重新计算 PD 扭矩返回 MJC 顺序的 ctrl 数组。

        调用方负责将返回的扭矩写入 mj_data.ctrl 并调用 mj_step()。
        此方法不会调用 mj_step()。
        """
        import torch

        # 每 decimation 步运行一次策略推理更新目标位置
        if self._step_counter % self.decimation == 0:
            obs = self.get_obs()
            self.action[:] = self.policy(
                torch.tensor(obs, dtype=torch.float32)
            ).detach().numpy()[:NUM_ACTION]
            self.action = np.clip(self.action, -self.clip_actions, self.clip_actions)

            warmup = config.WARMUP_STEPS
            if warmup > 0 and self.episode_length_buf < warmup:
                alpha = float(self.episode_length_buf) / float(warmup)
                self.action *= alpha

            if self.action_delay_enable and self.action_buffer is not None:
                physics_action = self.action_buffer.compute(self.action.copy())
            else:
                physics_action = self.action

            self._compute_desired_position(physics_action)
            self.episode_length_buf += 1
            self._calculate_gait_para()

        self._step_counter += 1

        # 每次调用都使用最新 sensordata 计算 PD 扭矩
        if self.use_pd_torque:
            return self._pd_control()
        else:
            return self._position_control(self._q_des_isaac_smooth)

    # ──────────────────────────────────────────────────────────
    # 步态相位计算
    # ──────────────────────────────────────────────────────────

    def _calculate_gait_para(self):
        """计算步态相位，用于给策略提供周期性提示。
        相位范围 [0, 1)，根据步数和步态周期自动更新。"""
        t = self.episode_length_buf * self.policy_dt / self.gait_cycle
        self.gait_phase[0] = (t + self.phase_offset[0]) % 1.0  # 左脚相位
        self.gait_phase[1] = (t + self.phase_offset[1]) % 1.0  # 右脚相位

    # ──────────────────────────────────────────────────────────
    # 指令速度控制
    # ──────────────────────────────────────────────────────────

    def adjust_command_vel(self, idx, increment):
        """调整指令速度（键盘控制用）。"""
        self.command_vel[idx] += increment
        self.command_vel[idx] = np.clip(self.command_vel[idx], -1.0, 1.0)

    def reset(self):
        """重置 episode：回到默认姿态，预热观测历史，动作归零。"""
        self.action[:] = 0.0
        self.action_filtered = DEFAULT_DOF_POS_ISAAC.copy()
        self.episode_length_buf = 0
        self.command_vel[:] = 0.0
        self.gait_phase[:] = 0.0
        if self.action_buffer is not None:
            self.action_buffer.reset()
        self.reset_to_default_pose()  # 同时填充 obs_history
        print("[H1PolicyBridge] Episode reset.")

    # ──────────────────────────────────────────────────────────
    # 数学工具函数
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def quat_rotate_inverse(q, v):
        """用四元数 q 的逆旋转向量 v（q 为 x,y,z,w 格式）。
        等价于 v' = R(q)^T · v，用于将世界系向量转到机体坐标系。"""
        q_w = q[-1]
        q_vec = q[:3]
        a = v * (2.0 * q_w**2 - 1.0)
        b = np.cross(q_vec, v) * q_w * 2.0
        c = q_vec * np.dot(q_vec, v) * 2.0
        return a - b + c


# =====================================================================
#  UnitreeSdk2Bridge: sim2real 的 DDS 桥接（对接外部控制器）
#
# 【工作模式】
# 此桥接用于 sim2real 模式：MuJoCo 仿真作为虚拟机器人，
# 通过 DDS 协议与外部控制器通信。外部控制器可以是：
# - Unitree Go2 的官方 SDK
# - 用户自定义的 Python/C++ 控制器
# - 训练好的策略网络（独立进程）
#
# 【DDS 数据流】
# MuJoCo 传感器 → 打包为 low_state 消息 → 发布到 DDS 主题 "rt/lowstate"
#       ↓（外部控制器读取并计算）
# DDS 主题 "rt/lowcmd" → LowCmdHandler 解析 → 写入 MuJoCo ctrl[]
#
# 【与真实机器人的一致性】
# - 消息定义与 Unitree SDK 完全相同（.idl 生成的 Python 类）
# - 发布频率与真实机器人一致（low_state: dt, wireless: 100Hz）
# - 扭矩限制与真实电机一致（含安全裕度）
# =====================================================================

# DDS 主题名称（与 Unitree SDK 完全一致）
TOPIC_LOWCMD = "rt/lowcmd"
TOPIC_LOWSTATE = "rt/lowstate"
TOPIC_HIGHSTATE = "rt/sportmodestate"
TOPIC_WIRELESS_CONTROLLER = "rt/wirelesscontroller"

MOTOR_SENSOR_NUM = 3        # 每个电机 3 个传感器：位置、速度、扭矩
NUM_MOTOR_IDL_GO = 20       # GO 系列电机数（H1/Go2）
NUM_MOTOR_IDL_HG = 35       # HG 系列电机数（G1）


class UnitreeSdk2Bridge:
    """
    Unitree SDK2 的 MuJoCo 桥接：模拟真实机器人的 DDS 接口。
    发布传感器数据，订阅控制指令，实现仿真与外部控制器的闭环。
    """

    def __init__(self, mj_model, mj_data, locker=None):
        self.mj_model = mj_model
        self.mj_data = mj_data
        self._locker = locker  # 共享锁，与仿真线程同步 mj_data 访问

        self.num_motor = self.mj_model.nu                          # 电机数量
        self.dim_motor_sensor = MOTOR_SENSOR_NUM * self.num_motor  # 电机传感器总维度
        self.have_imu_ = False                                     # 是否有 IMU 传感器
        self.have_frame_sensor_ = False                            # 是否有帧位置传感器
        self.dt = self.mj_model.opt.timestep                        # 仿真步长
        self.idl_type = (self.num_motor > NUM_MOTOR_IDL_GO)         # 消息类型选择

        self.joystick = None  # 游戏手柄对象

        # ======================================
        # 安全保护框架初始化 / Safety Framework
        # ======================================
        # 1. 紧急停止状态
        self._safety_estop_triggered = False
        self._safety_last_estop_log = 0.0  # 日志限流

        # 2. 通信看门狗 / Watchdog
        import time
        self._safety_last_lowcmd_time = None  # None = 还没收到过第一条指令
        self._safety_watchdog_active = config.ENABLE_SAFETY_WATCHDOG
        self._safety_watchdog_timeout = config.SAFETY_WATCHDOG_TIMEOUT_MS / 1000.0
        self._safety_first_lowcmd_received = False  # 是否已收到第一条指令
        self._safety_ever_connected = False  # 历史是否曾连上过（用于区分初始/重连）
        self._safety_lowcmd_count = 0  # 收到的低指令总数（调试用）

        # 3. 扭矩变化率限制 / Torque rate limit
        self._safety_last_ctrl = np.zeros(self.num_motor, dtype=np.float64)
        self._safety_torque_rate_log_counter = 0

        # 接收到的最近指令缓存（用于物理步频率 PD 扭矩重算，解决 DDS 延迟导致的摔倒）
        self._last_q_des = np.zeros(self.num_motor, dtype=np.float64)
        self._last_kp = np.zeros(self.num_motor, dtype=np.float64)
        self._last_kd = np.zeros(self.num_motor, dtype=np.float64)

        # 4. 扭矩饱和累积检测 / Saturation protection
        self._safety_saturation_counter = np.zeros(self.num_motor, dtype=np.int32)
        self._safety_derate_active = np.zeros(self.num_motor, dtype=bool)

        # 5. 传感器数据缓存（NaN 过滤用上一帧）/ Sensor history for NaN recovery
        self._safety_last_motor_pos = np.zeros(self.num_motor, dtype=np.float64)
        self._safety_last_motor_vel = np.zeros(self.num_motor, dtype=np.float64)
        self._safety_last_motor_tau = np.zeros(self.num_motor, dtype=np.float64)
        self._safety_last_imu_quat = np.array([1.0, 0.0, 0.0, 0.0])
        self._safety_last_imu_gyro = np.zeros(3, dtype=np.float64)
        self._safety_last_imu_acc = np.zeros(3, dtype=np.float64)

        # 6. 关节软限制缓存 / Joint soft limits
        self._joint_pos_min = np.zeros(self.num_motor, dtype=np.float64)
        self._joint_pos_max = np.zeros(self.num_motor, dtype=np.float64)

        # ──────────────────────────────────────────────────────────
        # 检测传感器布局
        # ──────────────────────────────────────────────────────────
        self.have_imu_ = False
        self.have_frame_sensor_ = False
        for i in range(self.dim_motor_sensor, self.mj_model.nsensor):
            name = mujoco.mj_id2name(
                self.mj_model, mujoco._enums.mjtObj.mjOBJ_SENSOR, i
            )
            if name == "imu_quat":
                self.have_imu_ = True
            if name == "frame_pos":
                self.have_frame_sensor_ = True

        # 缓存关节位置限制（从 MuJoCo XML 读取）
        for actuator_idx in range(self.num_motor):
            # 从执行器找到对应的关节 ID
            joint_id = self.mj_model.actuator_trnid[actuator_idx, 0]
            if joint_id >= 0 and joint_id < self.mj_model.njnt:
                jnt_range = self.mj_model.jnt_range[joint_id]
                # 软限制 = 硬限制 × 0.95
                self._joint_pos_min[actuator_idx] = jnt_range[0] * 0.95
                self._joint_pos_max[actuator_idx] = jnt_range[1] * 0.95

        # ──────────────────────────────────────────────────────────
        # 初始化 DDS 发布/订阅
        # ──────────────────────────────────────────────────────────
        # low_state：电机状态 + IMU + 无线遥控器
        self.low_state = LowState_default()
        self.low_state_puber = ChannelPublisher(TOPIC_LOWSTATE, LowState_)
        self.low_state_puber.Init()
        self.lowStateThread = RecurrentThread(
            interval=self.dt, target=self.PublishLowState, name="sim_lowstate"
        )
        self.lowStateThread.Start()

        # high_state：高速状态（位置、速度）
        self.high_state = unitree_go_msg_dds__SportModeState_()
        self.high_state_puber = ChannelPublisher(TOPIC_HIGHSTATE, SportModeState_)
        self.high_state_puber.Init()
        self.HighStateThread = RecurrentThread(
            interval=self.dt, target=self.PublishHighState, name="sim_highstate"
        )
        self.HighStateThread.Start()

        # wireless_controller：无线游戏手柄
        self.wireless_controller = unitree_go_msg_dds__WirelessController_()
        self.wireless_controller_puber = ChannelPublisher(
            TOPIC_WIRELESS_CONTROLLER, WirelessController_
        )
        self.wireless_controller_puber.Init()
        self.WirelessControllerThread = RecurrentThread(
            interval=0.01,  # 100Hz，与真实机器人一致
            target=self.PublishWirelessController,
            name="sim_wireless_controller",
        )
        self.WirelessControllerThread.Start()

        # low_cmd：订阅外部控制器发送的控制指令
        self.low_cmd_suber = ChannelSubscriber(TOPIC_LOWCMD, LowCmd_)
        self.low_cmd_suber.Init(self.LowCmdHandler, 10)  # 队列长度 10

        # 游戏手柄按键映射
        self.key_map = {
            "R1": 0, "L1": 1, "start": 2, "select": 3,
            "R2": 4, "L2": 5, "F1": 6, "F2": 7,
            "A": 8, "B": 9, "X": 10, "Y": 11,
            "up": 12, "right": 13, "down": 14, "left": 15,
        }

        # 安全启动信息打印
        print(f"[SAFETY] Watchdog: {'ENABLED' if config.ENABLE_SAFETY_WATCHDOG else 'DISABLED'} "
              f"(timeout={config.SAFETY_WATCHDOG_TIMEOUT_MS}ms)")
        print(f"[SAFETY] Fall detection: {'ENABLED' if config.ENABLE_FALL_DETECTION else 'DISABLED'}")
        print(f"[SAFETY] Torque rate limit: {'ENABLED' if config.ENABLE_TORQUE_RATE_LIMIT else 'DISABLED'}")
        print(f"[SAFETY] Saturation protection: {'ENABLED' if config.ENABLE_SATURATION_PROTECTION else 'DISABLED'}")
        print(f"[SAFETY] Command validation: {'ENABLED' if config.ENABLE_CMD_VALIDATION else 'DISABLED'}")

    def _safety_trigger_estop(self, reason: str):
        """触发紧急停机，所有电机扭矩置零。"""
        import time
        if not self._safety_estop_triggered:
            print(f"\n{'='*60}")
            print(f"[SAFETY] ⚠️  EMERGENCY STOP TRIGGERED!  ⚠️")
            print(f"[SAFETY] Reason: {reason}")
            print(f"{'='*60}\n")
            self._safety_estop_triggered = True
            self._safety_last_estop_log = time.time()
        # 强制所有电机扭矩为零
        for i in range(self.num_motor):
            self.mj_data.ctrl[i] = 0.0

    def _safety_check_nan_inf(self, value, name: str, motor_idx: int) -> bool:
        """检查数值是否为 NaN/Inf，是则返回 True。"""
        if np.isnan(value) or np.isinf(value):
            print(f"[SAFETY] Invalid {name} for motor {motor_idx}: {value}")
            return True
        return False

    def _apply_bootstrap_holding_torque(self):
        """
        阶段 0：首次收到外部指令前，用本地 PD 维持站立姿态，防止零扭矩导致摔倒。

        使用与 H1PolicyBridge 相同的 PD 增益（config.KP_ISAAC/KD_ISAAC）
        和默认关节位置，在 ISAAC 顺序下计算扭矩，映射到 MJC ctrl 顺序。
        当外部控制器首次发送 lowcmd 后，此函数不再写入 ctrl。
        """
        # 使用 ISAAC 顺序的 PD 增益和默认姿态
        dof_pos = self.mj_data.sensordata[:NUM_MJC_ACTUATORS]
        dof_vel = self.mj_data.sensordata[NUM_MJC_ACTUATORS:2 * NUM_MJC_ACTUATORS]

        dof_pos_isaac = dof_pos[MJC_SENSOR_TO_ISAAC]
        dof_vel_isaac = dof_vel[MJC_SENSOR_TO_ISAAC]

        tau_isaac = KP_ISAAC * (DEFAULT_DOF_POS_ISAAC - dof_pos_isaac) - KD_ISAAC * dof_vel_isaac

        # 映射到 MJC ctrl 顺序
        for isaac_idx in range(NUM_ACTION):
            mjc_idx = ISAAC_TO_MJC_CTRL[isaac_idx]
            self.mj_data.ctrl[mjc_idx] = tau_isaac[isaac_idx]

        # 确保 not_use_joint 为 0
        if self.num_motor >= 10:
            self.mj_data.ctrl[9] = 0.0

    def LowCmdHandler(self, msg: LowCmd_):
        """
        接收到外部控制器发送的 low_cmd 消息时的回调函数。
        解析每个电机的 PD 参数，计算扭矩并写入 MuJoCo ctrl[]。

        【控制公式】
            τ = τ_ff + Kp·(q_des - q_meas) + Kd·(dq_des - dq_meas)
        其中：
            τ_ff: 前馈扭矩（可选，直接补偿）
            q_des: 目标位置
            dq_des: 目标速度
            q_meas: 当前位置（从传感器读取）
            dq_meas: 当前速度（从传感器读取）

        【安全检查流程】
        1. 若 E-Stop 已触发：直接返回，所有电机保持 0 扭矩
        2. 更新看门狗时间戳
        3. 指令有效性检查（NaN/Inf、增益范围、位置范围）
        4. PD 扭矩计算
        5. 扭矩变化率限制
        6. 扭矩安全裕度裁剪
        """
        import time

        # ======================================
        # 安全检查 1: 紧急停机已触发 - 拒绝所有控制
        # ======================================
        if self._safety_estop_triggered:
            # 保持所有电机为 0 扭矩
            for i in range(self.num_motor):
                self.mj_data.ctrl[i] = 0.0
            # 限流日志
            if time.time() - self._safety_last_estop_log > 1.0:
                print("[SAFETY] E-STOP ACTIVE: All motor commands blocked!")
                self._safety_last_estop_log = time.time()
            return

        # ======================================
        # 安全检查 2: 更新看门狗时间戳
        # ======================================
        self._safety_last_lowcmd_time = time.time()

        self._safety_lowcmd_count += 1
        if self._safety_lowcmd_count <= 5 or self._safety_lowcmd_count % 500 == 0:
            q_des_sample = [msg.motor_cmd[i].q for i in [1, 2, 6]]
            print(f"[SAFETY] lowcmd #{self._safety_lowcmd_count}: "
                  f"q_des[1]={q_des_sample[0]:.3f}(R_hip_pitch,def=-0.28), "
                  f"q_des[2]={q_des_sample[1]:.3f}(R_knee,def=0.79), "
                  f"q_des[6]={q_des_sample[2]:.3f}(torso,def=0.0)")

        if self.mj_data is not None:
            # 获取共享锁，防止与仿真线程并发访问 mj_data
            if self._locker is not None:
                self._locker.acquire()
            try:
                # 在锁保护下标记已连接，确保主循环读取缓存时缓存已填充
                if not self._safety_first_lowcmd_received:
                    self._safety_first_lowcmd_received = True
                    if self._safety_ever_connected:
                        print("[SAFETY] 🔄 Controller reconnected! Switching to external control.")
                    else:
                        print("[SAFETY] ✅ First lowcmd received! Watchdog now active.")
                        self._safety_ever_connected = True

                for i in range(self.num_motor):
                    # 从 DDS 消息解析控制指令
                    cmd_tau = msg.motor_cmd[i].tau     # 前馈扭矩
                    cmd_kp = msg.motor_cmd[i].kp       # 比例增益
                    cmd_kd = msg.motor_cmd[i].kd       # 微分增益
                    q_des = msg.motor_cmd[i].q         # 目标位置
                    dq_des = msg.motor_cmd[i].dq       # 目标速度

                    # 缓存最近指令（供主循环 200Hz 物理步 PD 重算）
                    self._last_q_des[i] = q_des
                    self._last_kp[i] = cmd_kp
                    self._last_kd[i] = cmd_kd

                    # ======================================
                    # 安全检查 3: 指令有效性检查
                    # ======================================
                    if config.ENABLE_CMD_VALIDATION:
                        invalid = False
                        # 检查 NaN/Inf
                        if self._safety_check_nan_inf(cmd_tau, "tau", i): invalid = True
                        if self._safety_check_nan_inf(cmd_kp, "kp", i): invalid = True
                        if self._safety_check_nan_inf(cmd_kd, "kd", i): invalid = True
                        if self._safety_check_nan_inf(q_des, "q_des", i): invalid = True
                        if self._safety_check_nan_inf(dq_des, "dq_des", i): invalid = True

                        # 检查增益范围
                        if cmd_kp < 0 or cmd_kp > config.MAX_KP_GAIN:
                            print(f"[SAFETY] kp out of range for motor {i}: {cmd_kp}")
                            invalid = True
                        if cmd_kd < 0 or cmd_kd > config.MAX_KD_GAIN:
                            print(f"[SAFETY] kd out of range for motor {i}: {cmd_kd}")
                            invalid = True

                        # 检查目标位置是否在关节软限制内
                        if q_des < self._joint_pos_min[i] or q_des > self._joint_pos_max[i]:
                            print(f"[SAFETY] q_des out of soft limit for motor {i}: {q_des:.3f} "
                                  f"(limit: [{self._joint_pos_min[i]:.3f}, {self._joint_pos_max[i]:.3f}])")
                            # 不直接判 invalid，只警告并裁剪
                            q_des = np.clip(q_des, self._joint_pos_min[i], self._joint_pos_max[i])

                        if invalid:
                            print(f"[SAFETY] Motor {i} command invalid, setting torque to 0")
                            self.mj_data.ctrl[i] = 0.0
                            continue

                    # 从 MuJoCo 传感器读取当前状态
                    q_meas = self.mj_data.sensordata[i]
                    dq_meas = self.mj_data.sensordata[i + self.num_motor]

                    # PD 控制器计算扭矩
                    tau = (
                        cmd_tau
                        + cmd_kp * (q_des - q_meas)
                        + cmd_kd * (dq_des - dq_meas)
                    )

                    # ======================================
                    # 安全检查 4: 扭矩变化率限制（仅实机模式生效）
                    # 仿真模式下跳过：MuJoCo 电机无需保护，且该限制会导致
                    # PD 控制器对外力突变（如弹力绳释放）响应不足，机器人摔倒。
                    # ======================================
                    if config.ENABLE_TORQUE_RATE_LIMIT and self.mj_data is None:
                        tau_delta = tau - self._safety_last_ctrl[i]
                        if abs(tau_delta) > config.TORQUE_RATE_LIMIT:
                            tau = self._safety_last_ctrl[i] + np.sign(tau_delta) * config.TORQUE_RATE_LIMIT
                            self._safety_torque_rate_log_counter += 1
                            if self._safety_torque_rate_log_counter % 100 == 0:
                                print(f"[SAFETY] Torque rate limited for motor {i} "
                                      f"(rate: {self._safety_torque_rate_log_counter})")

                    # ======================================
                    # 安全检查 5: 扭矩安全裕度裁剪
                    # ======================================
                    if self.mj_model.actuator_forcelimited[i]:
                        fmin, fmax = self.mj_model.actuator_forcerange[i]
                        margin = config.TORQUE_SAFETY_MARGIN
                        # 如果该电机已降额，进一步减小限制
                        if self._safety_derate_active[i]:
                            margin *= config.SATURATION_DERATE_FACTOR
                        tau = np.clip(tau, fmin * margin, fmax * margin)

                        # ======================================
                        # 安全检查 6: 扭矩饱和累积检测
                        # ======================================
                        if config.ENABLE_SATURATION_PROTECTION:
                            if tau <= fmin * margin + 1e-6 or tau >= fmax * margin - 1e-6:
                                self._safety_saturation_counter[i] += 1
                                if self._safety_saturation_counter[i] >= config.SATURATION_DERATE_THRESHOLD:
                                    if not self._safety_derate_active[i]:
                                        print(f"[SAFETY] Motor {i} saturated for "
                                              f"{config.SATURATION_DERATE_THRESHOLD} frames, "
                                              f"derating torque limit!")
                                        self._safety_derate_active[i] = True
                            else:
                                self._safety_saturation_counter[i] = max(0, self._safety_saturation_counter[i] - 1)

                    self.mj_data.ctrl[i] = tau
                    self._safety_last_ctrl[i] = tau

                # H1 特殊处理：确保 not_use_joint 的扭矩保持为 0
                if config.ROBOT == "h1" and self.num_motor >= 10:
                    self.mj_data.ctrl[9] = 0.0
            finally:
                if self._locker is not None:
                    self._locker.release()

    def _safety_quat_to_rpy(self, w, x, y, z):
        """四元数转欧拉角（RPY），用于摔倒检测。"""
        # 俯仰角 pitch (y-axis rotation): asin(-2.0 * (x*z - w*y))
        pitch = np.arcsin(-2.0 * (x * z - w * y))
        # 横滚角 roll (x-axis rotation): atan2(2.0 * (w*x + y*z), 1.0 - 2.0 * (x*x + y*y))
        roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        return roll, pitch

    def PublishLowState(self):
        """发布 low_state 消息：电机状态 + IMU + 无线遥控器。
        按仿真步长 dt 频率发布，与真实机器人一致。

        【安全检查流程】
        1. 看门狗超时检查 → 超时触发 E-Stop
        2. 传感器数据 NaN/Inf 检测 → 用上一帧数据替代
        3. IMU 姿态异常检测 → 俯仰/滚转角超限触发 E-Stop
        4. 基座高度检测 → 高度过低（摔倒）触发 E-Stop
        """
        import time

        if self.mj_data is not None:
            # 获取共享锁，防止与仿真线程并发访问 mj_data
            if self._locker is not None:
                self._locker.acquire()
            # ======================================
            # 安全检查 1: 看门狗超时检测
            # 注意：收到第一条指令后才开始计时，避免启动时误触发
            # ======================================
            if config.ENABLE_SAFETY_WATCHDOG and not self._safety_estop_triggered:
                if self._safety_last_lowcmd_time is not None:
                    time_since_last_cmd = time.time() - self._safety_last_lowcmd_time
                    if time_since_last_cmd > self._safety_watchdog_timeout:
                        # 软恢复：控制器断开时不触发永久 E-Stop，而是退回 standby 策略
                        # 控制器重新连接后自动切换回外部控制
                        if self._safety_first_lowcmd_received:
                            print(f"[SAFETY] Watchdog timeout ({time_since_last_cmd*1000:.0f}ms)! "
                                  f"Switching to standby policy...")
                            self._safety_first_lowcmd_received = False
                            self._safety_last_lowcmd_time = None  # 重置，等新控制器
                else:
                    # 还没收到第一条指令，打印提示（限流 1 秒）
                    if not hasattr(self, '_safety_no_cmd_warn_last'):
                        self._safety_no_cmd_warn_last = 0
                    if time.time() - self._safety_no_cmd_warn_last > 1.0:
                        print(f"[SAFETY] Waiting for first lowcmd... (standby policy active)")
                        self._safety_no_cmd_warn_last = time.time()

            # ─────────────────────────────────────────────
            # 1. 电机状态：位置、速度、估计扭矩 + NaN 过滤
            # ─────────────────────────────────────────────
            for i in range(self.num_motor):
                pos = self.mj_data.sensordata[i]
                vel = self.mj_data.sensordata[i + self.num_motor]
                tau = self.mj_data.sensordata[i + 2 * self.num_motor]

                # NaN/Inf 检测：用上一帧有效值替代
                if np.isnan(pos) or np.isinf(pos):
                    print(f"[SAFETY] Sensor pos NaN for motor {i}, using last valid value")
                    pos = self._safety_last_motor_pos[i]
                if np.isnan(vel) or np.isinf(vel):
                    print(f"[SAFETY] Sensor vel NaN for motor {i}, using last valid value")
                    vel = self._safety_last_motor_vel[i]
                if np.isnan(tau) or np.isinf(tau):
                    print(f"[SAFETY] Sensor tau NaN for motor {i}, using last valid value")
                    tau = self._safety_last_motor_tau[i]

                self._safety_last_motor_pos[i] = pos
                self._safety_last_motor_vel[i] = vel
                self._safety_last_motor_tau[i] = tau

                self.low_state.motor_state[i].q = pos
                self.low_state.motor_state[i].dq = vel
                self.low_state.motor_state[i].tau_est = tau

            # ─────────────────────────────────────────────
            # 2. IMU 状态：四元数、陀螺仪、加速度计 + NaN 过滤 + 摔倒检测
            # ─────────────────────────────────────────────
            if self.have_frame_sensor_:
                base = self.dim_motor_sensor
                imu_quat = self.mj_data.sensordata[base:base + 4].copy()
                imu_gyro = self.mj_data.sensordata[base + 4:base + 7].copy()
                imu_acc = self.mj_data.sensordata[base + 7:base + 10].copy()

                # IMU NaN/Inf 检测
                for j in range(4):
                    if np.isnan(imu_quat[j]) or np.isinf(imu_quat[j]):
                        print(f"[SAFETY] IMU quat NaN at index {j}, using last valid value")
                        imu_quat = self._safety_last_imu_quat.copy()
                        break
                for j in range(3):
                    if np.isnan(imu_gyro[j]) or np.isinf(imu_gyro[j]):
                        print(f"[SAFETY] IMU gyro NaN at index {j}, using last valid value")
                        imu_gyro = self._safety_last_imu_gyro.copy()
                        break
                for j in range(3):
                    if np.isnan(imu_acc[j]) or np.isinf(imu_acc[j]):
                        print(f"[SAFETY] IMU acc NaN at index {j}, using last valid value")
                        imu_acc = self._safety_last_imu_acc.copy()
                        break

                self._safety_last_imu_quat = imu_quat.copy()
                self._safety_last_imu_gyro = imu_gyro.copy()
                self._safety_last_imu_acc = imu_acc.copy()

                self.low_state.imu_state.quaternion[0] = imu_quat[0]
                self.low_state.imu_state.quaternion[1] = imu_quat[1]
                self.low_state.imu_state.quaternion[2] = imu_quat[2]
                self.low_state.imu_state.quaternion[3] = imu_quat[3]
                self.low_state.imu_state.gyroscope[0] = imu_gyro[0]
                self.low_state.imu_state.gyroscope[1] = imu_gyro[1]
                self.low_state.imu_state.gyroscope[2] = imu_gyro[2]
                self.low_state.imu_state.accelerometer[0] = imu_acc[0]
                self.low_state.imu_state.accelerometer[1] = imu_acc[1]
                self.low_state.imu_state.accelerometer[2] = imu_acc[2]

                # ======================================
                # 安全检查 2: 姿态异常/摔倒检测
                # 注意：收到第一条指令后才开始检测，避免启动时初始姿态误触发
                # ======================================
                if config.ENABLE_FALL_DETECTION and not self._safety_estop_triggered:
                    if self._safety_first_lowcmd_received:  # 只有收到指令后才检测
                        # 从四元数计算俯仰角和横滚角
                        roll, pitch = self._safety_quat_to_rpy(
                            imu_quat[0], imu_quat[1], imu_quat[2], imu_quat[3]
                        )

                        # 首次激活时打印当前姿态角（调试用）
                        if not hasattr(self, '_safety_fall_debug_count'):
                            self._safety_fall_debug_count = 0
                        if self._safety_fall_debug_count < 10:
                            self._safety_fall_debug_count += 1
                            print(f"[SAFETY] Fall check #{self._safety_fall_debug_count}: "
                                  f"IMU quat=[{imu_quat[0]:.4f},{imu_quat[1]:.4f},"
                                  f"{imu_quat[2]:.4f},{imu_quat[3]:.4f}] "
                                  f"roll={roll:.3f}rad, pitch={pitch:.3f}rad "
                                  f"(threshold={config.FALL_DETECTION_PITCH_THRESHOLD:.2f}rad)")

                        # 检查俯仰角和横滚角是否超限
                        if abs(pitch) > config.FALL_DETECTION_PITCH_THRESHOLD:
                            self._safety_trigger_estop(
                                f"Pitch angle exceeded threshold: {pitch:.2f} rad > {config.FALL_DETECTION_PITCH_THRESHOLD:.2f} rad"
                            )
                        if abs(roll) > config.FALL_DETECTION_ROLL_THRESHOLD:
                            self._safety_trigger_estop(
                                f"Roll angle exceeded threshold: {roll:.2f} rad > {config.FALL_DETECTION_ROLL_THRESHOLD:.2f} rad"
                            )

                        # 检查基座高度（frame_pos = base + 10,11,12）
                        base_height = self.mj_data.sensordata[base + 12]  # z-axis
                        if base_height < config.FALL_DETECTION_HEIGHT_THRESHOLD:
                            self._safety_trigger_estop(
                                f"Base height too low: {base_height:.3f} m < {config.FALL_DETECTION_HEIGHT_THRESHOLD:.3f} m"
                            )

            # ─────────────────────────────────────────────
            # 3. 无线遥控器（如果连接了游戏手柄）
            # ─────────────────────────────────────────────
            if self.joystick is not None:
                pygame.event.get()

                # ======================================
                # 安全检查 3: 手柄 E-Stop (Start + Select 同时按下)
                # ======================================
                if config.ENABLE_ESTOP:
                    start_pressed = self.joystick.get_button(self.button_id["START"])
                    select_pressed = self.joystick.get_button(self.button_id["SELECT"])
                    if start_pressed and select_pressed:
                        self._safety_trigger_estop("Joystick E-STOP: Start + Select pressed")

                # 按键状态：打包为二进制（与真实机器人一致）
                self.low_state.wireless_remote[2] = int(
                    "".join([
                        f"{key}" for key in [
                            0, 0,
                            int(self.joystick.get_axis(self.axis_id["LT"]) > 0),
                            int(self.joystick.get_axis(self.axis_id["RT"]) > 0),
                            int(self.joystick.get_button(self.button_id["SELECT"])),
                            int(self.joystick.get_button(self.button_id["START"])),
                            int(self.joystick.get_button(self.button_id["LB"])),
                            int(self.joystick.get_button(self.button_id["RB"])),
                        ]
                    ]), 2,
                )
                self.low_state.wireless_remote[3] = int(
                    "".join([
                        f"{key}" for key in [
                            int(self.joystick.get_hat(0)[0] < 0),
                            int(self.joystick.get_hat(0)[1] < 0),
                            int(self.joystick.get_hat(0)[0] > 0),
                            int(self.joystick.get_hat(0)[1] > 0),
                            int(self.joystick.get_button(self.button_id["Y"])),
                            int(self.joystick.get_button(self.button_id["X"])),
                            int(self.joystick.get_button(self.button_id["B"])),
                            int(self.joystick.get_button(self.button_id["A"])),
                        ]
                    ]), 2,
                )
                # 摇杆：四个浮点值打包为字节
                sticks = [
                    self.joystick.get_axis(self.axis_id["LX"]),
                    self.joystick.get_axis(self.axis_id["RX"]),
                    -self.joystick.get_axis(self.axis_id["RY"]),
                    -self.joystick.get_axis(self.axis_id["LY"]),
                ]
                packs = list(map(lambda x: struct.pack("f", x), sticks))
                self.low_state.wireless_remote[4:8] = packs[0]
                self.low_state.wireless_remote[8:12] = packs[1]
                self.low_state.wireless_remote[12:16] = packs[2]
                self.low_state.wireless_remote[20:24] = packs[3]

            if self._locker is not None:
                self._locker.release()
            self.low_state_puber.Write(self.low_state)

    def PublishHighState(self):
        """发布 high_state 消息：基座位置和速度。"""
        if self.mj_data is not None:
            if self._locker is not None:
                self._locker.acquire()
            base = self.dim_motor_sensor
            self.high_state.position[0] = self.mj_data.sensordata[base + 10]
            self.high_state.position[1] = self.mj_data.sensordata[base + 11]
            self.high_state.position[2] = self.mj_data.sensordata[base + 12]
            self.high_state.velocity[0] = self.mj_data.sensordata[base + 13]
            self.high_state.velocity[1] = self.mj_data.sensordata[base + 14]
            self.high_state.velocity[2] = self.mj_data.sensordata[base + 15]
            if self._locker is not None:
                self._locker.release()
        self.high_state_puber.Write(self.high_state)

    def PublishWirelessController(self):
        """发布无线游戏手柄状态（独立主题）。"""
        if self.joystick is not None:
            pygame.event.get()
            key_state = [0] * 16
            # 按键状态
            key_state[self.key_map["R1"]] = self.joystick.get_button(self.button_id["RB"])
            key_state[self.key_map["L1"]] = self.joystick.get_button(self.button_id["LB"])
            key_state[self.key_map["start"]] = self.joystick.get_button(self.button_id["START"])
            key_state[self.key_map["select"]] = self.joystick.get_button(self.button_id["SELECT"])
            key_state[self.key_map["R2"]] = (self.joystick.get_axis(self.axis_id["RT"]) > 0)
            key_state[self.key_map["L2"]] = (self.joystick.get_axis(self.axis_id["LT"]) > 0)
            key_state[self.key_map["F1"]] = 0
            key_state[self.key_map["F2"]] = 0
            key_state[self.key_map["A"]] = self.joystick.get_button(self.button_id["A"])
            key_state[self.key_map["B"]] = self.joystick.get_button(self.button_id["B"])
            key_state[self.key_map["X"]] = self.joystick.get_button(self.button_id["X"])
            key_state[self.key_map["Y"]] = self.joystick.get_button(self.button_id["Y"])
            key_state[self.key_map["up"]] = self.joystick.get_hat(0)[1] > 0
            key_state[self.key_map["right"]] = self.joystick.get_hat(0)[0] > 0
            key_state[self.key_map["down"]] = self.joystick.get_hat(0)[1] < 0
            key_state[self.key_map["left"]] = self.joystick.get_hat(0)[0] < 0

            # 打包为 16 位整数
            key_value = 0
            for i in range(16):
                key_value += key_state[i] << i

            self.wireless_controller.keys = key_value
            self.wireless_controller.lx = self.joystick.get_axis(self.axis_id["LX"])
            self.wireless_controller.ly = -self.joystick.get_axis(self.axis_id["LY"])
            self.wireless_controller.rx = self.joystick.get_axis(self.axis_id["RX"])
            self.wireless_controller.ry = -self.joystick.get_axis(self.axis_id["RY"])

            self.wireless_controller_puber.Write(self.wireless_controller)

    def SetupJoystick(self, device_id=0, js_type="xbox"):
        """初始化游戏手柄（Xbox 或 Switch Pro）。"""
        pygame.init()
        pygame.joystick.init()
        joystick_count = pygame.joystick.get_count()
        if joystick_count > 0:
            self.joystick = pygame.joystick.Joystick(device_id)
            self.joystick.init()
        else:
            print("No gamepad detected.")
            sys.exit()

        # 根据手柄类型设置轴和按键映射
        if js_type == "xbox":
            self.axis_id = {
                "LX": 0, "LY": 1, "RX": 3, "RY": 4,
                "LT": 2, "RT": 5, "DX": 6, "DY": 7,
            }
            self.button_id = {
                "X": 2, "Y": 3, "B": 1, "A": 0,
                "LB": 4, "RB": 5, "SELECT": 6, "START": 7,
            }
        elif js_type == "switch":
            self.axis_id = {
                "LX": 0, "LY": 1, "RX": 2, "RY": 3,
                "LT": 5, "RT": 4, "DX": 6, "DY": 7,
            }
            self.button_id = {
                "X": 3, "Y": 4, "B": 1, "A": 0,
                "LB": 6, "RB": 7, "SELECT": 10, "START": 11,
            }
        else:
            print("Unsupported gamepad. ")

    def PrintSceneInformation(self):
        """打印场景信息：连杆、关节、执行器、传感器列表（调试用）。"""
        print(" ")
        print("<<------------- Link ------------->> ")
        for i in range(self.mj_model.nbody):
            name = mujoco.mj_id2name(self.mj_model, mujoco._enums.mjtObj.mjOBJ_BODY, i)
            if name:
                print("link_index:", i, ", name:", name)
        print(" ")

        print("<<------------- Joint ------------->> ")
        for i in range(self.mj_model.njnt):
            name = mujoco.mj_id2name(self.mj_model, mujoco._enums.mjtObj.mjOBJ_JOINT, i)
            if name:
                print("joint_index:", i, ", name:", name)
        print(" ")

        print("<<------------- Actuator ------------->>")
        for i in range(self.mj_model.nu):
            name = mujoco.mj_id2name(
                self.mj_model, mujoco._enums.mjtObj.mjOBJ_ACTUATOR, i
            )
            if name:
                print("actuator_index:", i, ", name:", name)
        print(" ")

        print("<<------------- Sensor ------------->>")
        index = 0
        for i in range(self.mj_model.nsensor):
            name = mujoco.mj_id2name(
                self.mj_model, mujoco._enums.mjtObj.mjOBJ_SENSOR, i
            )
            if name:
                print(
                    "sensor_index:", index, ", name:", name,
                    ", dim:", self.mj_model.sensor_dim[i],
                )
            index = index + self.mj_model.sensor_dim[i]
        print(" ")


class ElasticBand:
    """
    虚拟弹性拉力带：训练初期辅助机器人保持平衡。

    【物理模型】
    一端固定在空间点 point，另一端连接到机器人躯干。
    当距离超过松弛长度 length 时产生拉力，PD 控制形式：
        f = (Kp·(distance - length) - Kd·v) · 方向向量

    【使用场景】
    训练初期策略不稳定时，拉力带可以防止机器人摔倒。
    随着策略收敛，逐渐减小 stiffness 并最终移除。
    """

    def __init__(self):
        self.stiffness = 200    # 刚度 Kp（N/m）
        self.damping = 100      # 阻尼 Kd（N·s/m）
        self.point = np.array([0, 0, 3])  # 固定点（头顶上方 2m）
        self.length = 0         # 松弛长度（m）
        self.enable = True      # 是否启用

    def Advance(self, x, dx):
        """计算当前时刻的拉力。
        x: 机器人躯干位置（3D）
        dx: 机器人躯干速度（3D）"""
        delta = self.point - x
        distance = np.linalg.norm(delta)
        if distance == 0:
            return np.zeros_like(x)
        direction = delta / distance  # 从机器人指向固定点
        v = np.dot(dx, direction)     # 沿拉力方向的速度分量
        f = (self.stiffness * (distance - self.length) - self.damping * v) * direction
        return f

    def MujuocoKeyCallback(self, key):
        """MuJoCo 键盘回调：调整拉力带参数。
        键 7: 减小松弛长度（更紧）
        键 8: 增大松弛长度（更松）
        键 9: 启用/禁用拉力带"""
        glfw = mujoco.glfw.glfw
        if key == glfw.KEY_7:
            self.length -= 0.1
        if key == glfw.KEY_8:
            self.length += 0.1
        if key == glfw.KEY_9:
            self.enable = not self.enable
