from dataclasses import dataclass

# =====================================================================
# ★ 部署切换 —— 仿真 ⟷ 实机 必须修改以下 5 项 ！！！(前两项可由命令行覆盖，无需修改 config.py)
# =====================================================================
# ┌───────────────────┬─────────────┬────────────────┐
# │ 参数              │ 仿真值      │ 实机值         │
# ├───────────────────┼─────────────┼────────────────┤
# │ DOMAIN_ID         │ 1           │ 0              │
# │ INTERFACE         │ "lo"        │ "enp6s0"       │
# │ BRIDGE_MODE       │ "sim2sim"   │ "sim2real"     │
# │ ENABLE_ELASTIC_BAND│ True       │ False          │
# │ IMU_ON_PELVIS     │ True        │ False          │
# └───────────────────┴─────────────┴────────────────┘
# =====================================================================
# ---- 坐标系补偿 ----
# IMU 传感器位置：
#   仿真: IMU site 是 pelvis body 的子节点（在 torso_joint 上游），
#         framequat 读到的是 pelvis 姿态，无需补偿
#   实机: IMU 物理安装在 Torso（腰部），在偏航关节下游，
#         需要 _compensate_imu_with_waist() 用 waist_yaw 反转变换

# =====================================================================
# Bridge 模式
# =====================================================================
#   sim2sim: 直接在 MuJoCo 中加载策略推理（纯仿真验证）
#   sim2real: DDS bridge 模式，对接外部控制器或 policy_controller.py
#
# 【部署工作流】
#   1. 仿真验证: BRIDGE_MODE="sim2sim", python unitree_mujoco.py --task=walk
#   2. DDS 联调: BRIDGE_MODE="sim2real", python unitree_mujoco.py
#                然后 python policy_controller.py --task=walk
#   3. 实机部署: 同样的 policy_controller.py, 修改 DOMAIN_ID/INTERFACE 连真机
# =====================================================================

# BRIDGE_MODE = "sim2real"     # sim2sim(纯仿真) / sim2real(DDS联调+实机)
BRIDGE_MODE = "sim2sim"     # sim2sim(纯仿真) / sim2real(DDS联调+实机)
ENABLE_ELASTIC_BAND = True  # 虚拟弹簧绳辅助站立（仿真True，实机必须 False）
IMU_ON_PELVIS = True        # IMU 在 pelvis (True=仿真 / Torso (False=实机)


# =====================================================================
# 1. 机器人型号与场景
# =====================================================================
ROBOT = "h1"                                         # h1 / go2 / b2 / b2w / go2w / g1
# ROBOT_SCENE = "../resources/robots/" + ROBOT + "/scene.xml"
ROBOT_SCENE = "../unitree_robots/" + ROBOT + "/scene.xml"

# =====================================================================
# 2. 通信配置（仿真 / 实机切换时需要修改 / 无需修改，在命令行指定参数即可）
# =====================================================================
#  仿真: DOMAIN_ID=1,  INTERFACE="lo"
#  实机: DOMAIN_ID=0,  INTERFACE="enp2s0"（或其他网卡名）
# =====================================================================
DOMAIN_ID = 1       # DDS 域 ID，仿真用 1，实机用 0
INTERFACE = "lo"  

# =====================================================================
# 3. 仿真控制参数（不需要改）
# =====================================================================
SIMULATE_DT = 0.005      # 物理仿真步长，需要大于 viewer.sync() 耗时
VIEWER_DT = 0.02         # 渲染帧率周期 (50 fps)
DECIMATION = 4           # 物理子步数 / 策略步数（0.005×4=0.02s 策略周期）

PRINT_SCENE_INFORMATION = True  # 启动时打印连杆/关节/传感器信息

# =====================================================================
# 4. 游戏手柄（不需要改）
# =====================================================================
USE_JOYSTICK = 0             # 启用游戏手柄（0=禁用, 1=启用）
JOYSTICK_TYPE = "xbox"       # xbox / switch
JOYSTICK_DEVICE = 0          # 手柄编号

# =====================================================================
# 5. 任务配置（walk / run）
#    通过 --task CLI 参数选择
# =====================================================================
@dataclass
class TaskConfig:
    policy_path: str
    action_delay_enable: bool = False
    action_delay_min: int = 0
    action_delay_max: int = 0
    gait_air_ratio_l: float = 0.38
    gait_air_ratio_r: float = 0.38
    gait_phase_offset_l: float = 0.38
    gait_phase_offset_r: float = 0.88
    gait_cycle: float = 0.85

WALK_CFG = TaskConfig(
    # policy_path="../Exported_policy/walk-action-delay-62k.pt",
    # policy_path="../Exported_policy/h1-walk-427.pt",
    policy_path="../logs/H1_ppo/exported/policies/h1_policy_jit.pt",
    action_delay_enable=True,
    action_delay_min=1,
    action_delay_max=2,
)
RUN_CFG = TaskConfig(
    # policy_path="../Exported_policy/run-action-delay3.pt",
    # policy_path="../Exported_policy/run-delay-31-54k-adj.pt", # 零速度下姿态更差！
    # policy_path="../Exported_policy/run-delay-31-71k.pt",
    # policy_path="../Exported_policy/run-delay-auto-4060-50k.pt",  # 这个版本看起来像是快走
    policy_path="../Exported_policy/run-delay-auto-4090-50k.pt",  # 视觉效果跟 4060 训出来差不多
    action_delay_enable=True,
    action_delay_min=1,
    action_delay_max=3,
    gait_air_ratio_l=0.6,
    gait_air_ratio_r=0.6,
    gait_phase_offset_l=0.6,
    gait_phase_offset_r=0.1,
    gait_cycle=0.5,
)
TASK_CONFIGS = {"walk": WALK_CFG, "run": RUN_CFG}

# =====================================================================
# 6. Sim2Sim 控制参数（仅 sim2sim 模式使用）
# =====================================================================
ACTION_SCALE = 0.25
CLIP_ACTIONS = 100.0
CLIP_OBSERVATIONS = 100.0
USE_PD_TORQUE = True        # True=PD 扭矩外环, False=位置控制

# =====================================================================
# 9. PD 增益 —— 训练侧 ISAAC 关节顺序（19 维）
#
#   IsaacLab 关节顺序（左右配对）:
#     0:L_hip_yaw      1:R_hip_yaw      2:torso
#     3:L_hip_roll     4:R_hip_roll     5:L_shoulder_pitch
#     6:R_shoulder_pitch  7:L_hip_pitch   8:R_hip_pitch
#     9:L_shoulder_roll  10:R_shoulder_roll  11:L_knee
#    12:R_knee         13:L_shoulder_yaw  14:R_shoulder_yaw
#    15:L_ankle        16:R_ankle        17:L_elbow
#    18:R_elbow
#
#   group 参考 (tienkung.py ImplicitActuatorCfg):
#     腿: kp=300 kd=5.0 (knee kd=6.0)
#     躯干: kp=300 kd=6.0
#     踝/臂: kp=60 kd=1.5
# =====================================================================
KP = [
    300.0,  # 00 L_hip_yaw
    300.0,  # 01 R_hip_yaw
    300.0,  # 02 torso
    300.0,  # 03 L_hip_roll
    300.0,  # 04 R_hip_roll
    60.0,   # 05 L_shoulder_pitch
    60.0,   # 06 R_shoulder_pitch
    300.0,  # 07 L_hip_pitch
    300.0,  # 08 R_hip_pitch
    60.0,   # 09 L_shoulder_roll
    60.0,   # 10 R_shoulder_roll
    300.0,  # 11 L_knee
    300.0,  # 12 R_knee
    60.0,   # 13 L_shoulder_yaw
    60.0,   # 14 R_shoulder_yaw
    60.0,   # 15 L_ankle
    60.0,   # 16 R_ankle
    60.0,   # 17 L_elbow
    60.0,   # 18 R_elbow
]
KD = [
    5.0,    # 00 L_hip_yaw
    5.0,    # 01 R_hip_yaw
    6.0,    # 02 torso
    5.0,    # 03 L_hip_roll
    5.0,    # 04 R_hip_roll
    1.5,    # 05 L_shoulder_pitch
    1.5,    # 06 R_shoulder_pitch
    5.0,    # 07 L_hip_pitch
    5.0,    # 08 R_hip_pitch
    1.5,    # 09 L_shoulder_roll
    1.5,    # 10 R_shoulder_roll
    6.0,    # 11 L_knee
    6.0,    # 12 R_knee
    1.5,    # 13 L_shoulder_yaw
    1.5,    # 14 R_shoulder_yaw
    1.5,    # 15 L_ankle
    1.5,    # 16 R_ankle
    1.5,    # 17 L_elbow
    1.5,    # 18 R_elbow
]
KP_SCALE = 1.0    # 全局 Kp 倍率（微调整体刚度）
KD_SCALE = 1.0    # 全局 Kd 倍率（微调整体阻尼）

# ----------------------------------------------------------------
# PD Hold 增益（回默认姿态时使用，ISAAC 顺序，19 维）
# 腿/躯干惯量大 → Kp scale 0.5, Kd scale 0.4
# 臂/踝惯量小   → Kp scale 0.25, Kd scale 0.8（防欠阻尼振荡）
# ----------------------------------------------------------------
HOLD_KP_SCALE = [
    0.5,   # 00 L_hip_yaw        (leg)
    0.5,   # 01 R_hip_yaw        (leg)
    0.5,   # 02 torso            (core)
    0.5,   # 03 L_hip_roll       (leg)
    0.5,   # 04 R_hip_roll       (leg)
    0.25,  # 05 L_shoulder_pitch (arm)
    0.25,  # 06 R_shoulder_pitch (arm)
    0.5,   # 07 L_hip_pitch      (leg)
    0.5,   # 08 R_hip_pitch      (leg)
    0.25,  # 09 L_shoulder_roll  (arm)
    0.25,  # 10 R_shoulder_roll  (arm)
    0.5,   # 11 L_knee           (leg)
    0.5,   # 12 R_knee           (leg)
    0.25,  # 13 L_shoulder_yaw   (arm)
    0.25,  # 14 R_shoulder_yaw   (arm)
    0.25,  # 15 L_ankle          (ankle)
    0.25,  # 16 R_ankle          (ankle)
    0.25,  # 17 L_elbow          (arm)
    0.25,  # 18 R_elbow          (arm)
]
HOLD_KD_SCALE = [
    0.4,   # 00 L_hip_yaw        (leg)
    0.4,   # 01 R_hip_yaw        (leg)
    0.4,   # 02 torso            (core)
    0.4,   # 03 L_hip_roll       (leg)
    0.4,   # 04 R_hip_roll       (leg)
    0.8,   # 05 L_shoulder_pitch (arm) — 惯量小需更多阻尼
    0.8,   # 06 R_shoulder_pitch (arm)
    0.4,   # 07 L_hip_pitch      (leg)
    0.4,   # 08 R_hip_pitch      (leg)
    0.8,   # 09 L_shoulder_roll  (arm)
    0.8,   # 10 R_shoulder_roll  (arm)
    0.4,   # 11 L_knee           (leg)
    0.4,   # 12 R_knee           (leg)
    0.8,   # 13 L_shoulder_yaw   (arm)
    0.8,   # 14 R_shoulder_yaw   (arm)
    0.8,   # 15 L_ankle          (ankle)
    0.8,   # 16 R_ankle          (ankle)
    0.8,   # 17 L_elbow          (arm)
    0.8,   # 18 R_elbow          (arm)
]

# 预热步数（策略推理前 50 步逐渐释放控制权，约 1s @ 50Hz）
WARMUP_STEPS = 50

# =====================================================================
# 7a. Sim2Real 通用参数 —— policy_controller.py 使用，联调和实机都生效
# =====================================================================

# ---- 策略动作平滑（一阶低通滤波） ----
# 策略输出高频微动会导致实机电机抖动/发热
# 0 = 不过滤（sim2sim 用 0），0.15 = 推荐实机值
RL_ACTION_SMOOTHING = 0.0    # 缓解 AMP 高频微动/目标跳跃（0=关闭，真 EMA 需 alpha>0.5 才明显）

# =====================================================================
# 7b. Bridge DDS 安全保护 —— 仅 unitree_sdk2py_bridge.py 使用
#
# 【重要】这些参数只在 DDS bridge（sim2real 联调）中生效，用于模拟
#        实机固件自带的安全功能。真正部署到实机时，安全保护由固件负责，
#        无需在这里配置。
# =====================================================================

# ---- 动作平滑（bridge 端 PD 外环） ----
# bridge 端 PD 目标位置平滑（policy_controller 侧有 RL_ACTION_SMOOTHING）
ACTION_SMOOTHING = 0.0                  # 0=不过滤，bridge sim2real 推荐 0.1~0.2

# ---- 扭矩安全裕度 ----
TORQUE_SAFETY_MARGIN = 0.9              # 扭矩限制缩放（<1.0 留裕度，实机固件自己有限制）
ENABLE_TORQUE_SATURATION_LOG = True     # 打印扭矩饱和的关节（调试用）

# ---- 通信看门狗（bridge 端检测外部控制器断连） ----
ENABLE_SAFETY_WATCHDOG = True           # 超时未收到 lowcmd → 切回 standby 策略
SAFETY_WATCHDOG_TIMEOUT_MS = 500        # 超时阈值（毫秒）

# ---- 紧急停止（bridge 端手柄 Start+Select） ----
ENABLE_ESTOP = True

# ---- 摔倒检测（bridge 端 IMU 姿态/高度检测） ----
ENABLE_FALL_DETECTION = True
FALL_DETECTION_PITCH_THRESHOLD = 0.7    # 俯仰阈值 (rad)，约 40°
FALL_DETECTION_ROLL_THRESHOLD = 0.7     # 滚转阈值 (rad)，约 40°
FALL_DETECTION_HEIGHT_THRESHOLD = 0.5   # 基座高度阈值 (m)

# ---- 扭矩变化率限制（bridge 端，实机固件自己有限制） ----
ENABLE_TORQUE_RATE_LIMIT = True
TORQUE_RATE_LIMIT = 30.0                # 每帧最大扭矩增量 (N·m)，起步咔哒响可降到 30

# ---- 扭矩饱和保护（bridge 端，实机固件自己有限制） ----
ENABLE_SATURATION_PROTECTION = True
SATURATION_DERATE_THRESHOLD = 100       # 连续饱和帧数阈值
SATURATION_DERATE_FACTOR = 0.5          # 降额系数

# ---- 指令有效性检查（bridge 端校验接收到的 lowcmd） ----
ENABLE_CMD_VALIDATION = True
MAX_KP_GAIN = 400.0                     # 最大允许 KP（训练用 300，留余量）
MAX_KD_GAIN = 15.0                      # 最大允许 KD（训练用 6，留余量）
