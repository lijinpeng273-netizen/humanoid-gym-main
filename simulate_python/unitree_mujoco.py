import time
import struct
import mujoco
import mujoco.viewer
from threading import Thread
import threading
import torch  # force import in main thread (avoid atexit error in background thread)

import config


# =====================================================================
# 手柄读取器（零外部依赖，直接读 Linux joystick API）
# 用于 sim2sim / sim2real 模式中检测和读取游戏手柄
# =====================================================================
class GamepadReader:
    """Reads /dev/input/js0 via Linux joystick API. Zero external dependencies."""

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
        """Return axis value normalized to [-1, 1], with deadzone."""
        raw = self.get_axis(axis_id)
        val = raw / 32767.0
        if abs(val) < deadzone:
            return 0.0
        sign = 1.0 if val > 0 else -1.0
        return (abs(val) - deadzone) / (1.0 - deadzone) * sign

# 线程锁：用于同步物理仿真线程和可视化线程，避免数据竞争
locker = threading.Lock()

# 加载 MuJoCo 机器人模型和数据对象，设置仿真步长
mj_model = mujoco.MjModel.from_xml_path(config.ROBOT_SCENE)
mj_data = mujoco.MjData(mj_model)
mj_model.opt.timestep = config.SIMULATE_DT

# ===== 弹性拉力带（可选，用于训练初期辅助平衡） =====
elastic_band = None
band_attached_link = None
viewer = None

if config.ENABLE_ELASTIC_BAND:
    from unitree_sdk2py_bridge import ElasticBand
    elastic_band = ElasticBand()
    # 根据机器人类型选择拉力带连接的连杆
    if config.ROBOT == "h1" or config.ROBOT == "g1":
        band_attached_link = mj_model.body("pelvis").id
    else:
        band_attached_link = mj_model.body("base_link").id
    # 启动带键盘回调的可视化窗口（用于控制拉力带）
    viewer = mujoco.viewer.launch_passive(
        mj_model, mj_data, key_callback=elastic_band.MujuocoKeyCallback
    )
else:
    viewer = mujoco.viewer.launch_passive(mj_model, mj_data)


# =====================================================================
#  sim2sim 模式：H1PolicyBridge 直接在 MuJoCo 中运行策略推理
#
# 【工作原理】
# 1. 直接加载训练好的 TorchScript 策略模型（.pt 文件）
# 2. 从 MuJoCo 传感器读取关节位置、速度、IMU 数据构建观测
# 3. 策略模型输出动作 → PD 控制器计算扭矩 → 驱动 MuJoCo 仿真
# 4. 支持键盘控制指令速度、弹性拉力带辅助、动作延迟模拟
#
# 【适用场景】
# - 验证训练好的策略在物理仿真中的表现
# - 调试策略行为、观测空间、动作空间的正确性
# - 不需要真实机器人硬件，纯软件仿真
# =====================================================================
if config.BRIDGE_MODE == "sim2sim":
    import argparse
    import numpy as np
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="walk", choices=list(config.TASK_CONFIGS.keys()))
    args = parser.parse_args()
    task_cfg = config.TASK_CONFIGS[args.task]

    from unitree_sdk2py_bridge import (
        H1PolicyBridge,
        NUM_ACTION, NUM_MJC_ACTUATORS,
        ISAAC_TO_MJC_CTRL, DEFAULT_DOF_POS_ISAAC,
        KP_ISAAC, KD_ISAAC,
    )

    # ── 计算 MJC 执行器顺序的 PD hold 参数 ──
    _Q_HOLD_MJC = np.zeros(NUM_MJC_ACTUATORS, dtype=np.float64)
    _KP_HOLD_MJC = np.zeros(NUM_MJC_ACTUATORS, dtype=np.float64)
    _KD_HOLD_MJC = np.zeros(NUM_MJC_ACTUATORS, dtype=np.float64)
    for isaac_idx in range(NUM_ACTION):
        mjc_idx = ISAAC_TO_MJC_CTRL[isaac_idx]
        _Q_HOLD_MJC[mjc_idx] = DEFAULT_DOF_POS_ISAAC[isaac_idx]
        _KP_HOLD_MJC[mjc_idx] = KP_ISAAC[isaac_idx]
        _KD_HOLD_MJC[mjc_idx] = KD_ISAAC[isaac_idx]

    # 初始化策略桥：加载策略模型、设置关节映射、初始化观测历史
    policy_bridge = H1PolicyBridge(
        mj_model, mj_data,
        policy_path=task_cfg.policy_path,
        task_type=args.task,
    )

    # ── 控制模式状态机 ──
    rl_engaged = False
    band_release_time = float("inf")  # 到时间自动撤绳

    # ── 检测手柄接入 ──
    gamepad = GamepadReader()
    use_gamepad = gamepad.is_connected()
    if use_gamepad:
        gamepad.start()
        print("=" * 60)
        print("[sim2sim] 🎮 Gamepad detected! Using gamepad control (keyboard disabled).")
        print("[sim2sim] Gamepad: A=engage, B=disengage, "
              "LeftStick=vel_x/vel_y, RightStickX=vel_yaw")
        print("=" * 60)
    else:
        print("[sim2sim] No gamepad detected. Using keyboard control.")

    # 键盘指令控制（仅在手柄未接入时启用）
    if not use_gamepad:
        from pynput import keyboard

        def _on_press(key):
            global rl_engaged, band_release_time
            try:
                if key.char == "1" and not rl_engaged:
                    rl_engaged = True
                    band_release_time = time.perf_counter() + 1.0  # 延迟 1s 撤绳
                    print("\n" + "=" * 60)
                    print(f"[sim2sim] RL policy ENGAGED! (task={args.task})")
                    if elastic_band is not None:
                        print("[sim2sim] Elastic band will release after warmup (~1s)...")
                    print("=" * 60 + "\n")
                elif key.char == "0":
                    band_release_time = float("inf")
                    if rl_engaged:
                        rl_engaged = False
                        if elastic_band is not None:
                            elastic_band.enable = True
                        print("\n" + "=" * 60)
                        print("[sim2sim] RL policy DISENGAGED! Returning to PD hold.")
                        if elastic_band is not None:
                            print("[sim2sim] Elastic band ENABLED (safety hold)")
                        print("=" * 60 + "\n")
                    policy_bridge.command_vel[:] = 0.0
                    print("[CMD] Command velocity reset to [0, 0, 0]")
                elif rl_engaged:
                    if key.char == "4":
                        policy_bridge.adjust_command_vel(0, 0.2)
                    elif key.char == "5":
                        policy_bridge.adjust_command_vel(0, -0.2)
                    elif key.char == "6":
                        policy_bridge.adjust_command_vel(1, -0.2)
                    elif key.char == "7":
                        policy_bridge.adjust_command_vel(1, 0.2)
                    elif key.char == "8":
                        policy_bridge.adjust_command_vel(2, -0.2)
                    elif key.char == "9":
                        policy_bridge.adjust_command_vel(2, 0.2)
                    elif key.char == "r":
                        policy_bridge.reset()
            except AttributeError:
                pass

        kb_listener = keyboard.Listener(on_press=_on_press)

    MAX_GAMEPAD_VEL_X = 1.0
    MAX_GAMEPAD_VEL_Y = 0.5
    MAX_GAMEPAD_VEL_YAW = 1.0
    _gp_prev_a = False
    _gp_prev_b = False

    def SimulationThread():
        global rl_engaged, band_release_time, _gp_prev_a, _gp_prev_b

        if not use_gamepad:
            kb_listener.start()

        print("=" * 60)
        print(f"[sim2sim] PD HOLD mode active (task={args.task})")
        print("[sim2sim] Robot held at default standing pose (pure PD, no RL)")
        if use_gamepad:
            print("[sim2sim] Gamepad: A=engage RL, B=disengage RL, "
                  "LeftStick=vel_x/vel_y, RightStickX=vel_yaw")
        else:
            print("[sim2sim] Press '1' to engage RL   |   '0' to emergency stop RL")
            print("[sim2sim] RL controls: 4/5=vel_x, 6/7=vel_y, 8/9=yaw, r=reset")
        print("=" * 60)

        while viewer.is_running():
            step_start = time.perf_counter()

            # ── 手柄输入（仅在 RL 模式下响应摇杆速度控制） ──
            if use_gamepad:
                btn_a = gamepad.get_button(GamepadReader.BUTTON_A)
                btn_b = gamepad.get_button(GamepadReader.BUTTON_B)
                btn_start = gamepad.get_button(GamepadReader.BUTTON_START)
                btn_back = gamepad.get_button(GamepadReader.BUTTON_BACK)

                # Start + Select → 退出
                if btn_start and btn_back:
                    print("\n[sim2sim] Gamepad Start+Select → Quit.")
                    break

                # A 按下 → 切入 RL
                if btn_a and not _gp_prev_a:
                    if not rl_engaged:
                        rl_engaged = True
                        band_release_time = time.perf_counter() + 1.0
                        print("\n" + "=" * 60)
                        print(f"[sim2sim] RL policy ENGAGED! (task={args.task})")
                        if elastic_band is not None:
                            print("[sim2sim] Elastic band will release after warmup (~1s)...")
                        print("=" * 60 + "\n")

                # B 按下 → 退出 RL
                if btn_b and not _gp_prev_b:
                    if rl_engaged:
                        rl_engaged = False
                        band_release_time = float("inf")
                        if elastic_band is not None:
                            elastic_band.enable = True
                        print("\n" + "=" * 60)
                        print("[sim2sim] RL policy DISENGAGED! Returning to PD hold.")
                        if elastic_band is not None:
                            print("[sim2sim] Elastic band ENABLED (safety hold)")
                        print("=" * 60 + "\n")
                    policy_bridge.command_vel[:] = 0.0
                    print("[CMD] Command velocity reset to [0, 0, 0]")

                # 速度控制（仅 RL 模式下响应摇杆）
                if rl_engaged:
                    ly = gamepad.get_axis_normalized(GamepadReader.AXIS_LY)
                    lx = gamepad.get_axis_normalized(GamepadReader.AXIS_LX)
                    rx = gamepad.get_axis_normalized(GamepadReader.AXIS_RX)
                    policy_bridge.command_vel[0] = -ly * MAX_GAMEPAD_VEL_X
                    policy_bridge.command_vel[1] = lx * MAX_GAMEPAD_VEL_Y
                    policy_bridge.command_vel[2] = rx * MAX_GAMEPAD_VEL_YAW

                _gp_prev_a = btn_a
                _gp_prev_b = btn_b

            locker.acquire()

            # 应用弹性拉力带
            if config.ENABLE_ELASTIC_BAND and elastic_band is not None and elastic_band.enable:
                mj_data.xfrc_applied[band_attached_link, :3] = elastic_band.Advance(
                    mj_data.qpos[:3], mj_data.qvel[:3]
                )

            if not rl_engaged:
                # ── PD Hold：纯 PD 维持默认姿态 ──
                for _ in range(config.DECIMATION):
                    q_meas = mj_data.sensordata[:NUM_MJC_ACTUATORS]
                    dq_meas = mj_data.sensordata[NUM_MJC_ACTUATORS:2 * NUM_MJC_ACTUATORS]
                    mj_data.ctrl[:] = (
                        _KP_HOLD_MJC * (_Q_HOLD_MJC - q_meas)
                        - _KD_HOLD_MJC * dq_meas
                    )
                    mujoco.mj_step(mj_model, mj_data)
            else:
                # ── RL 模式：策略推理 + PD 控制 ──
                policy_bridge.step()

            locker.release()

            # ── 自动撤绳：warmup 完成后释放弹性拉力带 ──
            if (rl_engaged and elastic_band is not None
                    and elastic_band.enable
                    and time.perf_counter() >= band_release_time):
                elastic_band.enable = False
                mj_data.xfrc_applied[band_attached_link, :3] = 0.0
                print("[sim2sim] Elastic band released (warmup complete).")

            # 定期打印状态
            if rl_engaged and policy_bridge.episode_length_buf % 100 == 0:
                print(f"[t={mj_data.time:.2f}] cmd_vel={policy_bridge.command_vel}, "
                      f"sat={policy_bridge._sat_count}/{20 if config.ROBOT=='h1' else mj_model.nu}")

            # 控制仿真频率
            time_until_next_step = policy_bridge.policy_dt - (
                time.perf_counter() - step_start
            )
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

        if not use_gamepad:
            kb_listener.stop()
        if use_gamepad:
            gamepad.stop()

    def PhysicsViewerThread():
        """可视化线程：独立于仿真，按 viewer_dt 频率刷新渲染"""
        while viewer.is_running():
            locker.acquire()
            viewer.sync()
            locker.release()
            time.sleep(config.VIEWER_DT)


# =====================================================================
#  sim2real 模式：UnitreeSdk2Bridge 通过 DDS 协议与外部控制器通信
#
# 【工作原理】
# 1. 模拟真实机器人的 DDS 通信协议，发布低状态消息（lowstate）
# 2. 订阅外部控制器（如 Unitree Go2 SDK、自定义控制器）发送的低指令（lowcmd）
# 3. 外部控制器接收传感器数据 → 计算控制指令 → 发送回 MuJoCo 仿真
# 4. 仿真端根据接收到的 PD 指令计算扭矩并驱动物理引擎
#
# 【与真实机器人的对应关系】
# - MuJoCo 传感器数据 → 真实机器人电机编码器/IMU
# - lowstate 消息 → 机器人发布的反馈数据
# - lowcmd 消息 → 用户/控制器发送给机器人的控制指令
#
# 【适用场景】
# - 在部署到真实机器人之前，在仿真中验证外部控制器
# - 测试 Unitree SDK 的自定义控制逻辑
# - 调试 DDS 通信协议层的问题
# =====================================================================
elif config.BRIDGE_MODE == "sim2real":
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py_bridge import (
        UnitreeSdk2Bridge, H1PolicyBridge, _QPOS_TREE_DEFAULTS,
        NUM_ACTION, NUM_MJC_ACTUATORS,
        ISAAC_TO_MJC_CTRL, DEFAULT_DOF_POS_ISAAC,
        KP_ISAAC, KD_ISAAC,
    )

    def SimulationThread():
        """仿真主循环：初始化 DDS 通信 + 物理步进"""
        global mj_data, mj_model
        import numpy as np
        from pynput import keyboard as pynput_keyboard

        # 设置初始站立姿态（与 sim2sim 完全一致）
        mj_data.qpos[:7] = [0, 0, 0.98, 1, 0, 0, 0]
        mj_data.qpos[7:7 + 20] = _QPOS_TREE_DEFAULTS
        mj_data.qvel[:] = 0.0
        mujoco.mj_forward(mj_model, mj_data)
        print("[sim2real] Initial standing pose set.")

        # ── 计算 MJC 执行器顺序的 PD hold 参数 ──
        # 将 ISAAC 顺序的默认姿态、KP、KD 映射到 MuJoCo 执行器顺序
        _Q_HOLD_MJC = np.zeros(NUM_MJC_ACTUATORS, dtype=np.float64)
        _KP_HOLD_MJC = np.zeros(NUM_MJC_ACTUATORS, dtype=np.float64)
        _KD_HOLD_MJC = np.zeros(NUM_MJC_ACTUATORS, dtype=np.float64)
        for isaac_idx in range(NUM_ACTION):
            mjc_idx = ISAAC_TO_MJC_CTRL[isaac_idx]
            _Q_HOLD_MJC[mjc_idx] = DEFAULT_DOF_POS_ISAAC[isaac_idx]
            _KP_HOLD_MJC[mjc_idx] = KP_ISAAC[isaac_idx] * config.TORQUE_SAFETY_MARGIN
            _KD_HOLD_MJC[mjc_idx] = KD_ISAAC[isaac_idx] * config.TORQUE_SAFETY_MARGIN

        # 加载 walk 策略作为备用平衡控制器。
        # RL 接入后：外部控制器在线时用外部控制，断连时策略维持站立。
        task_cfg = config.TASK_CONFIGS["walk"]
        policy_bridge = H1PolicyBridge(
            mj_model, mj_data,
            policy_path=task_cfg.policy_path,
            task_type="walk",
        )
        print("[sim2real] Standby policy loaded (walk, command_vel=[0,0,0]).")

        # 初始化 DDS 通信
        ChannelFactoryInitialize(config.DOMAIN_ID, config.INTERFACE)
        unitree = UnitreeSdk2Bridge(mj_model, mj_data, locker)

        if config.USE_JOYSTICK:
            unitree.SetupJoystick(device_id=0, js_type=config.JOYSTICK_TYPE)
        if config.PRINT_SCENE_INFORMATION:
            unitree.PrintSceneInformation()

        # ── 控制模式状态机（与 sim2sim 完全一致） ──
        rl_engaged = False
        band_release_time = float("inf")
        force_local_pd = False

        # ── 游戏手柄检测 ──
        use_gamepad = unitree.joystick is not None
        _gp_prev_a = False
        _gp_prev_b = False

        MAX_GAMEPAD_VEL_X = 1.0
        MAX_GAMEPAD_VEL_Y = 0.5
        MAX_GAMEPAD_VEL_YAW = 1.0

        # ── 键盘控制（与 sim2sim 一致: 1=engage, 0=disengage） ──
        def _on_press(key):
            nonlocal rl_engaged, band_release_time, force_local_pd
            try:
                if key.char == "1":
                    if force_local_pd:
                        force_local_pd = False
                        print("\n" + "=" * 60)
                        print("[sim2real] Resuming normal operation (external controller re-enabled).")
                        print("=" * 60 + "\n")
                    elif unitree._safety_first_lowcmd_received:
                        # 外部控制器已连接：按 1 释放弹力绳（与 sim2sim 一致）
                        if elastic_band is not None and elastic_band.enable:
                            band_release_time = time.perf_counter() + 1.0
                            print("\n" + "=" * 60)
                            print("[sim2real] Elastic band will release after warmup (~1s)...")
                            print("=" * 60 + "\n")
                    elif not rl_engaged:
                        rl_engaged = True
                        band_release_time = time.perf_counter() + 1.0
                        print("\n" + "=" * 60)
                        print(f"[sim2real] RL policy ENGAGED! (task=walk)")
                        if elastic_band is not None:
                            print("[sim2real] Elastic band will release after warmup (~1s)...")
                        print("=" * 60 + "\n")
                elif key.char == "0":
                    band_release_time = float("inf")
                    if rl_engaged:
                        rl_engaged = False
                        if elastic_band is not None:
                            elastic_band.enable = True
                        print("\n" + "=" * 60)
                        print("[sim2real] RL policy DISENGAGED! Returning to PD hold.")
                        if elastic_band is not None:
                            print("[sim2real] Elastic band ENABLED (safety hold)")
                        print("=" * 60 + "\n")
                    if not force_local_pd:
                        force_local_pd = True
                        unitree._safety_first_lowcmd_received = False
                        if elastic_band is not None:
                            elastic_band.enable = True
                        print("[sim2real] EMERGENCY: Forced local PD Hold!")
                        print("[sim2real] Press '1' to resume normal operation.")
                    policy_bridge.command_vel[:] = 0.0
            except AttributeError:
                pass

        kb_listener = pynput_keyboard.Listener(on_press=_on_press)
        kb_listener.start()

        print("=" * 60)
        print(f"[sim2real] PD HOLD mode active (task=walk)")
        print("[sim2real] Robot held at default standing pose (pure PD, no RL)")
        if use_gamepad:
            print("[sim2real] Gamepad: A=engage RL, B=disengage RL, "
                  "Start+Select=quit, LeftStick=vel, RightStickX=yaw")
        else:
            print("[sim2real] Keyboard: 1=engage RL, 0=disengage RL + emergency PD hold")
        print("[sim2real] Start policy_controller.py to take over control via DDS")
        print("=" * 60)

        step_count = 0
        _external_handover_done = False
        _prev_controller_connected = False
        while viewer.is_running():
            step_start = time.perf_counter()

            # ── 手柄输入（与 sim2sim 一致，仅在没有外部控制器时生效） ──
            if use_gamepad:
                import pygame
                pygame.event.pump()
                btn_a = unitree.joystick.get_button(unitree.button_id["A"])
                btn_b = unitree.joystick.get_button(unitree.button_id["B"])
                btn_start = unitree.joystick.get_button(unitree.button_id["START"])
                btn_back = unitree.joystick.get_button(unitree.button_id["SELECT"])

                # Start + Select → 退出
                if btn_start and btn_back:
                    print("\n[sim2real] Gamepad Start+Select → Quit.")
                    break

                # A → 切入 RL（仅在无外部控制器时）
                if btn_a and not _gp_prev_a:
                    if not rl_engaged and not unitree._safety_first_lowcmd_received:
                        rl_engaged = True
                        band_release_time = time.perf_counter() + 1.0
                        print("\n" + "=" * 60)
                        print(f"[sim2real] RL policy ENGAGED! (task=walk)")
                        if elastic_band is not None:
                            print("[sim2real] Elastic band will release after warmup (~1s)...")
                        print("=" * 60 + "\n")

                # B → 退出 RL
                if btn_b and not _gp_prev_b:
                    if rl_engaged:
                        rl_engaged = False
                        band_release_time = float("inf")
                        if elastic_band is not None:
                            elastic_band.enable = True
                        print("\n" + "=" * 60)
                        print("[sim2real] RL policy DISENGAGED! Returning to PD hold.")
                        if elastic_band is not None:
                            print("[sim2real] Elastic band ENABLED (safety hold)")
                        print("=" * 60 + "\n")
                    policy_bridge.command_vel[:] = 0.0

                # 速度控制（仅 RL 模式下响应摇杆）
                if rl_engaged:
                    ly = unitree.joystick.get_axis(unitree.axis_id["LY"])
                    lx = unitree.joystick.get_axis(unitree.axis_id["LX"])
                    rx = unitree.joystick.get_axis(unitree.axis_id["RX"])
                    policy_bridge.command_vel[0] = -ly * MAX_GAMEPAD_VEL_X
                    policy_bridge.command_vel[1] = lx * MAX_GAMEPAD_VEL_Y
                    policy_bridge.command_vel[2] = rx * MAX_GAMEPAD_VEL_YAW

                _gp_prev_a = btn_a
                _gp_prev_b = btn_b

            locker.acquire()

            # ── 弹性拉力带 ──
            if config.ENABLE_ELASTIC_BAND and elastic_band is not None and elastic_band.enable:
                mj_data.xfrc_applied[band_attached_link, :3] = elastic_band.Advance(
                    mj_data.qpos[:3], mj_data.qvel[:3]
                )

            # ── 控制路由 ──
            # 优先级：force_local_pd > external controller > rl_engaged > PD Hold
            if force_local_pd:
                # 紧急本地 PD Hold：纯静态站立（忽略所有外部输入）
                q_meas = mj_data.sensordata[:NUM_MJC_ACTUATORS]
                dq_meas = mj_data.sensordata[NUM_MJC_ACTUATORS:2 * NUM_MJC_ACTUATORS]
                mj_data.ctrl[:] = (
                    _KP_HOLD_MJC * (_Q_HOLD_MJC - q_meas)
                    - _KD_HOLD_MJC * dq_meas
                )
                if step_count % 500 == 0:
                    print(f"[sim2real] Emergency PD hold (step {step_count})")
            elif unitree._safety_first_lowcmd_received:
                # 外部控制器已连接：用最近收到的目标位置在物理步频率重算 PD 扭矩
                # 这解决了 DDS 异步回调 47Hz vs 物理步 200Hz 的更新率差异：
                # sim2sim 的 compute_pd_torque() 每物理步都用最新传感器重算扭矩，
                # 而 LowCmdHandler 只在 DDS 消息到达时重算，间隙期扭矩保持不变，
                # 导致弹力绳释放等外力突变时 PD 响应不及时而摔倒。
                if rl_engaged:
                    rl_engaged = False
                    print("[sim2real] External controller detected, handing over RL control.")
                if not _external_handover_done:
                    _external_handover_done = True
                    print("[sim2real] External controller connected, transparent pass-through mode. "
                          "Press '1' to release elastic band.")
                q_meas = mj_data.sensordata[:NUM_MJC_ACTUATORS]
                dq_meas = mj_data.sensordata[NUM_MJC_ACTUATORS:2 * NUM_MJC_ACTUATORS]
                mj_data.ctrl[:] = (
                    unitree._last_kp * (unitree._last_q_des - q_meas)
                    - unitree._last_kd * dq_meas
                )
            elif rl_engaged:
                # 本地 RL 模式：策略推理 + PD 控制（每步重新计算扭矩）
                mj_data.ctrl[:] = policy_bridge.compute_pd_torque()
            else:
                # 本地 PD Hold：纯 PD 维持默认姿态（与 sim2sim 完全一致）
                q_meas = mj_data.sensordata[:NUM_MJC_ACTUATORS]
                dq_meas = mj_data.sensordata[NUM_MJC_ACTUATORS:2 * NUM_MJC_ACTUATORS]
                mj_data.ctrl[:] = (
                    _KP_HOLD_MJC * (_Q_HOLD_MJC - q_meas)
                    - _KD_HOLD_MJC * dq_meas
                )

            # ── 控制器断连检测：重新启用弹力绳保护 ──
            controller_connected = unitree._safety_first_lowcmd_received
            if _prev_controller_connected and not controller_connected:
                _external_handover_done = False
                band_release_time = float("inf")
                if elastic_band is not None:
                    elastic_band.enable = True
                print("[sim2real] External controller disconnected, elastic band re-enabled "
                      "(safety hold).")
            _prev_controller_connected = controller_connected

            mujoco.mj_step(mj_model, mj_data)

            # ── 自动撤绳：无论本地RL还是外部控制器，定时释放弹力绳 ──
            if (elastic_band is not None
                    and elastic_band.enable
                    and time.perf_counter() >= band_release_time):
                elastic_band.enable = False
                mj_data.xfrc_applied[band_attached_link, :3] = 0.0
                print("[sim2real] Elastic band released (warmup complete).")

            # 定期打印状态
            if rl_engaged and policy_bridge.episode_length_buf % 100 == 0:
                print(f"[sim2real] step={policy_bridge.episode_length_buf} "
                      f"cmd_vel={policy_bridge.command_vel}")

            locker.release()

            # 控制仿真频率与 SIMULATE_DT 一致
            time_until_next_step = mj_model.opt.timestep - (
                time.perf_counter() - step_start
            )
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
            step_count += 1

        kb_listener.stop()

    def PhysicsViewerThread():
        """可视化线程：独立于仿真和 DDS 通信"""
        while viewer.is_running():
            locker.acquire()
            viewer.sync()
            locker.release()
            time.sleep(config.VIEWER_DT)

else:
    raise ValueError(f"Unknown BRIDGE_MODE: {config.BRIDGE_MODE}. Use 'sim2sim' or 'sim2real'.")


if __name__ == "__main__":
    # 启动两个独立线程：可视化线程 + 仿真/控制线程
    # 这样可以避免可视化卡顿影响物理仿真的实时性
    viewer_thread = Thread(target=PhysicsViewerThread)
    sim_thread = Thread(target=SimulationThread)

    viewer_thread.start()
    sim_thread.start()
