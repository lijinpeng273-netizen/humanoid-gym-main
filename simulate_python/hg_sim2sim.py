#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hg_sim2sim.py — 10-DOF H1 Sim2Sim（MuJoCo 可视化 + Humanoid-Gym 策略）
=====================================================================
在 MuJoCo 可视化环境中运行 humanoid-gym 训练的 TorchScript 策略，
使用 HG10PolicyBridge 做策略推理和 PD 控制。

用法:
  python hg_sim2sim.py --load_model=../Exported_policy/<policy>.pt \\
      --vx=0.4 --duration=30.0

控制（键盘）:
  1: 接合 RL 策略        0: 断开 RL / 紧急 PD Hold
  4/5: vel_x +/-0.2      6/7: vel_y +/-0.2
  8/9: yaw +/-0.2        d: 打印 PD 调试信息
  r: 重置 episode

控制（游戏手柄，连接 /dev/input/js0）:
  A: 接合 RL             B: 断开 RL
  左摇杆: vel_x/vel_y    右摇杆X: yaw_rate
  Start+Select: 退出

===== sim2sim 注意事项 =====
1. 时序架构：
   仿真循环以 策略步（0.01s）为单位计数，不是物理步（0.001s）。
   bridge.step() 内部会跑 10 次 mj_step()，调用方不要重复步进。

2. PD Hold 模式：
   断开 RL 时使用和 RL 相同的 Kp/Kd 做默认姿态保持。
   这比用更小的增益更安全——机器人不会在切换瞬间因增益突变而抖动。

3. 弹性绳（Elastic Band）：
   只在仿真启动时使用，帮助机器人从初始姿态站立起来。
   实机必须禁用（实机靠自身 PD 站立）。

4. log_csv：
   日志记录策略频率（100Hz）的数据，可用于事后分析或和训练曲线对比。
"""

import argparse
import csv
import math
import os
import time
import threading

import mujoco
import mujoco.viewer
import numpy as np
import torch  # 在主线程导入 PyTorch（避免 atexit 报错）

from hg_config import POLICY_PATH, HG_JOINT_NAMES, VEL_X_MAX, VEL_X_MIN, VEL_Y_MAX, VEL_Y_MIN, VEL_YAW_MAX, VEL_YAW_MIN
from hg_sim2sim_bridge import HG10PolicyBridge, HG_NUM_ACTION, HG_KPS, HG_KDS, HG_DEFAULT_DOF_POS


# =====================================================================
# 路径解析：定位 10 电机版本的 MJCF
# =====================================================================
# 【重要】这个 MJCF 和 unitree_robots/h1/scene.xml 不同：
#   - h1.xml 只有 10 个电机（腿部关节），没有躯干/手臂关节
#   - h1.xml 只有 7 个 sensor 元素（framequat + gyro）
#   - 执行器顺序与 humanoid-gym 训练一致，可以直接用
# =====================================================================

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_HG_MJCF_PATH = os.path.normpath(
    os.path.join(_SCRIPT_DIR, "/home/ljp/human_learn/humanoid-gym-main-try/resources/robots/h1/mjcf/h1.xml")
)
# /home/ljp/human_learn/humanoid-gym-main-try/resources/robots/h1/mjcf/h1.xml

# =====================================================================
# 游戏手柄读取器（原始 Linux joystick API）
# =====================================================================
# 使用 /dev/input/js0 的原始 evdev 协议，无需 pygame/SDL 依赖。
# 如果手柄未连接，is_connected() 返回 False，调用方自动退化为键盘控制。
# =====================================================================

class GamepadReader:
    """通过 Linux joystick API 读取 /dev/input/js0。"""

    BUTTON_A = 0; BUTTON_B = 1; BUTTON_X = 2; BUTTON_Y = 3
    BUTTON_LB = 4; BUTTON_RB = 5; BUTTON_BACK = 6; BUTTON_START = 7
    AXIS_LX = 0; AXIS_LY = 1; AXIS_LT = 2; AXIS_RX = 3
    AXIS_RY = 4; AXIS_RT = 5; AXIS_DPAD_X = 6; AXIS_DPAD_Y = 7
    _EVENT_FORMAT = "IhBB"
    _EVENT_SIZE = 8
    _JS_EVENT_BUTTON = 0x01
    _JS_EVENT_AXIS = 0x02

    def __init__(self, device="/dev/input/js0"):
        self.device = device
        self._lock = threading.Lock()
        self._buttons = {}
        self._axes = {}
        self._running = False
        self._thread = None
        self._fd = None
        try:
            self._fd = open(device, "rb", buffering=0)
            self._connected = True
        except (FileNotFoundError, PermissionError, OSError):
            self._connected = False

    def is_connected(self): return self._connected

    def start(self):
        if not self._connected or self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._fd:
            try:
                self._fd.close()
            except OSError:
                pass

    def _read_loop(self):
        import struct
        while self._running:
            try:
                data = self._fd.read(self._EVENT_SIZE)
                if not data:
                    break
                _, value, ev_type, number = struct.unpack(self._EVENT_FORMAT, data)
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
        raw = self.get_axis(axis_id)
        val = raw / 32767.0
        if abs(val) < deadzone:
            return 0.0
        sign = 1.0 if val > 0 else -1.0
        return (abs(val) - deadzone) / (1.0 - deadzone) * sign


# =====================================================================
# 主程序
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="H1 10-DOF Sim2Sim（humanoid-gym 策略）")
    parser.add_argument("--load_model", type=str, default=POLICY_PATH,
                        help="导出的 JIT 策略路径（默认取自 hg_config.py）")
    parser.add_argument("--duration", type=float, default=60.0, help="仿真时长（秒）")
    parser.add_argument("--vx", type=float, default=0.0, help="前向速度指令")
    parser.add_argument("--vy", type=float, default=0.0, help="横向速度指令")
    parser.add_argument("--dyaw", type=float, default=0.0, help="偏航角速度指令")
    parser.add_argument("--ramp_time", type=float, default=0.0, help="指令从零匀加速到目标值的时间（秒）")
    parser.add_argument("--log_csv", type=str, default="", help="CSV 日志路径（可选）")
    parser.add_argument("--headless", action="store_true", help="无界面运行（纯计算，不显示窗口）")
    parser.add_argument("--action_delay", type=int, nargs=2, default=None,
                        metavar=("MIN", "MAX"), help="动作延迟范围（步数，可选）")
    args = parser.parse_args()

    # ── 加载 MuJoCo 模型 ───────────────────────────────────────────
    if not os.path.isfile(_HG_MJCF_PATH):
        raise FileNotFoundError(f"MJCF 模型未找到: {_HG_MJCF_PATH}")
    mj_model = mujoco.MjModel.from_xml_path(_HG_MJCF_PATH)
    mj_model.opt.timestep = 0.001  # 物理步长 1ms（与训练一致）
    mj_data = mujoco.MjData(mj_model)

    # ── 创建桥接层 ─────────────────────────────────────────────────
    bridge = HG10PolicyBridge(mj_model, mj_data, policy_path=args.load_model)
    if args.action_delay is not None:
        bridge.set_action_delay(min_delay=args.action_delay[0], max_delay=args.action_delay[1])

    # PD Hold 增益（与 RL 模式相同——这些增益做静态保持是安全的）
    q_hold = HG_DEFAULT_DOF_POS.copy()
    kp_hold = HG_KPS.copy()
    kd_hold = HG_KDS.copy()

    # ── 弹性绳（辅助站立） ─────────────────────────────────────────
    # 仿真启动初期弹性绳拉住骨盆防止摔倒，RL 接合后自动释放
    from unitree_sdk2py_bridge import ElasticBand

    elastic_band = ElasticBand()
    band_attached_link = mj_model.body("pelvis").id

    if args.headless:
        viewer = None
    else:
        # 自定义 key_callback：MuJoCo 默认对数字键 0-5 会切换几何体组的可见性，
        # 与我们控制 RL 接合/断开的按键冲突。
        # 修复：MuJoCo 3.x 中 geomgroup 属于 MjvOption（可视化选项），
        # 而非 MjOption（物理选项）。MjvOption 通过 viewer Handle 访问。
        # 回调定义时 viewer 尚未赋值，但 Python 闭包捕获变量名而非值，
        # 在按键触发时 viewer 已可用。
        def _viewer_key_callback(key):
            if viewer is not None and ord('0') <= key <= ord('5'):
                idx = key - ord('0')
                viewer.opt.geomgroup[idx] = 1
            elastic_band.MujuocoKeyCallback(key)

        viewer = mujoco.viewer.launch_passive(
            mj_model, mj_data, key_callback=_viewer_key_callback
        )

    # ── 状态变量 ───────────────────────────────────────────────────
    rl_engaged = False            # RL 策略是否接合
    band_release_time = float("inf")  # 弹性绳自动释放时间
    cmd_vx = args.vx
    cmd_vy = args.vy
    cmd_dyaw = args.dyaw

    # CSV 日志
    log_file = None
    log_writer = None
    if args.log_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_csv)), exist_ok=True)
        log_file = open(args.log_csv, "w", newline="")
        log_writer = csv.writer(log_file)
        log_writer.writerow([
            "time", "cmd_vx", "base_x", "base_z",
            "base_vx", "base_vy", "base_vz",
            "roll", "pitch", "yaw",
            "max_abs_tau", "max_abs_dq", "max_abs_action",
        ])

    # 线程锁（保护 mj_data 的并发访问）
    locker = threading.Lock()
    running = True

    # ── 游戏手柄 ───────────────────────────────────────────────────
    gamepad = GamepadReader()
    use_gamepad = gamepad.is_connected()
    if use_gamepad:
        gamepad.start()
        print("[hg_sim2sim] 检测到手柄。A=接合RL, B=断开RL, "
              "左摇杆=速度, 右摇杆X=偏航")
    else:
        print("[hg_sim2sim] 未检测到手柄，使用键盘控制。")

    # 键盘监听（仅当没有手柄时启用）
    kb_listener = None
    if not use_gamepad:
        from pynput import keyboard

        def _on_press(key):
            nonlocal rl_engaged, band_release_time
            try:
                # 通用键（任何模式都响应）
                if key.char == "d":
                    print(f"\n[PD] {'Joint':<18s} {'q_des':>7s} {'q_act':>7s} {'Kp':>7s} {'Kd':>7s} {'tau':>8s}")
                    print("-" * 70)
                    for i in range(HG_NUM_ACTION):
                        q_act = mj_data.qpos[bridge._qpos_adrs[i]]
                        tau = mj_data.ctrl[i]
                        if rl_engaged:
                            q_des = getattr(bridge, '_q_des', HG_DEFAULT_DOF_POS)[i]
                            kp = HG_KPS[i]
                            kd = HG_KDS[i]
                        else:
                            q_des = HG_DEFAULT_DOF_POS[i]
                            kp = kp_hold[i]
                            kd = kd_hold[i]
                        print(f"[PD] {HG_JOINT_NAMES[i]:<18s} {q_des:7.3f} {q_act:7.3f} {kp:7.1f} {kd:7.1f} {tau:8.3f}")
                    print()
                elif key.char == "r":
                    bridge.reset()
                elif key.char == "1" and not rl_engaged:
                    rl_engaged = True
                    band_release_time = time.perf_counter() + 1.0
                    print("\n" + "=" * 60)
                    print("[hg_sim2sim] RL 策略已接合！")
                    print("=" * 60 + "\n")
                elif key.char == "0":
                    band_release_time = float("inf")
                    if rl_engaged:
                        rl_engaged = False
                        if elastic_band is not None:
                            elastic_band.enable = True
                        print("[hg_sim2sim] RL 已断开 → PD Hold")
                    bridge.command_vel[:] = 0.0
                    print("[CMD] 速度已重置")
                elif rl_engaged:
                    if key.char == "4":
                        bridge.adjust_command_vel(0, 0.2)
                    elif key.char == "5":
                        bridge.adjust_command_vel(0, -0.2)
                    elif key.char == "6":
                        bridge.adjust_command_vel(1, -0.2)
                    elif key.char == "7":
                        bridge.adjust_command_vel(1, 0.2)
                    elif key.char == "8":
                        bridge.adjust_command_vel(2, -0.2)
                    elif key.char == "9":
                        bridge.adjust_command_vel(2, 0.2)
            except AttributeError:
                pass

        kb_listener = keyboard.Listener(on_press=_on_press)

    # 手柄状态追踪（用于上升沿检测）
    _gp_a_prev = False
    _gp_b_prev = False

    # ── 仿真线程 ───────────────────────────────────────────────────
    # 仿真循环以 策略步（0.01s）为单位计数：
    #   - PD Hold 模式：手动循环 10 次 mj_step
    #   - RL 模式：bridge.step() 内部处理 10 次 mj_step
    # 两种模式消耗相同的仿真时间（0.01s），确保时序一致性。
    # ───────────────────────────────────────────────────────────────

    def simulation_thread():
        nonlocal rl_engaged, band_release_time, _gp_a_prev, _gp_b_prev, cmd_vx, cmd_vy, cmd_dyaw, running

        # 总策略步数 = 仿真时长 / 策略周期（0.01s）
        total_policy_steps = int(args.duration / 0.01)
        policy_step = 0

        if not use_gamepad and kb_listener is not None:
            kb_listener.start()

        print("=" * 60)
        print("[hg_sim2sim] PD HOLD 模式（默认姿态保持）")
        print("[hg_sim2sim] 按 '1' 接合 RL  |  '0' 断开 RL")
        print("=" * 60)

        # ── 速度指令初始化 ─────────────────────────────────────────
        # 指令来源有二：
        #   1. 命令行参数 --vx/--vy/--dyaw（恒定速度模式）
        #   2. 键盘 4-9 或手柄摇杆（纯手动控制模式）
        # 两种模式二选一：
        #   - 如果设置了 --vx/--vy/--dyaw 中的任意非零值，用斜坡从 0 启动到目标值
        #   - 如果全部为零（默认），则纯靠键盘/手柄控制
        # 注意：斜坡只在启动时一次性设置初始速度，之后键盘/手柄可以自由增减，
        #       不会每步被覆盖。
        # ────────────────────────────────────────────────────────────
        _target_cmd = np.array([args.vx, args.vy, args.dyaw])
        _has_constant_cmd = np.any(np.abs(_target_cmd) > 1e-6)
        _cmd_set_by_ramp = False  # 标记斜坡是否已完成

        while running and policy_step < total_policy_steps:
            sim_time = policy_step * 0.01
            step_start = time.perf_counter()

            # ── 斜坡初始化（仅执行一次） ─────────────────────────
            if _has_constant_cmd and not _cmd_set_by_ramp:
                ramp = 1.0 if args.ramp_time <= 0.0 else min(1.0, sim_time / args.ramp_time)
                _vel = _target_cmd * ramp
                _vel[0] = np.clip(_vel[0], VEL_X_MIN, VEL_X_MAX)
                _vel[1] = np.clip(_vel[1], VEL_Y_MIN, VEL_Y_MAX)
                _vel[2] = np.clip(_vel[2], VEL_YAW_MIN, VEL_YAW_MAX)
                bridge.command_vel[:] = _vel
                if ramp >= 1.0:
                    _cmd_set_by_ramp = True  # 斜坡完成，之后由键盘/手柄控制
            elif not _has_constant_cmd and not _cmd_set_by_ramp:
                # 无恒定指令，确保从零开始
                bridge.command_vel[:] = 0.0
                _cmd_set_by_ramp = True

            # ── 游戏手柄输入 ──────────────────────────────────────
            if use_gamepad:
                btn_a = gamepad.get_button(GamepadReader.BUTTON_A)
                btn_b = gamepad.get_button(GamepadReader.BUTTON_B)
                btn_start = gamepad.get_button(GamepadReader.BUTTON_START)
                btn_back = gamepad.get_button(GamepadReader.BUTTON_BACK)

                if btn_start and btn_back:
                    print("[hg_sim2sim] 手柄 Start+Select → 退出")
                    running = False
                    break

                if btn_a and not _gp_a_prev and not rl_engaged:
                    rl_engaged = True
                    band_release_time = time.perf_counter() + 1.0
                    print("[hg_sim2sim] RL 已接合（手柄）")

                if btn_b and not _gp_b_prev:
                    if rl_engaged:
                        rl_engaged = False
                        band_release_time = float("inf")
                        if elastic_band is not None:
                            elastic_band.enable = True
                        print("[hg_sim2sim] RL 已断开 → PD Hold（手柄）")
                    bridge.command_vel[:] = 0.0
                    print("[CMD] 速度已重置")

                if rl_engaged:
                    ly = gamepad.get_axis_normalized(GamepadReader.AXIS_LY)
                    lx = gamepad.get_axis_normalized(GamepadReader.AXIS_LX)
                    rx = gamepad.get_axis_normalized(GamepadReader.AXIS_RX)
                    bridge.command_vel[0] = np.clip(-ly * VEL_X_MAX, VEL_X_MIN, VEL_X_MAX)
                    # vy/yaw 取反：Isaac Gym +y 向左（正 vy = 左走），游戏手柄推右期望右走
                    bridge.command_vel[1] = np.clip(-lx * VEL_Y_MAX, VEL_Y_MIN, VEL_Y_MAX)
                    bridge.command_vel[2] = np.clip(-rx * VEL_YAW_MAX, VEL_YAW_MIN, VEL_YAW_MAX)

                _gp_a_prev = btn_a
                _gp_b_prev = btn_b

            # ── 物理步进 ──────────────────────────────────────────
            locker.acquire()

            # 弹性绳：初始辅助站立力，只在仿真开始阶段使用
            if elastic_band is not None and elastic_band.enable:
                mj_data.xfrc_applied[band_attached_link, :3] = elastic_band.Advance(
                    mj_data.qpos[:3], mj_data.qvel[:3]
                )

            if not rl_engaged:
                # PD Hold 模式：跑 10 个物理步，每个步子都计算 PD 力矩保持默认姿态
                for _ in range(10):
                    q = mj_data.qpos[bridge._qpos_adrs].copy()
                    dq = mj_data.qvel[bridge._qvel_adrs].copy()
                    tau = kp_hold * (q_hold - q) - kd_hold * dq
                    mj_data.ctrl[:] = tau
                    mujoco.mj_step(mj_model, mj_data)
            else:
                # RL 模式：bridge.step() 内部跑 1 次推理 + 10 个物理步
                # 调用方不要再手动 mj_step
                bridge.step()

            locker.release()

            # ── 自动释放弹性绳 ────────────────────────────────────
            # RL 接合 1 秒后自动关闭弹性绳，让机器人完全自主站立
            if (rl_engaged and elastic_band is not None
                    and elastic_band.enable
                    and time.perf_counter() >= band_release_time):
                elastic_band.enable = False
                mj_data.xfrc_applied[band_attached_link, :3] = 0.0
                print("[hg_sim2sim] 弹性绳已释放。")

            # ── CSV 日志 ───────────────────────────────────────────
            if log_writer is not None:
                _, _, euler = bridge.get_base_obs()
                tau = mj_data.ctrl[:].copy()
                dq = mj_data.qvel[bridge._qvel_adrs].copy()
                log_writer.writerow([
                    sim_time,
                    bridge.command_vel[0],
                    mj_data.qpos[0],
                    mj_data.qpos[2],
                    mj_data.qvel[0],
                    mj_data.qvel[1],
                    mj_data.qvel[2],
                    euler[0], euler[1], euler[2],
                    np.max(np.abs(tau)),
                    np.max(np.abs(dq)),
                    np.max(np.abs(bridge.action)),
                ])

            # ── 状态打印 ─────────────────────────────────────────
            if rl_engaged and bridge.episode_length_buf % 100 == 0:
                print(f"[t={sim_time:.2f}] cmd={bridge.command_vel}")

            policy_step += 1

            # 速率控制：维持 100Hz（10ms 周期）
            elapsed = time.perf_counter() - step_start
            remaining = 0.01 - elapsed
            if remaining > 0:
                time.sleep(remaining)

        # 清理
        if log_file is not None:
            log_file.close()
        print(f"[hg_sim2sim] 仿真结束（{args.duration}s）")

    # ── 渲染线程 ───────────────────────────────────────────────────
    # 与仿真线程共享 mj_data，通过 locker 保护并发访问
    # ───────────────────────────────────────────────────────────────

    def viewer_thread():
        while running and viewer is not None and viewer.is_running():
            locker.acquire()
            viewer.sync()
            locker.release()
            time.sleep(0.02)  # 50fps 渲染

    # ── 启动线程 ───────────────────────────────────────────────────
    sim_t = threading.Thread(target=simulation_thread, daemon=True)
    sim_t.start()

    if viewer is not None:
        view_t = threading.Thread(target=viewer_thread, daemon=True)
        view_t.start()
        # 主线程保持存活
        try:
            while sim_t.is_alive():
                sim_t.join(timeout=0.5)
        except KeyboardInterrupt:
            pass
    else:
        sim_t.join()

    # 清理
    if kb_listener is not None:
        kb_listener.stop()
    if use_gamepad:
        gamepad.stop()
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
