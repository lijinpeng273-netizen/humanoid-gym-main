# H1 sim2sim 部署方案

## 概述

将 Isaac Gym 训练的 H1 10-DOF PPO 策略导出为 TorchScript，在 MuJoCo 中可视化仿真验证。

核心思路：以 `hg_sim2sim_bridge.py`（策略桥接层）为主体，采纳 `h1sim2sim.py` 的 MuJoCo viewer 启动、渲染节流、实时调速方案。

## 文件结构

```
hg_config.py            ← 配置常量（从 h1_config.py 训练参数提取）
hg_sim2sim_bridge.py    ← 策略桥接层 + MuJoCo 可视化入口
hg_sim2sim.md            ← 本文档
```

## 修改清单

### 1. 新建 hg_config.py

**原因：** `hg_sim2sim_bridge.py` 从此文件导入配置常量，原文件不存在导致导入链断裂。

**内容：** 从 `h1_config.py` 训练配置中提取以下常量，集中管理 sim2sim/sim2real 部署参数：

| 类别 | 常量 | 值 | 来源 |
|------|------|----|------|
| 维度 | `HG_NUM_ACTION` | 10 | `H1Cfg.env.num_actions` |
| 维度 | `HG_NUM_OBS_PER_STEP` | 41 | `H1Cfg.env.num_single_obs` |
| 维度 | `HG_ACTOR_OBS_HISTORY_LENGTH` | 15 | `H1Cfg.env.frame_stack` |
| 维度 | `HG_POLICY_INPUT_DIM` | 615 | `frame_stack * num_single_obs` |
| 关节名 | `HG_JOINT_NAMES` | `[L_yaw, L_roll, ...]` | `default_joint_angles` 键 |
| PD 增益 | `HG_KPS` | `[200, 200, 200, 300, 40, ...]` | `H1Cfg.control.stiffness` |
| PD 增益 | `HG_KDS` | `[5, 5, 5, 6, 2, ...]` | `H1Cfg.control.damping` |
| PD 缩放 | `HG_KP_SCALE` | 1.0 | 训练侧无缩放，必须为 1.0 |
| PD 缩放 | `HG_KD_SCALE` | 1.0 | 同上 |
| 力矩限制 | `HG_TAU_LIMIT` | `[200, 200, 200, 300, 40, ...]` | PD 输出裁剪 |
| 默认姿态 | `HG_DEFAULT_DOF_POS` | `[0, 0, -0.4, 0.8, -0.4, ...]` | `H1Cfg.init_state.default_joint_angles` |
| 归一化 | `LIN_VEL_SCALE` | 2.0 | `H1Cfg.normalization.obs_scales.lin_vel` |
| 归一化 | `ANG_VEL_SCALE` | 1.0 | `H1Cfg.normalization.obs_scales.ang_vel` |
| 归一化 | `DOF_POS_SCALE` | 1.0 | `H1Cfg.normalization.obs_scales.dof_pos` |
| 归一化 | `DOF_VEL_SCALE` | 0.05 | `H1Cfg.normalization.obs_scales.dof_vel` |
| 归一化 | `QUAT_SCALE` | 1.0 | `H1Cfg.normalization.obs_scales.quat` |
| 归一化 | `CLIP_OBSERVATIONS` | 18.0 | `H1Cfg.normalization.clip_observations` |
| 归一化 | `CLIP_ACTIONS` | 18.0 | `H1Cfg.normalization.clip_actions` |
| 控制 | `DECIMATION` | 10 | `H1Cfg.control.decimation` |
| 控制 | `SIMULATE_DT` | 0.001 | 物理步长 1000 Hz |
| 控制 | `POLICY_DT` | 0.01 | = `SIMULATE_DT * DECIMATION`，策略 100 Hz |
| 控制 | `ACTION_SCALE` | 0.25 | `H1Cfg.control.action_scale` |
| 控制 | `CYCLE_TIME` | 0.64 | `H1Cfg.rewards.cycle_time` |
| 控制 | `WARMUP_STEPS` | 50 | 预热步数，逐步释放策略控制 |
| 速度限幅 | `VEL_X_MAX/MIN` 等 | ±0.5~1.0 | 键盘交互调整速度的边界 |

---

### 2. 修改 hg_sim2sim_bridge.py

#### 2a. 新增导入

**原因：** `HG10PolicyBridge` 类不需要可视化模块，但 `run_mujoco()` 需要。

```python
import argparse          # 命令行参数解析
import time              # 渲染节流 + 实时调速
import mujoco_viewer     # MuJoCo 可视化窗口
from tqdm import tqdm    # 进度条
```

同时从 `hg_config` 补充导入 `SIMULATE_DT`（物理步长）。

#### 2b. 新增 cmd 类

**原因：** 从 `h1sim2sim.py` 复刻速度指令承载方式，供 `run_mujoco()` 使用。

```python
class cmd:
    vx = 0.4    # 前进速度 [m/s]
    vy = 0.0    # 横向速度 [m/s]
    dyaw = 0.0  # 偏航角速度 [rad/s]
```

#### 2c. 新增 run_mujoco() 函数 + __main__ 入口

**原因：** 原 `hg_sim2sim_bridge.py` 只有桥接层类定义，没有可执行入口。采纳 `h1sim2sim.py` 的 MuJoCo 可视化方案，提供完整的仿真循环。

**采纳的三个方案：**

| 方案 | 来源 | 代码要点 | 作用 |
|------|------|---------|------|
| Viewer 启动 | `h1sim2sim.py` | `mujoco_viewer.MujocoViewer(model, data)` | 创建可视化窗口 |
| 30 FPS 渲染 | `h1sim2sim.py` | `if now - last >= 1/30: viewer.render()` | 渲染不阻塞物理计算 |
| 窗口存活检查 | `h1sim2sim.py` | `if viewer.is_alive: ... else: break` | 关闭窗口优雅退出 |
| 实时调速 | `h1sim2sim.py` | `time.sleep(expected_wall - elapsed)` | 仿真 = 真实时间 1x |

**与 h1sim2sim.py 的关键区别：**

```
h1sim2sim.py 控制流：
  for step in range(60000):
      get_obs()                         ← 手动读取传感器
      if decimation: policy(...)        ← 手动策略推理
      target_q = action * scale + default
      tau = Kp*(target_q - q) - Kd*dq  ← 手动 PD 控制
      mj_step()                          ← 手动物理步进
      render(); pace()                   ← 手动渲染调速

合并后控制流：
  for step in range(6000):
      bridge.step()                     ← 一行封装上述全部逻辑
      render(); pace()                  ← 渲染调速保持不变
```

外层循环从 ~50 行压缩为 1 行 `bridge.step()`，观测构建、策略推理、PD 控制、10 子步降采样全部内聚在桥接层。

**命令行接口：**

```
python hg_sim2sim_bridge.py --load_model h1_policy_jit.pt [--model_path PATH] [--duration SEC]
```

---

### 3. 修复 HG_KP_SCALE（hg_config.py）

**现象：** 策略在 MuJoCo 中运行时机器人摔倒，与训练行为不一致。

**原因：** `HG_KP_SCALE = 0.8` 将 10 个关节的 PD 位置刚度统一降低 20%。

```
PD 公式：tau = (HG_KPS * HG_KP_SCALE) * (target_q - q) - (HG_KDS * HG_KD_SCALE) * dq
                      ^^^^^^^^^^^^^^^^
                      训练侧 = 1.0，sim2sim 误设为 0.8
```

| 关节 | 训练 Kp | 实际 Kp (×0.8) | 损失 |
|------|---------|---------------|------|
| hip_yaw/roll/pitch | 200 | 160 | -20% |
| knee | 300 | 240 | -20% |
| ankle | 40 | 32 | -20% |

关节刚度不足 → 无法精确跟踪策略输出 → 姿态误差累积 → 摔倒。

**修复：** `HG_KP_SCALE = 1.0`，与训练侧完全一致。

## 数据流

```
MuJoCo XML (h1_mujoco.xml + scene_mujoco.xml)
       │
       ▼
  mjModel / mjData  ──→  mujoco_viewer.MujocoViewer  (30 FPS 渲染)
       │                         ▲
       ▼                         │ viewer.render()
  HG10PolicyBridge               │
       │                         │
       ├── get_obs()             │  从 sensor 读 framequat/gyro
       │                         │  从 qpos/qvel 读关节状态
       │                         │  构建 41 维单帧观测
       │                         │  维护 15 帧滚动历史
       │                         │
       ├── policy()              │  TorchScript 推理 → 10 维 action
       │                         │
       ├── _pd_control()         │  tau = Kp*err - Kd*vel
       │                         │
       └── mj_step() × 10        │  降采样循环，0.01s 仿真时间
                                 │
  run_mujoco() 外层循环          │
       │                         │
       ├── bridge.step()  ───────┘
       ├── viewer.render()  (30 FPS 节流)
       └── time.sleep()     (实时调速 1x)
```

## 使用方式

```bash
cd humanoid/scripts

# 基本用法
python hg_sim2sim_bridge.py --load_model h1_policy_jit.pt

# 自定义模型和时长
python hg_sim2sim_bridge.py --load_model h1_policy_jit.pt \
    --model_path /path/to/scene.xml --duration 30.0
```

## 依赖

- Python 3.8+
- `mujoco` (2.3.6+)
- `mujoco_viewer`
- `torch` (2.0+)
- `numpy`, `scipy`, `tqdm`
