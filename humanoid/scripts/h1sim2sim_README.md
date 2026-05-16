# H1 Sim-to-Sim (Isaac Gym → MuJoCo)

将 Isaac Gym 中训练好的 H1 策略部署到 MuJoCo 仿真中可视化。

## 环境准备

```bash
pip install mujoco mujoco-viewer scipy tqdm
```

## 导出策略模型

训练完成后，使用 TorchScript 导出推理策略：

```python
# 在训练脚本或单独脚本中
policy = ppo_runner.get_inference_policy()                          # 获取 act_inference (确定性)
dummy_input = torch.randn(1, 615).to('cuda:0')                     # [1, 615] = 15 frames × 41 obs
traced = torch.jit.trace(policy, dummy_input)                       # JIT trace
torch.jit.save(traced, '/path/to/h1_policy_jit.pt')                # 保存 .pt 文件
```

导出后的 `.pt` 文件可直接被 `h1sim2sim.py` 加载。

## 运行

```bash
cd humanoid-gym-main
python humanoid/scripts/h1sim2sim.py --load_model /path/to/h1_policy_jit.pt
```

### 可选参数

| 参数 | 说明 | 默认值 |
|---|---|---|
| `--load_model` | (**必填**) 导出的 TorchScript 策略文件路径 | - |
| `--model_path` | 自定义 MuJoCo XML 路径 | `resources/robots/h1/scene.xml` |

## 自定义行走命令

编辑 `h1sim2sim.py` 中的 `cmd` 类：


```python
class cmd:
    vx = 0.4    # 前进速度 [m/s]    (训练范围 0.0 ~ 0.6)
    vy = 0.0    # 侧移速度 [m/s]    (训练范围 -0.3 ~ 0.3)
    dyaw = 0.0  # 转向角速度 [rad/s] (训练范围 -0.3 ~ 0.3)
```

## 与 XBot-L sim2sim 的关键区别

| 项目 | XBot-L | H1 |
|---|---|---|
| 动作维度 | 12 | **10** |
| 单帧观测 | 47 | **41** |
| 堆叠观测 | 705 | **615** |
| 默认关节角度 | 全零 | **非零** (-0.4, 0.8, -0.4, ...) |
| 动作缩放 | 0.25 | **0.25** |
| PD 刚度 | 6 种值 | 4 种值 (hip:200, knee:300, ankle:40) |

## 已知问题

- 初始时机器人在 MuJoCo 中从默认微蹲姿态开始，前几步可能有轻微调整
- MuJoCo 和 Isaac Gym 的物理引擎差异可能导致行走效果略有不同
- 若崩溃卡住，检查 `scene.xml` 是否正确引入了 `h1.xml`
