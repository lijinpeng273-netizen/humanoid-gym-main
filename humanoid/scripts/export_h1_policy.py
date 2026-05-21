# export_h1_policy.py
import sys
sys.path.append('.')

# 注意: isaacgym 要求 torch 在其之后导入，所以 humanoid.envs 必须在 torch 之前
from humanoid.envs import *
from humanoid.utils import get_args, task_registry

import torch

# 加载训练好的环境与 runner
args = get_args()
args.task = 'h1_ppo'
args.resume = True
args.load_run = 'May15_16-57-29_'  # 指定运行的文件夹名
args.checkpoint = -1               # -1 = 该文件夹下最新的 checkpoint

env, env_cfg = task_registry.make_env(name=args.task, args=args)
ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args)

# JIT trace 导出: 追踪 actor 网络 (act_inference = actor(obs))
dummy_input = torch.randn(1, 615).to('cuda:0')  # [1, 615] = 15帧 × 41维观测

traced = torch.jit.trace(ppo_runner.alg.actor_critic.actor, dummy_input)
torch.jit.save(traced, '/home/ljp/humanoid-gym-main/logs/H1_ppo/exported/policies/h1_policy_jit.pt')
print("✅ 已导出 h1_policy_jit.pt")


