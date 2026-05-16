# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2021 ETH Zurich, Nikita Rudin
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

import torch
import torch.nn as nn
import torch.optim as optim

from .actor_critic import ActorCritic
from .rollout_storage import RolloutStorage

class PPO:
    actor_critic: ActorCritic
    def __init__(self,#PPO算法的实现，包含PPO的核心更新逻辑
                 actor_critic,#PPO的actor-critic网络，必须实现act()、evaluate()、get_actions_log_prob()、entropy()等方法
                 num_learning_epochs=1,#每次更新的学习轮数，越大越稳定，但内存占用也越大
                 num_mini_batches=1,#每次更新的mini batch数量，越大越稳定，但内存占用也越大
                 clip_param=0.2,#PPO剪切参数
                 gamma=0.998,#折扣因子
                 lam=0.95,#GAE的lambda参数
                 value_loss_coef=1.0,#值函数损失系数
                 entropy_coef=0.0,#熵系数
                 learning_rate=1e-3,#学习率
                 max_grad_norm=1.0,#梯度裁剪的最大范数
                 use_clipped_value_loss=True,#是否使用剪切的值函数损失
                 schedule="fixed",
                 desired_kl=0.01,#期望的KL散度，用于自适应学习率调整
                 device='cpu',
                 ):

        self.device = device

        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate

        # PPO components
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None # initialized later
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=learning_rate)
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs#学习轮数，越大越稳定，但内存占用也越大
        self.num_mini_batches = num_mini_batches#每次更新的mini batch数量，越大越稳定，但内存占用也越大
        self.value_loss_coef = value_loss_coef#值函数损失系数
        self.entropy_coef = entropy_coef#熵系数
        self.gamma = gamma#折扣因子
        self.lam = lam#GAE的lambda参数
        self.max_grad_norm = max_grad_norm#梯度裁剪的最大范数
        self.use_clipped_value_loss = use_clipped_value_loss#是否使用剪切的值函数损失

    # 初始化存储器，存储器用于存储每个环境的过渡数据，包括观察、动作、奖励等信息
    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        self.storage = RolloutStorage(num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, self.device)

    def test_mode(self):
        self.actor_critic.test()
    
    def train_mode(self):
        self.actor_critic.train()
    
    # PPO的核心更新逻辑，包括计算优势函数、更新策略网络和值函数网络等步骤
    def act(self, obs, critic_obs):#根据当前的观察和critic观察计算动作和价值，并将这些信息存储在过渡数据中，以便后续更新使用
        # Compute the actions and values
        self.transition.actions = self.actor_critic.act(obs).detach()
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        return self.transition.actions#返回计算得到的动作，以便环境进行交互
    
    # 在环境交互后处理奖励、done信号和其他信息，并将过渡数据存储到存储器中，同时重置过渡数据以准备下一次交互
    def process_env_step(self, rewards, dones, infos):
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        # Bootstrapping on time outs
        #如果环境返回了time_outs信息，说明有些环境在当前时间步达到了最大时间步数而不是自然结束，这时需要对这些环境的奖励进行引导，即将它们的奖励加上一个基于当前值函数估计的引导奖励，以便更好地训练PPO算法。具体来说，对于那些time_outs为True的环境，将它们的奖励加上一个基于当前值函数估计的引导奖励，该引导奖励是当前值函数估计乘以折扣因子gamma。通过这种方式，PPO算法可以更好地处理那些由于时间限制而非自然结束的环境，从而提高训练效果。
        if 'time_outs' in infos:
            self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device), 1)

        # Record the transition
        #在环境交互后处理奖励、done信号和其他信息，并将过渡数据存储到存储器中，同时重置过渡数据以准备下一次交互
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)
    
    # 在每个更新周期结束时计算优势函数和目标值，以便后续更新使用
    def compute_returns(self, last_critic_obs):#在每个更新周期结束时计算优势函数和目标值，以便后续更新使用。具体来说，首先使用当前的critic观察计算最后一个时间步的值函数估计，然后调用存储器的compute_returns方法来计算优势函数和目标值，其中gamma是折扣因子，lam是GAE的lambda参数。通过这种方式，PPO算法可以更好地利用过去的经验来更新策略网络和值函数网络，从而提高训练效果。
        last_values= self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)


    # PPO的核心更新逻辑，包括计算优势函数、更新策略网络和值函数网络等步骤
    def update(self):
        mean_value_loss = 0
        mean_surrogate_loss = 0

        # 生成mini batch数据，进行多轮学习，每轮学习中使用mini batch数据来更新策略网络和值函数网络。具体来说，首先调用存储器的mini_batch_generator方法来生成mini batch数据，该方法会根据指定的mini batch数量和学习轮数来划分存储器中的数据，并返回一个生成器对象。然后，在每轮学习中，使用生成器对象来获取当前的mini batch数据，包括观察、动作、目标值、优势函数等信息，并使用这些信息来计算替代损失、值函数损失和总损失，并进行梯度更新。通过这种方式，PPO算法可以更稳定地更新策略网络和值函数网络，从而提高训练效果。
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for obs_batch, critic_obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, \
            old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch in generator:

                #重新计算当前策略下的动作概率和价值
                self.actor_critic.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
                value_batch = self.actor_critic.evaluate(critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
                mu_batch = self.actor_critic.action_mean
                sigma_batch = self.actor_critic.action_std
                entropy_batch = self.actor_critic.entropy

                # KL，自适应学习率调整
                if self.desired_kl != None and self.schedule == 'adaptive':
                    with torch.inference_mode():
                        #计算当前策略和旧策略之间的KL散度
                        kl = torch.sum(
                            torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
                        kl_mean = torch.mean(kl)
                        #调整学习率，如果当前的KL散度大于期望的KL散度的两倍，则将学习率降低1.5倍；如果当前的KL散度小于期望的KL散度的一半且大于0，则将学习率提高1.5倍。通过这种方式，PPO算法可以自适应地调整学习率，以保持更新的稳定性和效率。
                        if kl_mean > self.desired_kl * 2.0:#策略过大更新，降低学习率
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:#策略更新过小，增加学习率
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        
                        for param_group in self.optimizer.param_groups:
                            param_group['lr'] = self.learning_rate


                # Surrogate loss
                #替代损失，
                ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))#计算代替损失
                surrogate = -torch.squeeze(advantages_batch) * ratio#计算剪切的代替损失，即将ratio限制在1.0 - clip_param和1.0 + clip_param之间，以避免过大的更新导致训练不稳定
                surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param,
                                                                                1.0 + self.clip_param)
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                # Value function loss
                #价值函数损失，如果use_clipped_value_loss为True，则使用剪切的值函数损失，即将当前的值函数输出限制在目标值附近一定范围内，以避免过大的更新导致训练不稳定；否则，直接使用均方误差作为值函数损失。通过这种方式，PPO算法可以更稳定地更新值函数网络，从而提高训练效果。
                if self.use_clipped_value_loss:
                    value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param,
                                                                                                    self.clip_param)
                    value_losses = (value_batch - returns_batch).pow(2)
                    value_losses_clipped = (value_clipped - returns_batch).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (returns_batch - value_batch).pow(2).mean()

                # 总损失是替代损失、值函数损失和熵损失的加权和，其中值函数损失乘以值函数损失系数，熵损失乘以熵系数。通过最小化总损失，PPO算法可以同时优化策略网络和值函数网络，并鼓励策略的探索性。
                loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

                # Gradient step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()

                mean_value_loss += value_loss.item()
                mean_surrogate_loss += surrogate_loss.item()

        # 平均值函数损失和替代损失是所有更新步骤的总和除以更新的总次数，其中更新的总次数等于学习轮数乘以mini batch数量。通过计算平均损失，PPO算法可以更好地评估训练过程中的性能，并进行相应的调整。 
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        self.storage.clear()

        return mean_value_loss, mean_surrogate_loss
