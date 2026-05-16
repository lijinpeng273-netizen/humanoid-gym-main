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


from humanoid.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


class H1Cfg(LeggedRobotCfg):
    """
    Configuration class for the H1 humanoid robot.
    """
    class env(LeggedRobotCfg.env):
        # change the observation dim
        frame_stack = 15#策略网络（actor）观测的堆叠帧数
        c_frame_stack = 3#critic网络观测的堆叠帧数，通常较少以减少计算负担
        num_single_obs = 41
        num_observations = int(frame_stack * num_single_obs)
        single_num_privileged_obs = 65
        num_privileged_obs = int(c_frame_stack * single_num_privileged_obs)
        num_actions = 10    # 10 DoF
        num_envs = 4096
        episode_length_s = 24     # episode length in seconds
        use_ref_actions = False   # speed up training by using reference actions是否在策略输出的动作上叠加参考轨迹。

    class safety:
        # safety factors
        pos_limit = 1.0
        vel_limit = 1.0
        torque_limit = 0.85

    class asset(LeggedRobotCfg.asset):#定义机器人模型的加载和物理属性，包括URDF文件、碰撞检测和自碰撞设置。
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/h1/urdf/h1.urdf'

        name = "h1"
        foot_name = "ankle"
        knee_name = "knee"

        terminate_after_contacts_on = ['pelvis']
        penalize_contacts_on = ["pelvis"]
        self_collisions = 0  # 1 to disable, 0 to enable...bitwise filter
        flip_visual_attachments = False
        replace_cylinder_with_capsule = False
        fix_base_link = False

    class terrain(LeggedRobotCfg.terrain):#定义环境中的地形类型和相关参数，包括地形的长度、宽度、行数和列数，以及不同类型地形的比例。
        mesh_type = 'plane'
        # mesh_type = 'trimesh'
        curriculum = False
        # rough terrain only:
        measure_heights = False
        static_friction = 0.6
        dynamic_friction = 0.6
        terrain_length = 8.
        terrain_width = 8.
        num_rows = 20  # number of terrain rows (levels)
        num_cols = 20  # number of terrain cols (types)
        max_init_terrain_level = 10  # starting curriculum state
        # plane; obstacles; uniform; slope_up; slope_down, stair_up, stair_down
        terrain_proportions = [0.2, 0.2, 0.4, 0.1, 0.1, 0, 0]
        restitution = 0.

    class noise:#定义环境中的噪声类型和相关参数，包括是否添加噪声以及不同类型噪声的比例。
        add_noise = True
        noise_level = 0.6    # scales other values

        class noise_scales:
            dof_pos = 0.05
            dof_vel = 0.5
            ang_vel = 0.1
            lin_vel = 0.05
            quat = 0.03
            height_measurements = 0.1

    class init_state(LeggedRobotCfg.init_state):#定义机器人的初始状态，包括位置、姿态和关节角度等参数。
        pos = [0.0, 0.0, 1.0]

        default_joint_angles = {  # = target angles [rad] when action = 0.0
            'left_hip_yaw_joint': 0.,
            'left_hip_roll_joint': 0.,
            'left_hip_pitch_joint': -0.4,
            'left_knee_joint': 0.8,
            'left_ankle_joint': -0.4,
            'right_hip_yaw_joint': 0.,
            'right_hip_roll_joint': 0.,
            'right_hip_pitch_joint': -0.4,
            'right_knee_joint': 0.8,
            'right_ankle_joint': -0.4,
        }

    class control(LeggedRobotCfg.control):#定义机器人的控制参数，包括PD控制器的刚度和阻尼参数、动作缩放因子以及控制更新的频率等。
        # PD Drive parameters:
        # stiffness = {'leg_roll': 200.0, 'leg_pitch': 350.0, 'leg_yaw': 200.0,
        #              'knee': 350.0, 'ankle': 15}
        # damping = {'leg_roll': 10, 'leg_pitch': 10, 'leg_yaw':
        #            10, 'knee': 10, 'ankle': 10}
        #机器人刚度和阻尼参数，定义了PD控制器的行为。刚度参数决定了机器人对关节位置误差的响应强度，而阻尼参数则影响机器人对关节速度的响应。
        stiffness = {'hip_yaw': 200,
                     'hip_roll': 200,
                     'hip_pitch': 200,
                     'knee': 300,
                     'ankle': 40,
                     }  # [N*m/rad]
        damping = {  'hip_yaw': 5,
                     'hip_roll': 5,
                     'hip_pitch': 5,
                     'knee': 6,
                     'ankle': 2,
                     }  # [N*m/rad]  # [N*m*s/rad]

        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.3  #动作缩放因子，定义了策略网络输出的动作值如何转换为实际的关节目标角度。具体来说，目标角度等于动作缩放因子乘以策略输出的动作值加上默认关节角度。
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 10  # 100hz

    class sim(LeggedRobotCfg.sim):#定义仿真环境的参数，包括时间步长、子步数、坐标轴设置以及物理引擎的相关参数等。
        dt = 0.001  # 1000 Hz
        substeps = 1
        up_axis = 1  # 0 is y, 1 is z

        class physx(LeggedRobotCfg.sim.physx):
            num_threads = 10
            solver_type = 1  # 0: pgs, 1: tgs
            num_position_iterations = 4
            num_velocity_iterations = 1 #速度迭代次数，影响物理引擎在每个时间步内解决速度约束的精度和稳定性。较高的值可能提高仿真的准确性，但也会增加计算负担。
            contact_offset = 0.01  # [m]
            rest_offset = 0.0   # [m]
            bounce_threshold_velocity = 0.1  # [m/s]
            max_depenetration_velocity = 1.0
            max_gpu_contact_pairs = 2**23  # 2**24 -> needed for 8000 envs and more
            default_buffer_size_multiplier = 5
            # 0: never, 1: last sub-step, 2: all sub-steps (default=2)
            contact_collection = 2

    class domain_rand:#定义领域随机化的参数，包括是否随机化摩擦系数和基座质量，以及推力随机化的相关参数等。
        randomize_friction = True
        friction_range = [0.1, 2.0]
        randomize_base_mass = True
        added_mass_range = [-0.1, 0.1]
        push_robots = True
        push_interval_s = 4
        max_push_vel_xy = 0.2
        max_push_ang_vel = 0.4
        # dynamic randomization
        action_delay = 0.5
        action_noise = 0.02

    class commands(LeggedRobotCfg.commands):#定义机器人需要跟踪的命令类型和相关参数，包括线速度、角速度和航向等命令的范围以及重新采样时间等。
        # Vers: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (in heading mode ang_vel_yaw is recomputed from heading error)
        num_commands = 4
        resampling_time = 8.  # time before command are changed[s]
        heading_command = True  # if true: compute ang vel command from heading error

        class ranges:
            lin_vel_x = [-0.2, 0.5]   # min max [m/s]
            lin_vel_y = [-0.2, 0.2]   # min max [m/s]
            ang_vel_yaw = [-0.2, 0.2] # min max [rad/s]
            heading = [-3.14, 3.14]

    class rewards:#定义奖励函数的参数，包括不同类型奖励的权重、目标高度、距离范围以及跟踪奖励的相关参数等。
        base_height_target = 0.88   #目标高度，机器人在行走过程中需要保持的基座高度。
        min_dist = 0.25     #距离范围，机器人在行走过程中需要保持的最小和最大距离，以确保其在合理的范围内移动。
        max_dist = 0.45
        # put some settings here for LLM parameter tuning
        target_joint_pos_scale = 0.35    # rad
        target_feet_height = 0.08        # m
        cycle_time = 0.64                # sec
        # if true negative total rewards are clipped at zero (avoids early termination problems)
        only_positive_rewards = True
        # tracking reward = exp(error*sigma)
        tracking_sigma = 8  # for exp(-error*sigma), smaller is better速度跟踪奖励
        max_contact_force = 600  # Forces above this value are penalized，最大接触力，超过该值的接触力将受到惩罚

        class scales:#定义奖励函数中不同类型奖励的权重，包括参考运动跟踪奖励、步态奖励、接触奖励、速度跟踪奖励、基座位置奖励以及能量奖励等。
            # reference motion tracking
            joint_pos = 1.0 #关节位置跟踪参考轨迹。
            feet_clearance = 0.8    #足部高度跟踪参考轨迹。
            feet_contact_number = 1.5   #足部接触数量奖励，鼓励机器人在行走过程中保持适当的足部接触。
            # gait，步态
            feet_air_time = 1.2
            foot_slip = -0.08
            feet_distance = 0.3
            knee_distance = 0.3
            # contact
            feet_contact_forces = -0.02 #接触力奖励，鼓励机器人在行走过程中保持适当的接触力，避免过大或过小的接触力。
            # vel tracking
            tracking_lin_vel = 2.0  #线速度跟踪奖励，鼓励机器人在行走过程中保持与目标线速度的一致性。
            tracking_ang_vel = 1.5  #角速度跟踪奖励，鼓励机器人在行走过程中保持与目标角速度的一致性。
            vel_mismatch_exp = 0.8  # lin_z; ang x,y
            low_speed = 0.3 #低速奖励，鼓励机器人在行走过程中保持较低的速度，以提高稳定性和安全性。
            track_vel_hard = 0.8    #速度跟踪奖励的权重，鼓励机器人在行走过程中保持与目标速度的一致性。
            # base pos
            default_joint_pos = 0.8 #默认关节位置奖励，鼓励机器人在行走过程中保持接近默认关节位置的姿态。
            orientation = 1.2   #基座姿态奖励，鼓励机器人在行走过程中保持正确的基座姿态。
            base_height = 0.5   #基座高度奖励，鼓励机器人在行走过程中保持接近目标高度的基座位置。
            base_acc = 0.3      #基座加速度奖励，鼓励机器人在行走过程中保持较低的基座加速度，以提高稳定性和舒适性。
            # energy
            action_smoothness = -0.001
            torques = -5e-6
            dof_vel = -2e-4
            dof_acc = -5e-8
            collision = -1.

    class normalization:#定义观察和动作的归一化参数，包括线速度、角速度、关节位置和速度、四元数以及高度测量等观察的缩放因子，以及观察和动作的裁剪范围等。
        class obs_scales:
            lin_vel = 2.
            ang_vel = 1.
            dof_pos = 1.
            dof_vel = 0.05
            quat = 1.
            height_measurements = 5.0
        clip_observations = 18.
        clip_actions = 18.


class H1CfgPPO(LeggedRobotCfgPPO):#定义PPO算法的相关参数，包括随机种子、运行器类名、策略网络的结构以及算法的超参数等。
    seed = 5
    runner_class_name = 'OnPolicyRunner'   # DWLOnPolicyRunner

    class policy:
        init_noise_std = 1.0
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [768, 256, 128]

    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01
        learning_rate = 3e-5
        num_learning_epochs = 2
        gamma = 0.994
        lam = 0.9
        num_mini_batches = 4

    class runner:#定义PPO算法的运行参数，包括策略网络的类名、算法的类名、每个环境的步骤数以及最大迭代次数等。
        policy_class_name = 'ActorCritic'
        algorithm_class_name = 'PPO'
        num_steps_per_env = 60  # per iteration
        max_iterations = 1501  # number of policy updates

        # logging
        save_interval = 100  # Please check for potential savings every `save_interval` iterations.
        experiment_name = 'H1_ppo'
        run_name = ''
        # Load and resume
        resume = False
        load_run = -1  # -1 = last run
        checkpoint = -1  # -1 = last saved model
        resume_path = None  # updated from load_run and chkpt





#===========================================第二段（5.14）===========================================


from humanoid.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


class H1Cfg(LeggedRobotCfg):
    """
    Configuration class for the H1 humanoid robot.
    """
    class env(LeggedRobotCfg.env):
        # change the observation dim
        frame_stack = 15#策略网络（actor）观测的堆叠帧数
        c_frame_stack = 3#critic网络观测的堆叠帧数，通常较少以减少计算负担
        num_single_obs = 41
        num_observations = int(frame_stack * num_single_obs)
        single_num_privileged_obs = 65
        num_privileged_obs = int(c_frame_stack * single_num_privileged_obs)
        num_actions = 10    # 10 DoF
        num_envs = 4096
        episode_length_s = 24     # episode length in seconds
        use_ref_actions = False   # speed up training by using reference actions是否在策略输出的动作上叠加参考轨迹。

    class safety:
        # safety factors
        pos_limit = 1.0
        vel_limit = 1.0
        torque_limit = 0.85

    class asset(LeggedRobotCfg.asset):#定义机器人模型的加载和物理属性，包括URDF文件、碰撞检测和自碰撞设置。
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/h1/urdf/h1.urdf'

        name = "h1"
        foot_name = "ankle"
        knee_name = "knee"

        terminate_after_contacts_on = ['pelvis']
        penalize_contacts_on = ["pelvis"]
        self_collisions = 0  # 1 to disable, 0 to enable...bitwise filter
        flip_visual_attachments = False
        replace_cylinder_with_capsule = False
        fix_base_link = False

    class terrain(LeggedRobotCfg.terrain):#定义环境中的地形类型和相关参数，包括地形的长度、宽度、行数和列数，以及不同类型地形的比例。
        mesh_type = 'plane'
        # mesh_type = 'trimesh'
        curriculum = False
        # rough terrain only:
        measure_heights = False
        static_friction = 0.6
        dynamic_friction = 0.6
        terrain_length = 8.
        terrain_width = 8.
        num_rows = 20  # number of terrain rows (levels)
        num_cols = 20  # number of terrain cols (types)
        max_init_terrain_level = 10  # starting curriculum state
        # plane; obstacles; uniform; slope_up; slope_down, stair_up, stair_down
        terrain_proportions = [0.2, 0.2, 0.4, 0.1, 0.1, 0, 0]
        restitution = 0.

    class noise:#定义环境中的噪声类型和相关参数，包括是否添加噪声以及不同类型噪声的比例。
        add_noise = True
        noise_level = 0.6    # scales other values

        class noise_scales:
            dof_pos = 0.05
            dof_vel = 0.5
            ang_vel = 0.1
            lin_vel = 0.05
            quat = 0.03
            height_measurements = 0.1

    class init_state(LeggedRobotCfg.init_state):#定义机器人的初始状态，包括位置、姿态和关节角度等参数。
        pos = [0.0, 0.0, 1.0]

        default_joint_angles = {  # = target angles [rad] when action = 0.0
            'left_hip_yaw_joint': 0.,
            'left_hip_roll_joint': 0.,
            'left_hip_pitch_joint': -0.4,
            'left_knee_joint': 0.8,
            'left_ankle_joint': -0.4,
            'right_hip_yaw_joint': 0.,
            'right_hip_roll_joint': 0.,
            'right_hip_pitch_joint': -0.4,
            'right_knee_joint': 0.8,
            'right_ankle_joint': -0.4,
        }

    class control(LeggedRobotCfg.control):#定义机器人的控制参数，包括PD控制器的刚度和阻尼参数、动作缩放因子以及控制更新的频率等。
        # PD Drive parameters:
        # stiffness = {'leg_roll': 200.0, 'leg_pitch': 350.0, 'leg_yaw': 200.0,
        #              'knee': 350.0, 'ankle': 40}
        # damping = {'leg_roll': 10, 'leg_pitch': 10, 'leg_yaw':
        #            10, 'knee': 10, 'ankle': 10}
        #机器人刚度和阻尼参数，定义了PD控制器的行为。刚度参数决定了机器人对关节位置误差的响应强度，而阻尼参数则影响机器人对关节速度的响应。
        stiffness = {'hip_yaw': 200,
                     'hip_roll': 200,
                     'hip_pitch': 200,
                     'knee': 300,
                     'ankle': 40,
                     }  # [N*m/rad]
        damping = {  'hip_yaw': 5,
                     'hip_roll': 5,
                     'hip_pitch': 5,
                     'knee': 6,
                     'ankle': 5,
                     }  # [N*m/rad]  # [N*m*s/rad]

        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.25  #动作缩放因子，定义了策略网络输出的动作值如何转换为实际的关节目标角度。具体来说，目标角度等于动作缩放因子乘以策略输出的动作值加上默认关节角度。
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 10  # 100hz

    class sim(LeggedRobotCfg.sim):#定义仿真环境的参数，包括时间步长、子步数、坐标轴设置以及物理引擎的相关参数等。
        dt = 0.001  # 1000 Hz
        substeps = 1
        up_axis = 1  # 0 is y, 1 is z

        class physx(LeggedRobotCfg.sim.physx):
            num_threads = 10
            solver_type = 1  # 0: pgs, 1: tgs
            num_position_iterations = 4
            num_velocity_iterations = 4 #速度迭代次数增加，稳定接触力收敛，减少振荡
            contact_offset = 0.01  # [m]
            rest_offset = 0.0   # [m]
            bounce_threshold_velocity = 0.1  # [m/s]
            max_depenetration_velocity = 1.0
            max_gpu_contact_pairs = 2**23  # 2**24 -> needed for 8000 envs and more
            default_buffer_size_multiplier = 5
            # 0: never, 1: last sub-step, 2: all sub-steps (default=2)
            contact_collection = 2

    class domain_rand:#定义领域随机化的参数，包括是否随机化摩擦系数和基座质量，以及推力随机化的相关参数等。
        randomize_friction = True
        friction_range = [0.1, 2.0]
        randomize_base_mass = True
        added_mass_range = [-5, 5]
        push_robots = True
        push_interval_s = 4
        max_push_vel_xy = 0.2
        max_push_ang_vel = 0.4
        # dynamic randomization
        action_delay = 0.5
        action_noise = 0.02

    class commands(LeggedRobotCfg.commands):#定义机器人需要跟踪的命令类型和相关参数，包括线速度、角速度和航向等命令的范围以及重新采样时间等。
        # Vers: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (in heading mode ang_vel_yaw is recomputed from heading error)
        num_commands = 4
        resampling_time = 8.  # time before command are changed[s]
        heading_command = True  # if true: compute ang vel command from heading error

        class ranges:
            lin_vel_x = [0.0, 0.6]   # min max [m/s]
            lin_vel_y = [-0.3, 0.3]   # min max [m/s]
            ang_vel_yaw = [-0.3, 0.3] # min max [rad/s]
            heading = [-3.14, 3.14]

    class rewards:#定义奖励函数的参数，包括不同类型奖励的权重、目标高度、距离范围以及跟踪奖励的相关参数等。
        base_height_target = 0.88#目标高度，机器人在行走过程中需要保持的基座高度。
        min_dist = 0.20     #距离范围，机器人在行走过程中需要保持的最小和最大距离，以确保其在合理的范围内移动。
        max_dist = 0.45
        # put some settings here for LLM parameter tuning
        #修改机器人的关节位置奖励、足部高度奖励、步态奖励、接触奖励、速度跟踪奖励以及基座位置奖励等不同类型奖励的权重，以调整机器人在行走过程中的行为和性能。
        target_joint_pos_scale = 0.17   # rad，目标关节位置缩放因子，奖励函数可能会根据机器人当前的关节位置与目标关节位置之间的差异来计算奖励，以鼓励机器人保持接近目标关节位置的姿态。
        target_feet_height = 0.06       # m，奖励函数可能会根据机器人的足部高度与目标高度之间的差异来计算奖励，以鼓励机器人保持适当的足部高度。
        cycle_time = 0.64                # sec，机器人完成一个完整的行走周期所需的时间，奖励函数可能会根据机器人的行走周期进行设计，以鼓励其保持稳定和高效的步态。
        # if true negative total rewards are clipped at zero (avoids early termination problems)
        only_positive_rewards = True
        # tracking reward = exp(error*sigma)
        tracking_sigma = 5  # for exp(-error*sigma), smaller is better速度跟踪奖励
        max_contact_force = 1000  # Forces above this value are penalized，超过该值的接触力将受到惩罚

        class scales:#定义奖励函数中不同类型奖励的权重，包括参考运动跟踪奖励、步态奖励、接触奖励、速度跟踪奖励、基座位置奖励以及能量奖励等。
            # reference motion tracking
            joint_pos = 1.6 #关节位置跟踪参考轨迹。
            feet_clearance = 1    #足部高度跟踪参考轨迹。
            feet_contact_number = 1.2   #足部接触数量奖励，鼓励机器人在行走过程中保持适当的足部接触。
            # gait，步态
            feet_air_time = 1.0#足部空中时间奖励，鼓励机器人在行走过程中保持适当的足部空中时间，以实现更自然的步态。
            foot_slip = -0.08   #足部滑移奖励，鼓励机器人在行走过程中保持足部与地面的良好接触，避免过度滑移。
            feet_distance = 0.2 #足部距离奖励，鼓励机器人在行走过程中保持适当的足部间距，以提高稳定性和步态质量。
            knee_distance = 0.3 #膝部距离奖励，鼓励机器人在行走过程中保持适当的膝部间距，以提高稳定性和步态质量。
            # contact
            feet_contact_forces = -0.05 #接触力惩罚，过大接触力惩罚权重，减少跺脚
            # vel tracking
            tracking_lin_vel = 1.0  #线速度跟踪奖励，鼓励机器人在行走过程中保持与目标线速度的一致性。
            tracking_ang_vel = 0.5  #角速度跟踪奖励，鼓励机器人在行走过程中保持与目标角速度的一致性。
            vel_mismatch_exp = 0.8  # lin_z; ang x,y
            low_speed = 0.3 #低速奖励，鼓励机器人在行走过程中保持较低的速度，以提高稳定性和安全性。
            track_vel_hard = 0.8    #速度跟踪奖励的权重，鼓励机器人在行走过程中保持与目标速度的一致性。
            # base pos
            default_joint_pos = 0.5 #默认关节位置奖励，鼓励机器人在行走过程中保持接近默认关节位置的姿态。
            orientation = 1.2   #基座姿态奖励，鼓励机器人在行走过程中保持正确的基座姿态。
            base_height = 0.5   #基座高度奖励，鼓励机器人在行走过程中保持接近目标高度的基座位置。
            base_acc = 0.3      #基座加速度奖励，鼓励机器人在行走过程中保持较低的基座加速度，以提高稳定性和舒适性。
            # energy
            action_smoothness = -0.002  #动作平滑性奖励，鼓励机器人在行走过程中保持动作的平滑性，避免突然的或不连续的动作。
            torques = -1e-5 #关节扭矩奖励，鼓励机器人在行走过程中保持较低的关节扭矩，以提高能效和减少机械负担。
            dof_vel = -5e-4 #关节速度奖励，鼓励机器人在行走过程中保持较低的关节速度，以提高能效和减少机械负担。
            dof_acc = -1e-7 #关节加速度奖励，鼓励机器人在行走过程中保持较低的关节加速度，以提高能效和减少机械负担。
            collision = -1. #碰撞奖励，鼓励机器人在行走过程中避免与环境或自身发生碰撞，以提高安全性和稳定性。

    class normalization:#定义观察和动作的归一化参数，包括线速度、角速度、关节位置和速度、四元数以及高度测量等观察的缩放因子，以及观察和动作的裁剪范围等。
        class obs_scales:
            lin_vel = 2.
            ang_vel = 1.
            dof_pos = 1.
            dof_vel = 0.05
            quat = 1.
            height_measurements = 5.0
        clip_observations = 18.
        clip_actions = 18.


class H1CfgPPO(LeggedRobotCfgPPO):#定义PPO算法的相关参数，包括随机种子、运行器类名、策略网络的结构以及算法的超参数等。
    seed = 5
    runner_class_name = 'OnPolicyRunner'   # DWLOnPolicyRunner

    class policy:
        init_noise_std = 1.0
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [768, 256, 128]

    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01
        learning_rate = 3e-5
        num_learning_epochs = 2
        gamma = 0.994
        lam = 0.9
        num_mini_batches = 4

    class runner:#定义PPO算法的运行参数，包括策略网络的类名、算法的类名、每个环境的步骤数以及最大迭代次数等。
        policy_class_name = 'ActorCritic'
        algorithm_class_name = 'PPO'
        num_steps_per_env = 60  # per iteration
        max_iterations = 1501  # number of policy updates

        # logging
        save_interval = 100  # Please check for potential savings every `save_interval` iterations.
        experiment_name = 'H1_ppo'
        run_name = ''
        # Load and resume
        resume = False
        load_run = -1  # -1 = last run
        checkpoint = -1  # -1 = last saved model
        resume_path = None  # updated from load_run and chkpt


