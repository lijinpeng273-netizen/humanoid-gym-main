

5.14   前段步态过慢，后段步态较快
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

