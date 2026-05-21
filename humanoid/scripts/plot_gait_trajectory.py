import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ============================================================
# 参数：完全复刻 compute_ref_state() 中的逻辑
# ============================================================
cycle_time = 0.64          # 步态周期 [s]
scale_1 = 0.17             # target_joint_pos_scale [rad]
scale_2 = 2 * scale_1      # 0.34 rad
ds_inner = 0.02            # smoothstep 内阈值
ds_outer = 0.12            # smoothstep 外阈值

# 默认关节角度 (来自 h1_config.py)
default = {
    'left_hip_pitch':  -0.4,
    'left_knee':         0.8,
    'left_ankle':       -0.4,
    'right_hip_pitch': -0.4,
    'right_knee':        0.8,
    'right_ankle':      -0.4,
}

# 时间轴 (两个周期，便于观察周期性)
t = np.linspace(0, 2 * cycle_time, 500)
phase = t / cycle_time
sin_pos = np.sin(2 * np.pi * phase)

# ---- smooth_gate ----
abs_sin = np.abs(sin_pos)
smooth_gate = np.clip((abs_sin - ds_inner) / (ds_outer - ds_inner), 0.0, 1.0)
smooth_gate = smooth_gate * smooth_gate * (3.0 - 2.0 * smooth_gate)  # smoothstep

# ---- 左腿参考轨迹 ----
sin_pos_l = sin_pos.copy()
sin_pos_l[sin_pos_l > 0] = 0          # 左脚支撑时 sin>0，摆动相轨迹归零
sin_pos_l = sin_pos_l * smooth_gate   # 在支撑相附近平滑衰减

ref_left_hip   = sin_pos_l * scale_1 + default['left_hip_pitch']
ref_left_knee  = -sin_pos_l * scale_2 + default['left_knee']
ref_left_ankle = np.clip(sin_pos_l * scale_1 * 0.3, 0, None) + default['left_ankle']

# ---- 右腿参考轨迹 ----
sin_pos_r = sin_pos.copy()
sin_pos_r[sin_pos_r < 0] = 0          # 右脚支撑时 sin<0，摆动相轨迹归零
sin_pos_r = sin_pos_r * smooth_gate

ref_right_hip   = -sin_pos_r * scale_1 + default['right_hip_pitch']
ref_right_knee  = sin_pos_r * scale_2 + default['right_knee']
ref_right_ankle = np.clip(-sin_pos_r * scale_1 * 0.3, 0, None) + default['right_ankle']

# ---- 支撑/摆动相掩码 ----
left_stance  = sin_pos >= 0
right_stance = sin_pos < 0
double_support = np.abs(sin_pos) < 0.1

# ============================================================
# 绘图
# ============================================================
fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

# ----- 图 1: 相位信号 + 支撑/摆动相 -----
ax = axes[0]
ax.plot(t, sin_pos, 'k', linewidth=1.5, label='sin(2π·phase)')
ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
ax.axhline(0.1, color='gray', linestyle=':', linewidth=0.6)
ax.axhline(-0.1, color='gray', linestyle=':', linewidth=0.6)

# 标注双支撑区域
for i in range(len(t) - 1):
    if double_support[i]:
        ax.axvspan(t[i], t[i+1], alpha=0.12, color='purple')

# 标注左右脚支撑区域 (填充)
for i in range(len(t) - 1):
    if left_stance[i] and not double_support[i]:
        ax.axvspan(t[i], t[i+1], alpha=0.05, color='blue')
    elif right_stance[i] and not double_support[i]:
        ax.axvspan(t[i], t[i+1], alpha=0.05, color='red')

ax.fill_between(t, -1.2, 1.2, where=left_stance & ~double_support,
                alpha=0.04, color='blue', label='_')
ax.fill_between(t, -1.2, 1.2, where=right_stance & ~double_support,
                alpha=0.04, color='red', label='_')

# 手动添加图例
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='blue', alpha=0.15, label='Left stance'),
    Patch(facecolor='red', alpha=0.15, label='Right stance'),
    Patch(facecolor='purple', alpha=0.25, label='Double support'),
]
ax.legend(handles=legend_elements + [plt.Line2D([0], [0], color='k', label='sin(2π·phase)')],
          loc='upper right', fontsize=8)
ax.set_ylabel('Phase signal', fontsize=11)
ax.set_ylim(-1.15, 1.15)
ax.set_title('H1 Gait Trajectory — CPG Reference Joint Positions (2 cycles, T=0.64s)', fontsize=14)
ax.grid(True, alpha=0.3)

# ----- 图 2: smooth_gate -----
ax = axes[1]
ax.plot(t, smooth_gate, 'darkgreen', linewidth=1.8, label='smooth_gate')
ax.plot(t, abs_sin, 'gray', linewidth=1, alpha=0.6, label='|sin(2π·phase)|')
ax.axhline(ds_inner, color='orange', linestyle=':', linewidth=0.8, label=f'ds_inner={ds_inner}')
ax.axhline(ds_outer, color='red', linestyle=':', linewidth=0.8, label=f'ds_outer={ds_outer}')
ax.legend(loc='upper right', fontsize=8)
ax.set_ylabel('Gate value', fontsize=11)
ax.set_ylim(-0.05, 1.15)
ax.grid(True, alpha=0.3)

# ----- 图 3: 左腿关节参考轨迹 -----
ax = axes[2]
ax.plot(t, ref_left_hip, 'b', linewidth=1.8, label='Left Hip Pitch')
ax.plot(t, ref_left_knee, 'r', linewidth=1.8, label='Left Knee')
ax.plot(t, ref_left_ankle, 'g', linewidth=1.8, label='Left Ankle')
# 默认值虚线
ax.axhline(default['left_hip_pitch'], color='b', linestyle='--', alpha=0.4, linewidth=0.8)
ax.axhline(default['left_knee'], color='r', linestyle='--', alpha=0.4, linewidth=0.8)
ax.axhline(default['left_ankle'], color='g', linestyle='--', alpha=0.4, linewidth=0.8)
ax.legend(loc='upper right', fontsize=9)
ax.set_ylabel('Joint angle [rad]', fontsize=11)
ax.set_title('Left Leg Reference Trajectory', fontsize=12)
ax.grid(True, alpha=0.3)

# ----- 图 4: 右腿关节参考轨迹 -----
ax = axes[3]
ax.plot(t, ref_right_hip, 'b', linewidth=1.8, label='Right Hip Pitch')
ax.plot(t, ref_right_knee, 'r', linewidth=1.8, label='Right Knee')
ax.plot(t, ref_right_ankle, 'g', linewidth=1.8, label='Right Ankle')
ax.axhline(default['right_hip_pitch'], color='b', linestyle='--', alpha=0.4, linewidth=0.8)
ax.axhline(default['right_knee'], color='r', linestyle='--', alpha=0.4, linewidth=0.8)
ax.axhline(default['right_ankle'], color='g', linestyle='--', alpha=0.4, linewidth=0.8)
ax.legend(loc='upper right', fontsize=9)
ax.set_ylabel('Joint angle [rad]', fontsize=11)
ax.set_xlabel('Time [s]', fontsize=12)
ax.set_title('Right Leg Reference Trajectory', fontsize=12)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/ljp/humanoid-gym-main/humanoid/scripts/gait_trajectory.png', dpi=150, bbox_inches='tight')
plt.close()
print("Trajectory plot saved to humanoid/scripts/gait_trajectory.png")
