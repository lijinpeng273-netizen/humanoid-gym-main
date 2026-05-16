#!/usr/bin/env python3
"""
H1 Humanoid Robot Auto-Tuner

自动调节奖励参数，解决机器人踮脚问题并优化行走步态。

用法:
  python auto_tune_h1.py --task h1_ppo --outer_loops 10 --eval_interval 200

工作流程:
  1. 修改 h1_config.py 中的初始参数（修复踮脚问题）
  2. 训练指定的迭代次数
  3. 读取 TensorBoard 日志分析奖励指标
  4. 基于规则自动调整奖励参数
  5. 重复 2-4 直到收敛或达到最大外循环次数
"""

import os
import sys
import re
import json
import time
import copy
import subprocess
import argparse
import shutil
from pathlib import Path
from datetime import datetime
from collections import defaultdict, deque

# ============================================================
# 配置文件管理
# ============================================================

H1_CONFIG_PATH = "humanoid/envs/custom/h1_config.py"
H1_ENV_PATH = "humanoid/envs/custom/h1_env.py"
STATE_PATH = "tune_state.json"
DEFAULT_STATE = {
    "outer_loop": 0,
    "max_outer_loops": 10,
    "eval_interval": 200,
    "total_train_iters": 0,

    # 当前参数
    "params": {
        "base_height_target": 0.88,
        "ankle_stiffness": 40,
        "ankle_damping": 2,
        "action_scale": 0.3,

        # reward scales
        "tracking_lin_vel": 2.0,
        "tracking_ang_vel": 1.5,
        "orientation": 1.2,
        "base_height": 0.5,
        "default_joint_pos": 0.8,
        "feet_air_time": 1.2,
        "feet_contact_number": 1.5,
        "feet_contact_forces": -0.02,
        "joint_pos": 1.0,
        "action_smoothness": -0.001,
    },

    # 各奖励指标的历史记录（每次 eval 记录一条）
    "metrics_history": [],
    # 当前最佳指标
    "best_metrics": None,

    # 调整记录
    "adjustments": [],
}


def load_state():
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, "r") as f:
            return json.load(f)
    return copy.deepcopy(DEFAULT_STATE)


def save_state(state):
    with open(STATE_PATH, "w") as f:
        json.dump(state, f, indent=2)


def parse_py_config(filepath):
    """
    解析 Python 配置文件，返回一个嵌套字典结构。
    只处理 class 定义和简单的赋值语句。
    """
    with open(filepath, "r") as f:
        content = f.read()
    return content


def set_config_value(content, class_path, attr, value):
    """
    在 Python 配置文件中修改一个值。
    class_path 是点分路径，如 "rewards.scales"。
    """
    # 构建正则表达式模式
    # 查找类似: attr = value 在对应的 class 定义中
    # 使用更精确的匹配
    classes = class_path.split(".")

    if len(classes) == 1:
        pattern = rf"^(\s*){attr}\s*=\s*[^#\n]*$"
        repl = rf"\1{attr} = {format_value(value)}"
        content = re.sub(pattern, repl, content, flags=re.MULTILINE)
    elif len(classes) == 2:
        # 在 class <classes[0]> 内部匹配
        # 找到 class 边界，然后在内部替换
        pattern = rf"(class\s+{classes[0]}[^:]+:\n(?:(?!class\s)[^\n]*\n)*?)(\s*){attr}\s*=\s*[^#\n]*$"
        # 这个模式不够鲁棒，用另一种方法
        lines = content.split("\n")
        in_class = False
        class_depth = 0
        new_lines = []
        for i, line in enumerate(lines):
            stripped = line.strip()
            # 检测 class 定义
            if stripped.startswith("class ") and stripped.endswith(":"):
                class_name = stripped.split(" ")[1].split("(")[0].split(":")[0]
                if class_name == classes[0]:
                    in_class = True
                    class_depth = 0
                elif in_class and not stripped.startswith("#"):
                    class_depth += 1
            if in_class:
                # 检查是否退出当前 class 作用域
                if class_depth > 0:
                    pass  # 子类缩进不匹配的情况复杂，简化处理

            if in_class and class_depth == 0:
                # 在当前类顶层匹配属性
                m = re.match(rf"^(\s*){attr}\s*=\s*.*$", line)
                if m:
                    indent = m.group(1)
                    line = f"{indent}{attr} = {format_value(value)}"

            # 检测退出
            if in_class and not stripped.startswith(" ") and not stripped.startswith("#") and stripped and i > 0:
                if stripped.startswith("class "):
                    in_class = stripped.split(" ")[1].split("(")[0].split(":")[0] == classes[0]
                else:
                    in_class = False

            new_lines.append(line)
        content = "\n".join(new_lines)
    else:
        # 三层路径：class A.class B: attr = value
        target_class1 = classes[0]
        target_class2 = classes[1]
        lines = content.split("\n")
        in_class1 = False
        in_class2 = False
        class1_indent = 0
        new_lines = []
        for i, line in enumerate(lines):
            stripped = line.strip()
            indent = len(line) - len(line.lstrip())

            # 跟踪 class 层级
            if stripped.startswith("class ") and stripped.endswith(":"):
                cn = stripped[len("class "):stripped.index("(") if "(" in stripped else stripped.index(":")].strip()
                if cn == target_class1:
                    in_class1 = True
                    class1_indent = indent
                    in_class2 = False
                elif in_class1 and cn == target_class2:
                    in_class2 = True
                else:
                    if in_class1 and indent <= class1_indent:
                        in_class1 = False
                        in_class2 = False
                    elif in_class2 and indent <= class1_indent + 4:
                        in_class2 = False

            if in_class2:
                m = re.match(rf"^(\s*){attr}\s*=\s*.*$", line)
                if m:
                    line = f"{m.group(1)}{attr} = {format_value(value)}"

            # 检测退出
            if in_class1 and not stripped.startswith(" ") and not stripped.startswith("#") and stripped:
                if stripped.startswith("class ") and stripped.endswith(":"):
                    cn = stripped[len("class "):stripped.index("(") if "(" in stripped else stripped.index(":")].strip()
                    if cn == target_class1:
                        pass  # still in class1
                    else:
                        in_class1 = False
                        in_class2 = False
                else:
                    in_class1 = False
                    in_class2 = False

            new_lines.append(line)
        content = "\n".join(new_lines)

    return content


def set_nested_value(lines, target_class, attr, value, start_idx=0):
    """在嵌套类中设置属性值。返回修改后的代码列表。"""
    # 查找目标 class 的位置
    in_class = False
    class_indent = 0
    paren_depth = 0

    for i in range(start_idx, min(len(lines), start_idx + 500)):
        line = lines[i]
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())

        if stripped.startswith("class ") and stripped.endswith(":") or stripped.endswith("):"):
            # Extract class name
            cn_match = re.match(r"class\s+(\w+)", stripped)
            if cn_match:
                cn = cn_match.group(1)
                if cn == target_class:
                    in_class = True
                    class_indent = indent
                    continue

        if in_class:
            if indent <= class_indent and stripped and not stripped.startswith("#") and not stripped.startswith("class "):
                # 离开了类作用域
                break
            if stripped.startswith("class "):
                break

            m = re.match(rf"^(\s*){attr}\s*=\s*.*$", line)
            if m:
                lines[i] = f"{m.group(1)}{attr} = {format_value(value)}"
                return True

    return False


def format_value(v):
    """将 Python 值格式化为代码字符串。"""
    if isinstance(v, bool):
        return "True" if v else "False"
    elif isinstance(v, float):
        if v == int(v) and abs(v) < 1e10:
            return f"{int(v)}"
        return f"{v}"
    elif isinstance(v, str):
        return f"'{v}'"
    elif isinstance(v, list) or isinstance(v, tuple):
        return "[" + ", ".join(format_value(x) for x in v) + "]"
    elif isinstance(v, dict):
        items = ", ".join(f"'{k}': {format_value(val)}" for k, val in v.items())
        return "{" + items + "}"
    elif v is None:
        return "None"
    return str(v)


def update_config_in_file(params):
    """
    更新 h1_config.py 中的参数。
    使用简单的行匹配替换。
    """
    path = H1_CONFIG_PATH
    with open(path, "r") as f:
        content = f.read()

    lines = content.split("\n")
    changes = []

    # base_height_target in class rewards
    if "base_height_target" in params:
        for i, line in enumerate(lines):
            m = re.match(r"^(\s*)base_height_target\s*=\s*(.*?)(#.*)?$", line)
            if m:
                old_val = m.group(2).strip()
                new_val = str(params["base_height_target"])
                if old_val != new_val:
                    lines[i] = f"{m.group(1)}base_height_target = {new_val}{m.group(3) or ''}"
                    changes.append(f"base_height_target: {old_val} -> {new_val}")
                break

    # ankle stiffness & damping in class control
    if "ankle_stiffness" in params or "ankle_damping" in params:
        # 找到 'ankle': XXX 模式
        for i, line in enumerate(lines):
            if re.search(r"'ankle':\s*\d+", line):
                if "ankle_stiffness" in params:
                    m = re.search(r"('ankle':\s*)(\d+)", line)
                    if m:
                        new_val = str(params["ankle_stiffness"])
                        if m.group(2) != new_val:
                            lines[i] = line[:m.start(2)] + new_val + line[m.end(2):]
                            changes.append(f"ankle_stiffness: {m.group(2)} -> {new_val}")
                if "ankle_damping" in params and i + 1 < len(lines):
                    # damping 通常在 stiffness 下一行
                    next_line = lines[i + 1]
                    m2 = re.search(r"('ankle':\s*)(\d+)", next_line)
                    if m2:
                        new_val2 = str(params["ankle_damping"])
                        if m2.group(2) != new_val2:
                            lines[i + 1] = next_line[:m2.start(2)] + new_val2 + next_line[m2.end(2):]
                            changes.append(f"ankle_damping: {m2.group(2)} -> {new_val2}")
                break

    # action_scale
    if "action_scale" in params:
        for i, line in enumerate(lines):
            m = re.match(r"^(\s*)action_scale\s*=\s*(.*?)(#.*)?$", line)
            if m:
                old_val = m.group(2).strip()
                new_val = str(params["action_scale"])
                if old_val != new_val:
                    lines[i] = f"{m.group(1)}action_scale = {new_val}{m.group(3) or ''}"
                    changes.append(f"action_scale: {old_val} -> {new_val}")
                break

    # reward scales in class scales
    scale_keys = {
        "tracking_lin_vel", "tracking_ang_vel", "orientation",
        "base_height", "default_joint_pos", "feet_air_time",
        "feet_contact_number", "feet_contact_forces", "joint_pos",
        "action_smoothness",
    }
    for key in scale_keys:
        if key not in params:
            continue
        in_scales = False
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("class scales"):
                in_scales = True
                continue
            if in_scales and (stripped.startswith("class ") or
                              (stripped and not stripped.startswith(" ") and not stripped.startswith("#"))):
                in_scales = False
            if in_scales:
                m = re.match(rf"^(\s*){key}\s*=\s*(.*?)(#.*)?$", line)
                if m:
                    old_val = m.group(2).strip()
                    new_val = str(params[key])
                    if old_val != new_val:
                        lines[i] = f"{m.group(1)}{key} = {new_val}{m.group(3) or ''}"
                        changes.append(f"rewards.scales.{key}: {old_val} -> {new_val}")
                    break

    # default_joint_angles for ankles
    if "ankle_default_angle" in params:
        for i, line in enumerate(lines):
            m = re.match(r"^(\s*)'left_ankle_joint':\s*(-?[\d.]+)", line)
            if m:
                old_val = m.group(2).strip()
                new_val = str(params["ankle_default_angle"])
                if old_val != new_val:
                    lines[i] = f"{m.group(1)}'left_ankle_joint': {new_val},"
                    changes.append(f"left_ankle_joint: {old_val} -> {new_val}")
                # right ankle on next few lines
                for j in range(i, min(i + 10, len(lines))):
                    m2 = re.match(r"^(\s*)'right_ankle_joint':\s*(-?[\d.]+)", lines[j])
                    if m2:
                        if m2.group(2).strip() != new_val:
                            lines[j] = f"{m2.group(1)}'right_ankle_joint': {new_val},"
                            changes.append(f"right_ankle_joint: {m2.group(2)} -> {new_val}")
                        break
                break

    content = "\n".join(lines)
    with open(path, "w") as f:
        f.write(content)

    return changes


def apply_env_modifications(state):
    """
    在 h1_env.py 中添加 ankle_plantarflexion 奖励函数（如果还没有的话）。
    同时修改 base_height 奖励的指数系数。
    """
    path = H1_ENV_PATH
    with open(path, "r") as f:
        content = f.read()

    changes = []

    # 1. 检查是否已存在 ankle_plantarflexion 奖励
    if "_reward_ankle_plantarflexion" not in content:
        # 在最后一个奖励函数后面添加
        new_func = '''
    def _reward_ankle_plantarflexion(self):
        """惩罚站立相的踝关节跖屈（负角度），直接抑制踮脚。"""
        stance_mask = self._get_gait_phase()
        ankle_angles = self.dof_pos[:, [4, 9]]  # left and right ankle
        plantarflexion = torch.clamp(-ankle_angles, min=0)
        return torch.sum(plantarflexion * stance_mask, dim=1)

'''
        # 找到文件末尾，在最后一个函数后面插入
        # 在 _reward_action_smoothness 后面
        insert_pos = content.rfind("    def _reward_action_smoothness")
        if insert_pos > 0:
            # 找到这个函数的结尾
            after = content[insert_pos:]
            # 找函数体结束（连续的末尾空白行前的最后一个缩进行）
            lines = after.split("\n")
            end_idx = len(lines)
            for i in range(len(lines) - 1, -1, -1):
                if lines[i].strip():
                    end_idx = i + 1
                    break
            func_end = insert_pos + sum(len(l) + 1 for l in lines[:end_idx])
            content = content[:func_end] + "\n" + new_func + content[func_end:]
            changes.append("添加 _reward_ankle_plantarflexion 奖励函数")

    # 2. 修改 base_height 的指数系数（降低锐度）
    old_exp = "torch.exp(-torch.abs(base_height - self.cfg.rewards.base_height_target) * 100)"
    new_exp = "torch.exp(-torch.abs(base_height - self.cfg.rewards.base_height_target) * 50)"
    if old_exp in content:
        content = content.replace(old_exp, new_exp)
        changes.append("base_height 奖励指数系数 100 -> 50（增加高度容差）")

    # 3. 修改参考轨迹中踝关节的站立相指令
    # 查找 compute_ref_state 中的踝关节赋值
    old_line1 = "self.ref_dof_pos[:, 4] = sin_pos_l * scale_1 + self.cfg.init_state.default_joint_angles['left_ankle_joint']"
    old_line2 = "self.ref_dof_pos[:, 9] = -sin_pos_r * scale_1 + self.cfg.init_state.default_joint_angles['right_ankle_joint']"

    new_line1 = "        self.ref_dof_pos[:, 4] = torch.clamp(sin_pos_l * scale_1 * 0.3, min=0) + self.cfg.init_state.default_joint_angles['left_ankle_joint']"
    new_line2 = "        self.ref_dof_pos[:, 9] = torch.clamp(-sin_pos_r * scale_1 * 0.3, min=0) + self.cfg.init_state.default_joint_angles['right_ankle_joint']"

    if old_line1 in content:
        content = content.replace(old_line1, new_line1)
        changes.append("限制 left ankle 参考轨迹站立相不为负")
    if old_line2 in content:
        content = content.replace(old_line2, new_line2)
        changes.append("限制 right ankle 参考轨迹站立相不为负")

    with open(path, "w") as f:
        f.write(content)

    return changes


def add_ankle_plantarflexion_scale(config_path):
    """在 h1_config.py 的 rewards.scales 中添加 ankle_plantarflexion 权重。"""
    with open(config_path, "r") as f:
        content = f.read()

    if "ankle_plantarflexion" in content:
        return ["ankle_plantarflexion 已存在"]

    changes = []
    lines = content.split("\n")
    in_scales = False
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("class scales"):
            in_scales = True
            continue
        if in_scales and (stripped.startswith("class ") or
                          (stripped and not stripped.startswith(" ") and not stripped.startswith("#"))):
            in_scales = False
        if in_scales:
            # 在 collision = -1. 之前或之后插入
            if "collision" in stripped:
                indent = line[:len(line) - len(line.lstrip())]
                lines.insert(i, f"{indent}ankle_plantarflexion = -2.0   # 惩罚踝关节跖屈（踮脚）")
                changes.append("添加 ankle_plantarflexion = -2.0 奖励权重")
                break

    content = "\n".join(lines)
    with open(config_path, "w") as f:
        f.write(content)
    return changes


# ============================================================
# TensorBoard 日志分析
# ============================================================

def parse_tfevent(filepath):
    """
    解析 TensorBoard events 文件，提取 scalar 数据。
    需要 tensorboard 库。
    返回 {tag: [(step, value), ...]}
    """
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print("错误: 需要 tensorboard 库。请运行: pip install tensorboard")
        # 使用回退方法
        return parse_tfevent_simple(filepath)

    try:
        ea = EventAccumulator(filepath)
        ea.Reload()
        result = {}
        for tag in ea.Tags().get("scalars", []):
            events = ea.Scalars(tag)
            result[tag] = [(e.step, e.value) for e in events]
        return result
    except Exception as e:
        print(f"解析事件文件失败 {filepath}: {e}")
        return {}


def parse_tfevent_simple(filepath):
    """
    不依赖 tensorboard 的简单解析器（通过 protobuf 直接解析）。
    """
    try:
        from tensorboard.compat.proto.event_pb2 import Event
    except ImportError:
        try:
            # 直接从 TensorFlow 导入
            from tensorflow.core.util.event_pb2 import Event
        except ImportError:
            print("无法解析 TF events (需要 tensorboard 或 tensorflow)")
            return {}

    result = {}
    try:
        with open(filepath, "rb") as f:
            data = f.read()

        pos = 0
        while pos < len(data):
            if pos + 12 > len(data):
                break
            # uint64 little-endian length
            header_len = int.from_bytes(data[pos:pos+8], 'little')
            pos += 8
            # uint64 crc (skip)
            pos += 8
            if pos + header_len > len(data):
                break
            event_data = data[pos:pos + header_len]
            pos += header_len
            # crc of data (skip)
            pos += 8

            try:
                event = Event()
                event.ParseFromString(event_data)
                if event.HasField("summary"):
                    for val in event.summary.value:
                        if val.HasField("simple_value"):
                            tag = val.tag
                            if tag not in result:
                                result[tag] = []
                            result[tag].append((event.step, val.simple_value))
            except Exception:
                pass
    except Exception as e:
        print(f"解析事件文件时出错: {e}")

    return result


def get_latest_log_dir(base_dir="logs/H1_ppo"):
    """找到最新的训练日志目录（排除 exported 和隐藏目录）。"""
    if not os.path.exists(base_dir):
        return None
    dirs = [d for d in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, d))
            and not d.startswith(".")
            and d != "exported"]
    if not dirs:
        return None
    # 按名称排序（包含日期时间前缀），最新的排在最后
    dirs.sort()
    return os.path.join(base_dir, dirs[-1])


def extract_metrics(log_dir):
    """
    从 TensorBoard 日志中提取关键指标。
    返回 {metric_name: (current_value, recent_values_list)}
    """
    if not log_dir:
        return {}

    event_files = [f for f in os.listdir(log_dir) if f.startswith("events.out.tfevents")]
    if not event_files:
        return {}

    all_metrics = {}
    for ef in event_files:
        data = parse_tfevent(os.path.join(log_dir, ef))
        for tag, values in data.items():
            if tag not in all_metrics:
                all_metrics[tag] = []
            all_metrics[tag].extend(values)

    # 整理指标
    metrics = {}
    for tag, values in all_metrics.items():
        if not values:
            continue
        values.sort(key=lambda x: x[0])  # 按 step 排序
        current = values[-1][1]
        recent_vals = [v for _, v in values[-min(10, len(values)):]]
        metrics[tag] = (current, recent_vals)

    return metrics


# ============================================================
# 步态健康评分与问题检测
# ============================================================

def compute_gait_score(metrics, params):
    """
    根据奖励指标计算机器人步态健康评分 (0-100)。
    分数越高表示步态越自然。
    """
    if not metrics:
        return 50.0, {"error": "无可用指标"}

    scores = {}
    reasons = {}

    # 提取当前的奖励值
    rew_tracking_lin = _get_metric(metrics, "Episode/rew_tracking_lin_vel") or 0
    rew_tracking_ang = _get_metric(metrics, "Episode/rew_tracking_ang_vel") or 0
    rew_orientation = _get_metric(metrics, "Episode/rew_orientation") or 0
    rew_base_height = _get_metric(metrics, "Episode/rew_base_height") or 0
    rew_feet_air = _get_metric(metrics, "Episode/rew_feet_air_time") or 0
    rew_joint_pos = _get_metric(metrics, "Episode/rew_joint_pos") or 0
    rew_contact_num = _get_metric(metrics, "Episode/rew_feet_contact_number") or 0
    rew_default_joint = _get_metric(metrics, "Episode/rew_default_joint_pos") or 0
    mean_reward = _get_metric(metrics, "Train/mean_reward") or 0
    episode_len = _get_metric(metrics, "Train/mean_episode_length") or 0
    rew_contact_force = _get_metric(metrics, "Episode/rew_feet_contact_forces") or 0

    # 计算每个指标的归一化得分

    # 速度跟踪 (权重 0.25)
    # tracking_lin_vel 最大约 = scale * dt ≈ 2.0 * 0.01 = 0.02 per step
    # 但 episode 平均后数值不同。使用标尺的相对值
    max_lin = params.get("tracking_lin_vel", 2.0) * 0.01 * 2400  # ~episode length
    lin_score = min(rew_tracking_lin / (max_lin + 1e-8), 1.0) if max_lin > 0 else 0.5
    scores["速度跟踪"] = lin_score * 25

    # 姿态稳定性 (权重 0.20)
    orientation_score = min(rew_orientation / 1.0, 1.0)
    scores["姿态稳定"] = orientation_score * 20

    # 基座高度 (权重 0.15)
    # base_height 最大约为 0.5 * 0.01 * 2400 = 12
    max_bh = abs(params.get("base_height", 0.5)) * 0.01 * 2400
    bh_score = min(rew_base_height / (max_bh + 1e-8), 1.0)
    scores["高度控制"] = bh_score * 15

    # 步态质量 (权重 0.25)
    air_score = min(rew_feet_air / 1.5, 1.0)
    contact_score = min((rew_contact_num + 0.3) / 1.3, 1.0)  # contact_num ∈ [-0.3, 1.0]
    gait_score = 0.6 * air_score + 0.4 * contact_score
    scores["步态质量"] = gait_score * 25

    # 关节自然度 (权重 0.15)
    jp_score = min(rew_joint_pos / 1.5, 1.0)
    dj_score = min(rew_default_joint / 1.0, 1.0)
    joint_score = 0.5 * jp_score + 0.5 * dj_score
    scores["关节自然度"] = joint_score * 15

    total = sum(scores.values())

    # 检测具体问题
    problems = []
    if lin_score < 0.3:
        problems.append("速度跟踪差")
    if orientation_score < 0.4:
        problems.append("姿态不稳定（可能踮脚导致）")
    if air_score < 0.3:
        problems.append("足部离地时间过短（步幅太小）")
    if bh_score > 0.85 and lin_score < 0.35:
        problems.append("⚠ 可能踮脚：高度保持好但移动差")
    if joint_score < 0.3:
        problems.append("关节位置偏差大")
    if rew_contact_force is not None and rew_contact_force < -0.5:
        problems.append("足部接触力过大")

    return total, {"scores": scores, "problems": problems, "total": total}


def _get_metric(metrics, name):
    """从 metrics 字典中获取当前值。"""
    if name in metrics:
        return metrics[name][0]
    return None


def detect_tiptoeing(metrics, params):
    """
    检测踮脚行为的启发式规则。
    返回 (is_tiptoeing_probability, reasons)
    """
    if not metrics:
        return False, []

    rew_base_h = _get_metric(metrics, "Episode/rew_base_height")
    rew_lin_vel = _get_metric(metrics, "Episode/rew_tracking_lin_vel")
    rew_orientation = _get_metric(metrics, "Episode/rew_orientation")
    rew_contact_force = _get_metric(metrics, "Episode/rew_feet_contact_forces")
    rew_feet_air = _get_metric(metrics, "Episode/rew_feet_air_time")
    rew_default_joint = _get_metric(metrics, "Episode/rew_default_joint_pos")

    reasons = []
    score = 0.0

    # 启发式规则

    # 规则 1: 高度好但移动差 = 站立但不走
    if rew_base_h is not None and rew_lin_vel is not None:
        max_bh = abs(params.get("base_height", 0.5)) * 0.01 * 2400
        bh_ratio = rew_base_h / (max_bh + 1e-8)
        max_lv = params.get("tracking_lin_vel", 2.0) * 0.01 * 2400
        lv_ratio = rew_lin_vel / (max_lv + 1e-8)
        if bh_ratio > 0.6 and lv_ratio < 0.3:
            score += 0.4
            reasons.append(f"高度好({bh_ratio:.2f})但移动差({lv_ratio:.2f})")

    # 规则 2: 姿态不稳 + 接触力异常
    if rew_orientation is not None and rew_orientation < 0.3:
        score += 0.15
        reasons.append(f"姿态不稳定({rew_orientation:.3f})")
    if rew_contact_force is not None and rew_contact_force < -0.3:
        score += 0.15
        reasons.append(f"足部接触力异常({rew_contact_force:.3f})")

    # 规则 3: 默认关节奖励高但步态差 = 僵直站立
    if rew_default_joint is not None and rew_feet_air is not None:
        if rew_default_joint > 0.5 and rew_feet_air < 0.3:
            score += 0.15
            reasons.append(f"关节僵直({rew_default_joint:.3f})但步幅小({rew_feet_air:.3f})")

    return score > 0.3, reasons


# ============================================================
# 参数自动调节引擎
# ============================================================

def adjust_parameters(state, metrics):
    """
    基于指标分析自动调整参数。
    返回调整列表。
    """
    params = state["params"]
    adjustments = []

    is_tiptoeing, tiptoe_reasons = detect_tiptoeing(metrics, params)
    gait_score, gait_info = compute_gait_score(metrics, params)
    problems = gait_info.get("problems", [])

    print(f"\n  [调参] 步态评分: {gait_score:.1f}/100")
    print(f"  [调参] 检测问题: {problems}")
    if is_tiptoeing:
        print(f"  [调参] 检测到踮脚! 原因: {tiptoe_reasons}")

    # --- 策略 1: 如果检测到踮脚 ---
    if is_tiptoeing:
        # 1a. 降低 base_height_target (降低重心，减少伸踝动机)
        if params.get("base_height_target", 0.88) > 0.78:
            old = params["base_height_target"]
            params["base_height_target"] = round(old - 0.02, 3)
            adjustments.append(f"降低 base_height_target: {old} -> {params['base_height_target']} (缓解踮脚)")

        # 1b. 增加踝关节惩罚
        # (这需要在 config 中添加 scale，通过后续的 apply 实现)

        # 1c. 增加踝关节刚度 (提高踝关节控制力)
        if params.get("ankle_stiffness", 40) < 200:
            old = params["ankle_stiffness"]
            params["ankle_stiffness"] = min(old + 30, 200)
            adjustments.append(f"增加 ankle_stiffness: {old} -> {params['ankle_stiffness']} (提高踝控制力)")

        if params.get("ankle_damping", 2) < 8:
            old = params["ankle_damping"]
            params["ankle_damping"] = min(old + 1, 8)
            adjustments.append(f"增加 ankle_damping: {old} -> {params['ankle_damping']}")

        # 1d. 提高 orientation 奖励权重 (鼓励稳定姿态)
        if params.get("orientation", 1.2) < 3.0:
            old = params["orientation"]
            params["orientation"] = round(old + 0.3, 2)
            adjustments.append(f"提高 orientation 权重: {old} -> {params['orientation']}")

        # 1e. 适当降低 action_scale (更精细的关节控制)
        if params.get("action_scale", 0.3) > 0.2:
            old = params["action_scale"]
            params["action_scale"] = round(old - 0.02, 3)
            adjustments.append(f"降低 action_scale: {old} -> {params['action_scale']} (更精细控制)")

    # --- 策略 2: 如果速度跟踪差 ---
    rew_lin = _get_metric(metrics, "Episode/rew_tracking_lin_vel")
    if rew_lin is not None:
        max_lin = params.get("tracking_lin_vel", 2.0) * 0.01 * 2400
        lin_ratio = rew_lin / (max_lin + 1e-8)
        if lin_ratio < 0.25 and "速度跟踪差" in problems:
            old = params.get("tracking_lin_vel", 2.0)
            params["tracking_lin_vel"] = round(old + 0.3, 2)
            adjustments.append(f"提高 tracking_lin_vel: {old} -> {params['tracking_lin_vel']}")

            # 同时提高 feet_air_time 鼓励大步幅
            old_air = params.get("feet_air_time", 1.2)
            params["feet_air_time"] = round(old_air + 0.2, 2)
            adjustments.append(f"提高 feet_air_time: {old_air} -> {params['feet_air_time']}")

    # --- 策略 3: 如果姿态不稳定 ---
    rew_orient = _get_metric(metrics, "Episode/rew_orientation")
    if rew_orient is not None and rew_orient < 0.2:
        old = params.get("default_joint_pos", 0.8)
        params["default_joint_pos"] = round(old + 0.2, 2)
        adjustments.append(f"提高 default_joint_pos: {old} -> {params['default_joint_pos']} (稳定姿态)")

    # --- 策略 4: 如果步态质量差（足部离地时间短） ---
    rew_air = _get_metric(metrics, "Episode/rew_feet_air_time")
    if rew_air is not None:
        max_air = params.get("feet_air_time", 1.2) * 0.01 * 2400
        air_ratio = rew_air / (max_air + 1e-8)
        if air_ratio < 0.3:
            old = params.get("feet_contact_number", 1.5)
            params["feet_contact_number"] = round(old + 0.3, 2)
            adjustments.append(f"提高 feet_contact_number: {old} -> {params['feet_contact_number']} (改善步态)")

    # --- 策略 5: 惩罚系数自适应 ---
    # 如果接触力过大，增加惩罚
    rew_contact = _get_metric(metrics, "Episode/rew_feet_contact_forces")
    if rew_contact is not None and rew_contact < -0.5:
        old = params.get("feet_contact_forces", -0.02)
        params["feet_contact_forces"] = round(old - 0.01, 4)
        adjustments.append(f"增加 feet_contact_forces 惩罚: {old} -> {params['feet_contact_forces']}")

    # --- 策略 6: 如果步态已经很好，微调 ---
    if gait_score > 75 and not is_tiptoeing:
        # 减小惩罚，让动作更自然
        if params.get("action_smoothness", -0.001) > -0.01:
            old = params["action_smoothness"]
            params["action_smoothness"] = round(old - 0.0005, 4)
            adjustments.append(f"微调 action_smoothness 惩罚: {old} -> {params['action_smoothness']}")

    return adjustments


# ============================================================
# 训练运行器
# ============================================================

def run_training(task, iters=200, resume=False):
    """
    运行训练子进程。
    返回 (成功与否, 日志目录)
    """
    log_dir = get_latest_log_dir()

    cmd = [
        sys.executable, "humanoid/scripts/train.py",
        f"--task={task}",
        "--headless",
    ]
    if iters:
        cmd.append(f"--max_iterations={iters}")

    if resume and log_dir:
        # 需要从最新 checkpoint 恢复
        cmd.append("--resume")
        # 从日志目录名提取 run_name
        run_name = os.path.basename(log_dir)
        cmd.append(f"--run_name={run_name}")

    print(f"\n{'='*60}")
    print(f"  启动训练: {' '.join(cmd)}")
    print(f"  迭代次数: {iters}")
    print(f"{'='*60}\n")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    try:
        result = subprocess.run(
            cmd,
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=False,
            env=env,
            timeout=72000,  # 20 hours max
        )
        success = result.returncode == 0
        if not success:
            print(f"训练退出码: {result.returncode}")
        return success
    except subprocess.TimeoutExpired:
        print("训练超时")
        return False
    except Exception as e:
        print(f"训练异常: {e}")
        return False


# ============================================================
# 主循环
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="H1 机器人自动调参")
    parser.add_argument("--task", default="h1_ppo", help="任务名称")
    parser.add_argument("--outer_loops", type=int, default=10, help="外循环次数")
    parser.add_argument("--eval_interval", type=int, default=200, help="每次评估的训练迭代数")
    parser.add_argument("--resume", action="store_true", help="从上次状态恢复")
    parser.add_argument("--init_only", action="store_true", help="只应用初始化修改，不训练")
    parser.add_argument("--analyze_only", action="store_true", help="只分析最新日志，不训练")
    args = parser.parse_args()

    if args.resume:
        state = load_state()
        print("从状态文件恢复: 第 {} 轮".format(state.get("outer_loop", 0)))
    else:
        state = copy.deepcopy(DEFAULT_STATE)
        state["max_outer_loops"] = args.outer_loops
        state["eval_interval"] = args.eval_interval
        print("初始化新调参状态")

    # 第一步: 应用初始环境修改
    print("\n[1/4] 应用环境代码修改...")
    env_changes = apply_env_modifications(state)
    for c in env_changes:
        print(f"  - {c}")

    # 添加 ankle_plantarflexion scale 到配置
    scale_changes = add_ankle_plantarflexion_scale(H1_CONFIG_PATH)
    for c in scale_changes:
        print(f"  - {c}")

    if args.init_only:
        print("\n初始修改完成。退出。")
        return

    # 应用初始参数修复
    print("\n[1b/4] 应用初始参数修复...")
    init_params = {
        "ankle_default_angle": 0.0,
        "base_height_target": state["params"]["base_height_target"],
        "ankle_stiffness": state["params"]["ankle_stiffness"],
        "ankle_damping": state["params"]["ankle_damping"],
        "action_scale": state["params"]["action_scale"],
    }
    config_changes = update_config_in_file(init_params)
    for c in config_changes:
        print(f"  - {c}")

    if args.analyze_only:
        # 只分析模式
        log_dir = get_latest_log_dir()
        if log_dir:
            print(f"\n分析日志: {log_dir}")
            metrics = extract_metrics(log_dir)
            if metrics:
                score, info = compute_gait_score(metrics, state["params"])
                is_tip, reasons = detect_tiptoeing(metrics, state["params"])
                print(f"\n步态评分: {score:.1f}/100")
                print(f"组件分解:")
                for k, v in info.get("scores", {}).items():
                    print(f"  {k}: {v:.1f}")
                if is_tip:
                    print(f"踮脚检测: 是 ({reasons})")
                else:
                    print("踮脚检测: 否")
                print(f"\n所有指标:")
                for k, (v, recent) in sorted(metrics.items()):
                    print(f"  {k}: {v:.4f} (recent: {[f'{x:.3f}' for x in recent[-3:]]})")
            else:
                print("未找到指标数据")
        else:
            print("未找到日志目录")
        return

    # 主调参循环
    print(f"\n[2/4] 开始训练和调参循环 (共 {state['max_outer_loops']} 轮)...")
    for loop in range(state["outer_loop"], state["max_outer_loops"]):
        state["outer_loop"] = loop
        print(f"\n{'#'*60}")
        print(f"  外循环 {loop + 1}/{state['max_outer_loops']}")
        print(f"  当前参数:")
        for k, v in sorted(state["params"].items()):
            print(f"    {k}: {v}")
        print(f"{'#'*60}")

        # 训练
        iters = state["eval_interval"]
        if loop == 0:
            iters = max(iters, 300)  # 首次训练更多

        success = run_training(args.task, iters=iters, resume=(loop > 0))
        if not success:
            print(f"训练在第 {loop+1} 轮失败。保存状态后退出。")
            save_state(state)
            sys.exit(1)

        state["total_train_iters"] += iters

        # 等待日志写入
        time.sleep(2)

        # 分析指标
        log_dir = get_latest_log_dir()
        if log_dir:
            print(f"\n[3/4] 分析训练日志: {log_dir}")
            metrics = extract_metrics(log_dir)

            if metrics:
                state["metrics_history"].append({
                    "loop": loop,
                    "train_iters": state["total_train_iters"],
                    "metrics": {k: v[0] for k, v in metrics.items()},
                })

                # 评分
                score, info = compute_gait_score(metrics, state["params"])
                tip, reasons = detect_tiptoeing(metrics, state["params"])
                print(f"  步态评分: {score:.1f}/100")
                if tip:
                    print(f"  踮脚检测: 是 ({reasons})")
                else:
                    print("  踮脚检测: 否")

                # 更新最佳记录
                if state["best_metrics"] is None or score > state["best_metrics"]["score"]:
                    state["best_metrics"] = {
                        "loop": loop,
                        "score": score,
                        "params": copy.deepcopy(state["params"]),
                        "metrics": {k: v[0] for k, v in metrics.items()},
                    }
                    print(f"  ★ 新的最佳步态评分! 保存最佳参数。")

                # 调参
                print(f"\n[4/4] 调整参数...")
                adjustments = adjust_parameters(state, metrics)
                if adjustments:
                    for adj in adjustments:
                        print(f"  → {adj}")

                    # 应用参数调整到配置文件
                    apply_params = {
                        "ankle_default_angle": 0.0,
                        "base_height_target": state["params"]["base_height_target"],
                        "ankle_stiffness": state["params"]["ankle_stiffness"],
                        "ankle_damping": state["params"]["ankle_damping"],
                        "action_scale": state["params"]["action_scale"],
                        "tracking_lin_vel": state["params"]["tracking_lin_vel"],
                        "tracking_ang_vel": state["params"]["tracking_ang_vel"],
                        "orientation": state["params"]["orientation"],
                        "base_height": state["params"]["base_height"],
                        "default_joint_pos": state["params"]["default_joint_pos"],
                        "feet_air_time": state["params"]["feet_air_time"],
                        "feet_contact_number": state["params"]["feet_contact_number"],
                        "feet_contact_forces": state["params"]["feet_contact_forces"],
                        "joint_pos": state["params"]["joint_pos"],
                        "action_smoothness": state["params"]["action_smoothness"],
                    }
                    config_changes = update_config_in_file(apply_params)
                    for c in config_changes:
                        print(f"  - {c}")

                    state["adjustments"].append({
                        "loop": loop,
                        "adjustments": adjustments,
                    })
                else:
                    print("  无需调整。所有指标正常。")

                # 打印关键指标
                print(f"\n  关键指标 summary:")
                key_tags = ["Train/mean_reward", "Train/mean_episode_length",
                            "Episode/rew_tracking_lin_vel", "Episode/rew_tracking_ang_vel",
                            "Episode/rew_orientation", "Episode/rew_base_height",
                            "Episode/rew_feet_air_time", "Episode/rew_feet_contact_number"]
                for tag in key_tags:
                    v = _get_metric(metrics, tag)
                    if v is not None:
                        print(f"    {tag}: {v:.4f}")
            else:
                print("  警告: 未能从日志中提取指标")
        else:
            print("  警告: 未找到日志目录")

        # 保存状态
        save_state(state)
        print(f"\n  状态已保存。")

    # 最终报告
    print(f"\n{'='*60}")
    print(f"  调参完成!")
    print(f"{'='*60}")
    if state["best_metrics"]:
        print(f"  最佳步态评分: {state['best_metrics']['score']:.1f}/100")
        print(f"  最佳参数:")
        for k, v in sorted(state["best_metrics"]["params"].items()):
            print(f"    {k}: {v}")
    print(f"  总训练迭代: {state['total_train_iters']}")
    print(f"  调参轮次: {state['outer_loop'] + 1}")


if __name__ == "__main__":
    main()
