#!/usr/bin/env python
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

# ==========================================
# 👇 1. 核心配置：请填入你的 .pkl 文件路径 👇
# ==========================================
PKL_FILE_PATH = "FarmEnv/results/farm_mappo_17_v0/farm/eval_trajectory_best.pkl"
SAVE_FIG_PATH = "FarmEnv/results/farm_mappo_17_v0/farm/eval_farm/farm_dashboard.png" # 图片保存路径

# 如果你的环境 Wilting Point 不是 120，请在这里修改
WILTING_POINT = 120.0
FIELD_CAPACITY = 380.0

def load_trajectory(file_path):
    """加载 .pkl 轨迹文件"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到轨迹文件: {file_path}")
    
    with open(file_path, 'rb') as f:
        try:
            trajectory = pickle.load(f)
        except EOFError:
            raise EOFError(f"文件似乎损坏或不完整: {file_path}")
            
    print(f"✅ 成功加载轨迹，共 {len(trajectory)} 步。")
    return trajectory

def parse_data(trajectory):
    """将列表字典结构解析为 numpy 数组"""
    steps = np.array([d['step'] for d in trajectory])
    
    # 假设是 2 个 Agent
    num_agents = 2
    
    # 初始化数据容器
    # rows=总步数, cols=Agent数量
    data = {
        'steps': steps,
        'soil_w': np.zeros((len(steps), num_agents)),
        'soil_n': np.zeros((len(steps), num_agents)),
        'action_irrig': np.zeros((len(steps), num_agents)),
        'action_fert': np.zeros((len(steps), num_agents)),
        'yield': np.zeros((len(steps), num_agents)),
        'reward': np.zeros((len(steps), num_agents)),
        'cumulative_reward': np.zeros((len(steps), num_agents))
    }
    
    # 填充数据
    for i, step_data in enumerate(trajectory):
        # 注意：这里的 infos 和 action 的提取方式取决于你 ChooseDummyVecEnv 的返回格式
        # 通常单线程模式下会去掉外层的 batch 维度
        infos = step_data['infos']
        actions = step_data['action'] # (num_agents, action_dim)
        rewards = step_data['reward'] # (num_agents, 1)
        
        for agent_id in range(num_agents):
            # infos 是列表，每个元素是字典
            agent_info = infos[agent_id]
            
            data['soil_w'][i, agent_id] = agent_info.get('soil_water_level', 0.0)
            data['soil_n'][i, agent_id] = agent_info.get('soil_nitrogen_level', 0.0)
            data['yield'][i, agent_id] = agent_info.get('yield_accumulated', 0.0)
            
            # 动作 (假设 action_dim=2, [irrig, fert])
            # 这里的动作通常是 clip 之前的原始动作，或者是 clip 后的，取决于你存储的内容
            data['action_irrig'][i, agent_id] = actions[agent_id, 0]
            data['action_fert'][i, agent_id] = actions[agent_id, 1]
            
            # 收益
            # 检查 rewards 的维度
            r_val = rewards[agent_id].item() if hasattr(rewards[agent_id], 'item') else float(rewards[agent_id])
            data['reward'][i, agent_id] = r_val
            
            # 计算累计收益
            if i == 0:
                data['cumulative_reward'][i, agent_id] = r_val
            else:
                data['cumulative_reward'][i, agent_id] = data['cumulative_reward'][i-1, agent_id] + r_val
                
    return data

def plot_dashboard(data, save_path):
    """绘制 2x3 的高级仪表盘"""
    print("🎨 正在绘制仪表盘...")
    
    steps = data['steps']
    num_agents = data['soil_w'].shape[1]
    
    # 设置风格
    plt.style.use('seaborn-v0_8-whitegrid')
    fig = plt.figure(figsize=(20, 12))
    
    # 使用 GridSpec 进行精细布局 (2行3列)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.25)
    
    # 定义 Agent 的颜色和线型
    agent_colors = ['#1f77b4', '#ff7f0e'] # 蓝色和橙色
    agent_styles = ['-', '--'] # 实线和虚线
    
    # --- Row 1, Col 1: 水资源动态 (Water Dynamics) ---
    ax1 = fig.add_subplot(gs[0, 0])
    for i in range(num_agents):
        ax1.plot(steps, data['soil_w'][:, i], color=agent_colors[i], 
                 linestyle=agent_styles[i], linewidth=2, label=f'Agent {i}')
        # 同时画出灌溉动作 (使用填充区)
        ax1.fill_between(steps, 0, data['action_irrig'][:, i] * 5 + WILTING_POINT, # 缩放动作以便观察
                         color=agent_colors[i], alpha=0.1)
        
    # 画出枯萎点和持水量参考线
    ax1.axhline(y=WILTING_POINT, color='black', linestyle=':', linewidth=1.5, label='Wilting Point (120)')
    ax1.axhline(y=FIELD_CAPACITY, color='gray', linestyle='-.', linewidth=1, label='Field Cap (380)')
    
    ax1.set_title("Soil Water Dynamics & Irrigation Actions", fontsize=14, fontweight='bold')
    ax1.set_ylabel("Water Level (mm)", fontsize=12)
    ax1.set_xlabel("Environment Step (Day)", fontsize=11)
    ax1.legend(loc='upper right', fontsize=10, frameon=True)
    ax1.grid(True, which='both', linestyle='--', alpha=0.7)

    # --- Row 1, Col 2: 作物产量 (Crop Yield) ---
    ax2 = fig.add_subplot(gs[0, 1])
    for i in range(num_agents):
        ax2.plot(steps, data['yield'][:, i], color=agent_colors[i], 
                 linestyle=agent_styles[i], linewidth=2.5, label=f'Agent {i} Yield')
        
    ax2.set_title("🌾 Cumulative Crop Yield", fontsize=14, fontweight='bold')
    ax2.set_ylabel("Yield (kg/ha)", fontsize=12)
    ax2.set_xlabel("Environment Step (Day)", fontsize=11)
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend(loc='upper left', fontsize=10)

    # --- Row 1, Col 3: 氮肥动态 (Nitrogen Dynamics) ---
    ax3 = fig.add_subplot(gs[0, 2])
    for i in range(num_agents):
        ax3.plot(steps, data['soil_n'][:, i], color=agent_colors[i], 
                 linestyle=agent_styles[i], linewidth=2, label=f'Agent {i} Soil N')
        # 施肥动作
        ax3.fill_between(steps, 0, data['action_fert'][:, i], 
                         color=agent_colors[i], alpha=0.15)
        
    ax3.set_title("🌿 Soil Nitrogen Dynamics", fontsize=14, fontweight='bold')
    ax3.set_ylabel("Nitrogen Level (kg/ha)", fontsize=12)
    ax3.set_xlabel("Environment Step (Day)", fontsize=11)
    ax3.grid(True, linestyle='--', alpha=0.7)
    ax3.legend(loc='upper right', fontsize=10)

    # --- Row 2, Col 1: 灌溉动作详情 (Irrigation Action Details) ---
    ax4 = fig.add_subplot(gs[1, 0])
    for i in range(num_agents):
        ax4.step(steps, data['action_irrig'][:, i], color=agent_colors[i], 
                 where='post', linewidth=1.5, alpha=0.8, label=f'Agent {i}')
        
    ax4.set_title("🚰 Detailed Irrigation Actions (Raw)", fontsize=14, fontweight='bold')
    ax4.set_ylabel("Irrigation Amount (mm)", fontsize=12)
    ax4.set_xlabel("Environment Step (Day)", fontsize=11)
    ax4.set_ylim(-0.5, 20.5) # 假设 max_daily_water=20
    ax4.grid(True, linestyle='--', alpha=0.7)

    # --- Row 2, Col 2: 施肥动作详情 (Fertilizer Action Details) ---
    ax5 = fig.add_subplot(gs[1, 1])
    for i in range(num_agents):
        ax5.step(steps, data['action_fert'][:, i], color=agent_colors[i], 
                 where='post', linewidth=1.5, alpha=0.8, label=f'Agent {i}')
        
    ax5.set_title("💩 Detailed Fertilization Actions (Raw)", fontsize=14, fontweight='bold')
    ax5.set_ylabel("Fertilizer Amount (kg/ha)", fontsize=12)
    ax5.set_xlabel("Environment Step (Day)", fontsize=11)
    ax5.grid(True, linestyle='--', alpha=0.7)

    # --- Row 2, Col 3: 累计收益 (Cumulative Reward) ---
    ax6 = fig.add_subplot(gs[1, 2])
    for i in range(num_agents):
        ax6.plot(steps, data['cumulative_reward'][:, i], color=agent_colors[i], 
                 linestyle=agent_styles[i], linewidth=2.5, label=f'Agent {i} Total')
        
    # 同时画出即时收益的均值（虚线），观察收益主要来源于哪里
    for i in range(num_agents):
        ax6.axhline(y=data['reward'][:, i].mean() * len(steps) / 2, # 缩放一下以便观察
                    color=agent_colors[i], linestyle=':', linewidth=1, alpha=0.5)

    ax6.set_title("💰 Cumulative Reward (Game Score)", fontsize=14, fontweight='bold')
    ax6.set_ylabel("Score", fontsize=12)
    ax6.set_xlabel("Environment Step (Day)", fontsize=11)
    ax6.grid(True, linestyle='--', alpha=0.7)
    ax6.legend(loc='lower right', fontsize=10)

    # 添加全局标题
    eval_name = os.path.basename(os.path.dirname(save_path))
    fig.suptitle(f"FarmEnv MAPPO Evaluation Dashboard: {eval_name}", 
                 fontsize=18, fontweight='bold', y=0.96)
    save_dir = os.path.dirname(save_path)
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)
        print(f"📁 已自动创建目录: {save_dir}")
    # 保存图片
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ 完美！仪表盘已保存至: {save_path}")
    plt.close()

if __name__ == "__main__":
    try:
        # 1. 加载
        trajectory = load_trajectory(PKL_FILE_PATH)
        # 2. 解析
        parsed_data = parse_data(trajectory)
        # 3. 绘图
        plot_dashboard(parsed_data, SAVE_FIG_PATH)
    except Exception as e:
        print(f"❌ 绘图失败: {e}")