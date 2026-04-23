import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ==============================
# 配置参数
# ==============================
np.random.seed(42)

# 输出路径
output_dir = "participants_record"
os.makedirs(output_dir, exist_ok=True)

# 参与者数量
n_healthy = 323
n_t2dm = 573
total_participants = n_healthy + n_t2dm

# 监测天数
days = 10

# 时间粒度：CGM 每5分钟一条 → 288条/天
cgm_freq_minutes = 5
steps_freq_minutes = 10  # 活动数据每10分钟采样一次（模拟设备记录）

# ==============================
# 辅助函数：生成单个参与者的时序数据
# ==============================
def generate_participant_data(participant_id, group):
    start_date = datetime(2023, 1, 1)
    end_date = start_date + timedelta(days=days)
    
    # 生成CGM时间戳（每5分钟）
    cgm_timestamps = pd.date_range(start=start_date, end=end_date - timedelta(minutes=5), freq=f'{cgm_freq_minutes}min')
    
    # 生成基础血糖曲线（带昼夜节律 + 餐后峰值）
    n_points = len(cgm_timestamps)
    time_in_day = np.array([ts.hour + ts.minute / 60.0 for ts in cgm_timestamps])
    
    # 【修改1：增加个体基线差异】每个参与者有随机的基线偏移
    individual_baseline_offset = np.random.normal(0, 8)  # 随机偏移±8
    if group == "Healthy":
        # 基础血糖：增加波动幅度，且个体差异更大
        base_glucose = (90 + individual_baseline_offset) + 15 * np.sin((time_in_day - 6) * np.pi / 12)  
        post_meal_spike_prob = np.random.uniform(0.2, 0.4)  # 餐后峰值概率随机
        max_spike = np.random.uniform(20, 40)  # 峰值幅度随机
        noise_std = np.random.uniform(6, 10)  # 噪声增大且随机
    else:  # T2DM
        # 基础血糖：降低基线差，让部分T2DM患者血糖接近健康人
        base_glucose = (110 + individual_baseline_offset) + 25 * np.sin((time_in_day - 6) * np.pi / 12)  
        post_meal_spike_prob = np.random.uniform(0.3, 0.5)  # 餐后峰值概率随机
        max_spike = np.random.uniform(40, 70)  # 峰值幅度随机
        noise_std = np.random.uniform(10, 15)  # 噪声增大且随机

    # 【修改2：餐后峰值时间随机化】不是固定8/13/19点，而是±1小时随机
    meal_times = [np.random.uniform(7,9), np.random.uniform(12,14), np.random.uniform(18,20)]
    glucose = base_glucose.copy()
    
    for i, t in enumerate(time_in_day):
        for mt in meal_times:
            if abs(t - mt) < 2.5:  # 餐后峰值窗口扩大到2.5小时
                if np.random.rand() < post_meal_spike_prob:
                    decay = max(0, 1 - abs(t - mt) / 2.5)
                    spike = np.random.uniform(0, max_spike) * decay
                    glucose[i] += spike

    # 【修改3：增加随机异常值】模拟设备误差/生理异常（1%概率）
    anomaly_idx = np.random.choice(n_points, size=int(n_points*0.01), replace=False)
    glucose[anomaly_idx] += np.random.uniform(-20, 30, size=len(anomaly_idx))
    
    # 添加噪声（更大的随机噪声）
    glucose += np.random.normal(0, noise_std, size=n_points)
    glucose = np.clip(glucose, 50, 400)  # 合理范围

    # 【修改4：引入数据缺失】模拟CGM设备掉线（5%的数据点为NaN）
    missing_idx = np.random.choice(n_points, size=int(n_points*0.05), replace=False)
    glucose[missing_idx] = np.nan

    # 创建CGM DataFrame
    cgm_df = pd.DataFrame({
        'Timestamp': cgm_timestamps,
        'Glucose': np.round(glucose, 1)
    })

    # 生成步行活动数据（【修改5：降低活动数据的区分度】）
    walking_records = []
    current_time = start_date

    while current_time < end_date:
        # 健康组和T2DM组的步行概率差异减小
        walk_prob = np.random.uniform(0.5, 0.7) if group == "Healthy" else np.random.uniform(0.4, 0.6)
        if np.random.rand() < walk_prob:
            # 步行持续时间差异减小
            duration_minutes = int(np.random.exponential(18 if group == "Healthy" else 12))
            duration_minutes = max(5, min(duration_minutes, 60))  

            # 步频差异减小，且增加随机波动
            steps_per_min = np.random.normal(90 if group == "Healthy" else 70, 25)
            steps_per_min = max(30, steps_per_min)

            total_steps = int(steps_per_min * duration_minutes)
            walking_records.append({
                'Timestamp': current_time,
                'Steps': total_steps,
                'Interval': duration_minutes * 60  
            })
            # 间隔时间随机化，减小组间差异
            current_time += timedelta(minutes=duration_minutes + np.random.randint(20, 200))
        else:
            current_time += timedelta(minutes=np.random.randint(50, 250))

    if walking_records:
        walk_df = pd.DataFrame(walking_records)
        full_df = cgm_df.copy()
        full_df['Steps'] = 0
        full_df['Interval'] = 0

        # 【修改6：步行数据对齐误差增大】模拟设备时间不同步
        for _, rec in walk_df.iterrows():
            ts = rec['Timestamp'] + timedelta(minutes=np.random.randint(-10, 10))  # 时间偏移±10分钟
            idx = (full_df['Timestamp'] - ts).abs().idxmin()
            if abs(full_df.loc[idx, 'Timestamp'] - ts) < timedelta(minutes=8):  # 误差窗口扩大
                full_df.at[idx, 'Steps'] = rec['Steps']
                full_df.at[idx, 'Interval'] = rec['Interval']
    else:
        full_df = cgm_df.copy()
        full_df['Steps'] = 0
        full_df['Interval'] = 0

    # 【修复：适配新版pandas的缺失值填充方法】
    # 替换原有的 fillna(method='ffill') 为 ffill()/bfill() 链式调用
    full_df['Glucose'] = full_df['Glucose'].ffill().bfill()
    
    # 确保列顺序
    full_df = full_df[['Timestamp', 'Glucose', 'Steps', 'Interval']].copy()
    return full_df

# ==============================
# 生成所有参与者数据
# ==============================
participants = []
records_dir = output_dir

for i in range(n_healthy):
    pid = f"H{i+1:04d}"
    group = "Healthy"
    df = generate_participant_data(pid, group)
    df.to_csv(os.path.join(records_dir, f"{pid}.csv"), index=False)
    participants.append({'participant_id': pid, 'group': group})

for i in range(n_t2dm):
    pid = f"D{i+1:04d}"
    group = "T2DM"
    df = generate_participant_data(pid, group)
    df.to_csv(os.path.join(records_dir, f"{pid}.csv"), index=False)
    participants.append({'participant_id': pid, 'group': group})

# 保存主元数据文件
participants_df = pd.DataFrame(participants)
participants_df.to_csv("participants.csv", index=False)

print(f"✅ 生成完成！")
print(f"   - Healthy: {n_healthy} 人")
print(f"   - T2DM: {n_t2dm} 人")
print(f"   - 主文件: participants.csv")
print(f"   - 记录文件夹: {records_dir}/ (共 {total_participants} 个CSV)")