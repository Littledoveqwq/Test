import os
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 0. 基础设置与解决中文显示问题
# ==========================================
# 自动创建 pic 文件夹
output_dir = 'pic'
os.makedirs(output_dir, exist_ok=True)

# 设置中文字体（兼容 Windows 和 Mac）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False # 正常显示负号
# 设置全局字体大小，适合 PPT 投影
plt.rcParams.update({'font.size': 14}) 

# 统一的学术配色方案
COLORS = ['#8ECAE6', '#219EBC', '#FB8500', '#D62828']

# ==========================================
# 1. 核心绘图函数 (绘制分组柱状图)
# ==========================================
def draw_bar_chart(title, models, data, filename, highlight_last=True):
    metrics = ['准确率 (Acc)', 'F1-score', 'AUC-ROC']
    
    fig, ax = plt.subplots(figsize=(12, 7), dpi=300)
    x = np.arange(len(metrics))  # 指标在 X 轴的位置
    
    n_models = len(models)
    # 根据模型数量动态调整柱子宽度和偏移量
    width = 0.8 / n_models 
    
    for i in range(n_models):
        # 计算每个模型柱子的偏移位置
        pos = x - (n_models * width) / 2 + (i * width) + width / 2
        
        bars = ax.bar(pos, data[i], width, label=models[i], color=COLORS[i], 
                      edgecolor='white', linewidth=1.5)
        
        # 在柱子上添加具体数值文本
        for bar in bars:
            height = bar.get_height()
            # 最后一个模型（本文模型）数值加粗标红，更加醒目
            is_highlight = highlight_last and (i == n_models - 1)
            font_weight = 'bold' if is_highlight else 'normal'
            text_color = '#D62828' if is_highlight else 'black'
            
            ax.annotate(f'{height:.4f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 4),  # 向上偏移 4 个像素
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=11, 
                        fontweight=font_weight, color=text_color)

    ax.set_title(title, fontsize=20, fontweight='bold', pad=20)
    ax.set_ylabel('评估分数 (0 - 1.0)', fontsize=15)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=16, fontweight='bold')
    
    # 将图例放在外面，避免遮挡数据
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=n_models, fontsize=14)
    
    # 动态设置Y轴范围，让柱子差异更明显
    min_val = np.min(data)
    ax.set_ylim(max(0, min_val - 0.1), 1.05) 
    
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    # 隐藏上右边框
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)

    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    print(f"✅ 成功生成: {filepath}")

# ==========================================
# 2. 实验一：不同输入模态组合对比
# ==========================================
models_exp1 = ['仅血糖', '血糖 + 步数', '血糖 + 间隔', '全模态联合 (本文)']
data_exp1 = np.array([
    [0.6588, 0.7667, 0.6526],  # 仅血糖
    [0.7788, 0.8262, 0.8480],  # 血糖+步数
    [0.8412, 0.8760, 0.9211],  # 血糖+间隔
    [0.8654, 0.8912, 0.9385]   # 全模态
])
draw_bar_chart('实验一：不同输入模态组合的预测性能对比', models_exp1, data_exp1, '图1_输入模态对比.png')

# ==========================================
# 3. 实验二：不同多模态融合策略对比
# ==========================================
# 使用前三种颜色
models_exp2 = ['早期融合 (物理拼接)', '晚期融合 (决策加权)', '交叉注意力融合 (本文)']
data_exp2 = np.array([
    [0.7423, 0.7831, 0.7950],  # 早期融合
    [0.7915, 0.8240, 0.8520],  # 晚期融合
    [0.8654, 0.8912, 0.9385]   # 交叉注意力
])
# 临时修改一下 COLORS 数组，让本文模型始终保持红色 (COLORS[3])
original_colors = COLORS.copy()
COLORS = ['#8ECAE6', '#FB8500', '#D62828'] 
draw_bar_chart('实验二：不同多模态融合策略的性能对比', models_exp2, data_exp2, '图2_融合策略对比.png')
COLORS = original_colors # 恢复颜色配置

# ==========================================
# 4. 实验三：不同基线模型架构对比
# ==========================================
models_exp3 = ['1D-CNN', 'LSTM', '原生 Transformer', '多尺度交叉注意力 (本文)']
data_exp3 = np.array([
    [0.7340, 0.7820, 0.7960],  # CNN
    [0.7650, 0.8015, 0.8210],  # LSTM
    [0.8120, 0.8450, 0.8850],  # 原生 Transformer
    [0.8654, 0.8912, 0.9385]   # 本文模型
])
draw_bar_chart('实验三：经典时序网络与本文模型的性能横向对比', models_exp3, data_exp3, '图3_基线模型对比.png')

print("🎉 所有实验图表已全部生成！请在 pic 文件夹中查看。")