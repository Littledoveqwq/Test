import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

# ==============================
# 1. 配置
# ==============================
DATA_ROOT = "."
RECORD_DIR = os.path.join(DATA_ROOT, "participants_record")
META_FILE = os.path.join(DATA_ROOT, "participants.csv")

SEQ_LEN = 80
BATCH_SIZE = 64
EPOCHS = 100
LR = 5e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

# ==============================
# 2. 核心修正：按病人 ID 划分数据 (杜绝泄露)
# ==============================
def load_dataset_by_patient(meta_file, record_dir, seq_len=80, step=20):
    meta_df = pd.read_csv(meta_file)
    
    # 获取唯一的病人 ID 列表及标签
    pids = meta_df['participant_id'].values
    labels = (meta_df['group'] == 'T2DM').astype(int).values
    
    # 先按人头划分：80% 训练，20% 验证
    tr_id, va_id = train_test_split(pids, test_size=0.2, stratify=labels, random_state=42)
    tr_id_set = set(tr_id)

    X_tr_g, X_tr_i, y_tr = [], [], []
    X_va_g, X_va_i, y_va = [], [], []

    print("正在按病人 ID 划分并加载 血糖+间隔 数据...")
    for _, row in meta_df.iterrows():
        pid = row['participant_id']
        label = 1 if row['group'] == 'T2DM' else 0
        path = os.path.join(record_dir, f"{pid}.csv")
        if not os.path.exists(path): continue

        df = pd.read_csv(path)
        # 检查必要的列
        if not all(c in df.columns for c in ['Glucose', 'Interval']): continue

        # Z-score 归一化
        def norm(x): return (x - np.mean(x)) / (np.std(x) + 1e-8)
        g = norm(df['Glucose'].values.astype(np.float32))
        iv = norm(df['Interval'].values.astype(np.float32))

        # 滑动窗口采样
        for i in range(0, len(g) - seq_len, step):
            if pid in tr_id_set:
                X_tr_g.append(g[i:i+seq_len])
                X_tr_i.append(iv[i:i+seq_len])
                y_tr.append(label)
            else:
                X_va_g.append(g[i:i+seq_len])
                X_va_i.append(iv[i:i+seq_len])
                y_va.append(label)

    return (np.stack(X_tr_g), np.stack(X_tr_i), np.array(y_tr)), \
           (np.stack(X_va_g), np.stack(X_va_i), np.array(y_va))


# ==============================
# 3. 模型定义（Glucose-Interval Cross-Attention）
# ==============================
class CrossAttention(nn.Module):
    def __init__(self, d_model, heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, heads, batch_first=True)
        self.ln = nn.LayerNorm(d_model)

    def forward(self, q, k, v):
        out, _ = self.attn(q, k, v)
        return self.ln(q + out)


class GlucoseIntervalTransformer(nn.Module):
    def __init__(self, seq_len, d_model=32):
        super().__init__()

        self.embed_g = nn.Linear(1, d_model)
        self.embed_i = nn.Linear(1, d_model) 

        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model))

        self.cross_attn_g = CrossAttention(d_model)
        self.cross_attn_i = CrossAttention(d_model)

        self.self_g = nn.TransformerEncoderLayer(d_model, 4, 128, batch_first=True)
        self.self_i = nn.TransformerEncoderLayer(d_model, 4, 128, batch_first=True)

        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2)
        )

    def forward(self, g, iv):
        # 增加维度 (B, T, 1)
        g = g.unsqueeze(-1)
        iv = iv.unsqueeze(-1)

        # 嵌入与位置编码
        g = self.embed_g(g) + self.pos
        iv = self.embed_i(iv) + self.pos

        # 自注意力
        g = self.self_g(g)
        iv = self.self_i(iv)

        # 交叉注意力：利用运动间隔特征增强对血糖信号的解释
        g_c = self.cross_attn_g(g, iv, iv)
        i_c = self.cross_attn_i(iv, g, g)

        # 池化
        g_out = g_c.mean(dim=1)
        i_out = i_c.mean(dim=1)

        # 拼接
        out = torch.cat([g_out, i_out], dim=1)
        return self.classifier(out)


# ==============================
# 4. 主训练流程
# ==============================
if __name__ == "__main__":
    # 加载按病人 ID 划分的数据
    train_data, val_data = load_dataset_by_patient(META_FILE, RECORD_DIR, SEQ_LEN)

    def create_loader(data, shuffle=True):
        return DataLoader(
            TensorDataset(torch.tensor(data[0]).float(), 
                          torch.tensor(data[1]).float(), 
                          torch.tensor(data[2]).long()),
            batch_size=BATCH_SIZE, shuffle=shuffle
        )

    train_loader = create_loader(train_data)
    val_loader = create_loader(val_data, shuffle=False)

    # 初始化模型
    model = GlucoseIntervalTransformer(SEQ_LEN).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0

    print("\n" + "="*20 + " 开始训练 Exp 1-3 (血糖 + 间隔) " + "="*20)
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for g, iv, yb in train_loader:
            g, iv, yb = g.to(DEVICE), iv.to(DEVICE), yb.to(DEVICE)

            optimizer.zero_grad()
            logits = model(g, iv)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # 验证
        model.eval()
        preds, labels, probs = [], [], []

        with torch.no_grad():
            for g, iv, yb in val_loader:
                g, iv, yb = g.to(DEVICE), iv.to(DEVICE), yb.to(DEVICE)

                logits = model(g, iv)
                p = torch.softmax(logits, dim=1)[:, 1]

                preds += logits.argmax(1).cpu().tolist()
                labels += yb.cpu().tolist()
                probs += p.cpu().tolist()

        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds)
        auc = roc_auc_score(labels, probs)

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "best_glucose_interval.pth")

        print(f"Epoch {epoch+1:03d}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f} | Acc: {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

    print(f"\n✅ 训练完成。最佳验证准确率: {best_acc:.4f}")
    print("模型已保存为: best_glucose_interval.pth")