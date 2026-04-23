import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings("ignore")

# ==============================
# 1. 配置参数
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
    
    # 按照病人 ID 划分：80% 训练，20% 验证
    tr_id, va_id = train_test_split(pids, test_size=0.2, stratify=labels, random_state=42)
    tr_id_set = set(tr_id)

    X_tr_g, X_tr_s, X_tr_i, y_tr = [], [], [], []
    X_va_g, X_va_s, X_va_i, y_va = [], [], [], []

    print("正在按病人 ID 划分并加载数据 (LSTM 基模型)...")
    for _, row in meta_df.iterrows():
        pid = row['participant_id']
        label = 1 if row['group'] == 'T2DM' else 0
        path = os.path.join(record_dir, f"{pid}.csv")
        if not os.path.exists(path): continue

        df = pd.read_csv(path)
        # 归一化函数
        def norm(x): return (x - np.mean(x)) / (np.std(x) + 1e-8)
        
        g = norm(df['Glucose'].values.astype(np.float32))
        s = norm(df['Steps'].values.astype(np.float32))
        iv = norm(df['Interval'].values.astype(np.float32))

        # 滑动窗口采样
        for i in range(0, len(g) - seq_len, step):
            if pid in tr_id_set:
                X_tr_g.append(g[i:i+seq_len])
                X_tr_s.append(s[i:i+seq_len])
                X_tr_i.append(iv[i:i+seq_len])
                y_tr.append(label)
            else:
                X_va_g.append(g[i:i+seq_len])
                X_va_s.append(s[i:i+seq_len])
                X_va_i.append(iv[i:i+seq_len])
                y_va.append(label)

    return (np.stack(X_tr_g), np.stack(X_tr_s), np.stack(X_tr_i), np.array(y_tr)), \
           (np.stack(X_va_g), np.stack(X_va_s), np.stack(X_va_i), np.array(y_va))

# ==============================
# 3. 模型定义：LSTM 基模型
# ==============================
class LSTMBaseModel(nn.Module):
    def __init__(self, d_model=64):
        super(LSTMBaseModel, self).__init__()
        
        # 输入维度 3 (Glucose, Steps, Interval)
        # 隐藏层维度 64，采用双层堆叠以增强表达能力
        self.lstm = nn.LSTM(input_size=3, 
                            hidden_size=d_model, 
                            num_layers=2, 
                            batch_first=True, 
                            dropout=0.2)
        
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )

    def forward(self, g, s, iv):
        # 1. 拼接模态: (Batch, Seq, 3)
        x = torch.stack([g, s, iv], dim=-1)
        
        # 2. LSTM 运算
        # lstm_out: (Batch, Seq, hidden_size)
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # 3. 取序列最后一个时间步的特征进行分类
        feat = lstm_out[:, -1, :] 
        
        return self.classifier(feat)

# ==============================
# 4. 训练主流程
# ==============================
if __name__ == "__main__":
    # 获取严格划分的数据集
    train_data, val_data = load_dataset_by_patient(META_FILE, RECORD_DIR, SEQ_LEN)
    
    def create_loader(data, shuffle=True):
        return DataLoader(
            TensorDataset(torch.tensor(data[0]).float(), 
                          torch.tensor(data[1]).float(), 
                          torch.tensor(data[2]).float(), 
                          torch.tensor(data[3]).long()),
            batch_size=BATCH_SIZE, shuffle=shuffle
        )

    train_loader = create_loader(train_data)
    val_loader = create_loader(val_data, shuffle=False)

    model = LSTMBaseModel().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0
    print("\n" + "="*20 + " 实验 3-2: LSTM 基模型对比 " + "="*20)

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        for g_b, s_b, i_b, y_b in train_loader:
            g_b, s_b, i_b, y_b = g_b.to(DEVICE), s_b.to(DEVICE), i_b.to(DEVICE), y_b.to(DEVICE)
            
            optimizer.zero_grad()
            logits = model(g_b, s_b, i_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # 验证
        model.eval()
        preds, labels, probs = [], [], []
        with torch.no_grad():
            for g_b, s_b, i_b, y_b in val_loader:
                g_b, s_b, i_b, y_b = g_b.to(DEVICE), s_b.to(DEVICE), i_b.to(DEVICE), y_b.to(DEVICE)
                logits = model(g_b, s_b, i_b)
                
                probs += torch.softmax(logits, 1)[:, 1].cpu().tolist()
                preds += logits.argmax(1).cpu().tolist()
                labels += y_b.cpu().tolist()

        acc = accuracy_score(labels, preds)
        auc = roc_auc_score(labels, probs)
        
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "best_lstm_baseline.pth")

        print(f"Epoch {epoch+1:03d}/{EPOCHS} | Loss: {train_loss/len(train_loader):.4f} | Acc: {acc:.4f} | AUC: {auc:.4f}")

    print(f"\n✅ LSTM 对比实验完成。最佳验证准确率: {best_acc:.4f}")