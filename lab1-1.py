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
# 1. 配置 & 路径
# ==============================
DATA_ROOT = "."
RECORD_DIR = os.path.join(DATA_ROOT, "participants_record")
META_FILE = os.path.join(DATA_ROOT, "participants.csv")

INPUT_SEQ_LEN = 80
SLIDE_STEP = 20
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
    
    # 先按“人头”划分：80% 训练，20% 验证
    tr_id, va_id = train_test_split(pids, test_size=0.2, stratify=labels, random_state=42)
    tr_id_set = set(tr_id)

    X_train, y_train = [], []
    X_val, y_val = [], []

    print("正在按病人 ID 划分并加载仅血糖数据...")
    for _, row in meta_df.iterrows():
        pid = row['participant_id']
        label = 1 if row['group'] == 'T2DM' else 0
        
        file_path = os.path.join(record_dir, f"{pid}.csv")
        if not os.path.exists(file_path): continue
            
        df = pd.read_csv(file_path)
        if 'Glucose' not in df.columns: continue
        
        # 提取血糖并归一化
        glucose = df['Glucose'].values.astype(np.float32)
        glucose = (glucose - np.mean(glucose)) / (np.std(glucose) + 1e-8)
        
        # 滑动窗口切片
        for i in range(0, len(glucose) - seq_len, step):
            sample = glucose[i:i+seq_len]
            if pid in tr_id_set:
                X_train.append(sample)
                y_train.append(label)
            else:
                X_val.append(sample)
                y_val.append(label)
    
    return (np.stack(X_train), np.array(y_train)), (np.stack(X_val), np.array(y_val))

# ==============================
# 3. 模型定义（优化版：Transformer + Attention Pooling）
# ==============================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, ff_units, dropout=0.2):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_units, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        x = self.ln1(x + self.dropout(attn_out))
        x = self.ln2(x + self.dropout(self.ffn(x)))
        return x

class GlucoseTransformer(nn.Module):
    def __init__(self, seq_len, d_model=32, n_heads=4, ff_units=128):
        super().__init__()
        self.embed = nn.Linear(1, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=seq_len)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, ff_units) for _ in range(3)])
        
        # ⭐ Attention Pooling 层
        self.attn_pool = nn.Linear(d_model, 1)
        self.classifier = nn.Linear(d_model, 2)

    def forward(self, x):
        x = x.unsqueeze(-1) # (B, T, 1)
        x = self.embed(x)
        x = self.pos_encoding(x)

        for block in self.blocks:
            x = block(x)

        # ⭐ Attention Pooling 逻辑
        # x: (batch, seq_len, d_model)
        weights = torch.softmax(self.attn_pool(x), dim=1) # (batch, seq_len, 1)
        x = (x * weights).sum(dim=1) # (batch, d_model)

        return self.classifier(x)

# ==============================
# 4. 主流程
# ==============================
if __name__ == "__main__":
    # 加载数据 (按病人划分)
    train_data, val_data = load_dataset_by_patient(META_FILE, RECORD_DIR, INPUT_SEQ_LEN, SLIDE_STEP)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(train_data[0]).float(), 
                                            torch.from_numpy(train_data[1]).long()), 
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(val_data[0]).float(), 
                                          torch.from_numpy(val_data[1]).long()), 
                            batch_size=BATCH_SIZE)

    model = GlucoseTransformer(seq_len=INPUT_SEQ_LEN).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    print("\n" + "="*20 + " 开始训练 Exp 1-1 (仅血糖) " + "="*20)
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # 验证
        model.eval()
        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
                logits = model(x_batch)
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(y_batch.cpu().numpy())
                all_probs.extend(probs)

        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds)
        auc = roc_auc_score(all_labels, all_probs)

        if acc > best_val_acc:
            best_val_acc = acc
            torch.save(model.state_dict(), "best_model_glucose_opt.pth")

        print(f"Epoch {epoch+1:03d}/{EPOCHS} | Train Loss: {train_loss/len(train_loader):.4f} | Val Acc: {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

    print(f"\n✅ 训练完成。最佳验证准确率: {best_val_acc:.4f}")