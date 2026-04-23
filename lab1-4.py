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
# 1. 配置
# ==============================
SEQ_LEN = 80
BATCH_SIZE = 64
EPOCHS = 100
LR = 5e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
META_FILE, RECORD_DIR = "./participants.csv", "./participants_record"

# ==============================
# 2. 核心修正：按病人 ID 划分数据 (杜绝泄露)
# ==============================
def load_dataset_by_patient(meta_file, record_dir):
    meta_df = pd.read_csv(meta_file)
    pids = meta_df['participant_id'].values
    labels = (meta_df['group'] == 'T2DM').astype(int).values
    
    # 1. 先按人头分：80% 训练，20% 验证
    tr_id, va_id = train_test_split(pids, test_size=0.2, stratify=labels, random_state=42)
    tr_id_set = set(tr_id)

    X_tr_g, X_tr_s, X_tr_i, y_tr = [], [], [], []
    X_va_g, X_va_s, X_va_i, y_va = [], [], [], []

    print("正在按病人 ID 划分加载数据...")
    for _, row in meta_df.iterrows():
        pid, label = row['participant_id'], (1 if row['group'] == 'T2DM' else 0)
        path = os.path.join(record_dir, f"{pid}.csv")
        if not os.path.exists(path): continue
        df = pd.read_csv(path)
        
        def norm(x): return (x - np.mean(x)) / (np.std(x) + 1e-8)
        g, s, iv = norm(df['Glucose'].values), norm(df['Steps'].values), norm(df['Interval'].values)

        for i in range(0, len(g) - SEQ_LEN, 20):
            if pid in tr_id_set:
                X_tr_g.append(g[i:i+SEQ_LEN]); X_tr_s.append(s[i:i+SEQ_LEN])
                X_tr_i.append(iv[i:i+SEQ_LEN]); y_tr.append(label)
            else:
                X_va_g.append(g[i:i+SEQ_LEN]); X_va_s.append(s[i:i+SEQ_LEN])
                X_va_i.append(iv[i:i+SEQ_LEN]); y_va.append(label)

    return (np.stack(X_tr_g), np.stack(X_tr_s), np.stack(X_tr_i), np.array(y_tr)), \
           (np.stack(X_va_g), np.stack(X_va_s), np.stack(X_va_i), np.array(y_va))

# ==============================
# 3. 模型定义 (三模态交叉注意力)
# ==============================
class CrossAttention(nn.Module):
    def __init__(self, d_model, heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, heads, batch_first=True)
        self.ln = nn.LayerNorm(d_model)
    def forward(self, q, k, v):
        out, _ = self.attn(q, k, v)
        return self.ln(q + out)

class TripleModalTransformer(nn.Module):
    def __init__(self, seq_len, d_model=32):
        super().__init__()
        self.embed_g = nn.Linear(1, d_model)
        self.embed_s = nn.Linear(1, d_model)
        self.embed_i = nn.Linear(1, d_model)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model))
        self.cross_g_s = CrossAttention(d_model)
        self.cross_g_i = CrossAttention(d_model)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, 4, 128, batch_first=True), num_layers=3)
        self.classifier = nn.Sequential(nn.Linear(d_model, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 2))

    def forward(self, g, s, iv):
        g, s, iv = g.unsqueeze(-1), s.unsqueeze(-1), iv.unsqueeze(-1)
        feat_g, feat_s, feat_i = self.embed_g(g)+self.pos, self.embed_s(s)+self.pos, self.embed_i(iv)+self.pos
        out_s = self.cross_g_s(feat_g, feat_s, feat_s)
        out_i = self.cross_g_i(feat_g, feat_i, feat_i)
        fused = feat_g + 0.5 * (out_s + out_i)
        return self.classifier(self.transformer(fused).mean(dim=1))

# ==============================
# 4. 训练程序
# ==============================
if __name__ == "__main__":
    train_d, val_d = load_dataset_by_patient(META_FILE, RECORD_DIR)
    
    def get_loader(d, shuffle=True):
        return DataLoader(TensorDataset(torch.tensor(d[0]).float(), torch.tensor(d[1]).float(), 
                                        torch.tensor(d[2]).float(), torch.tensor(d[3]).long()),
                          batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader, val_loader = get_loader(train_d), get_loader(val_d, False)
    model = TripleModalTransformer(SEQ_LEN).to(DEVICE)
    optimizer, criterion = optim.Adam(model.parameters(), lr=LR), nn.CrossEntropyLoss()

    best_acc = 0
    print("==================== 开始训练 (全模态交叉注意力融合) ====================")
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        for g, s, iv, yb in train_loader:
            g, s, iv, yb = g.to(DEVICE), s.to(DEVICE), iv.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            
            # 计算 loss 并提取数值
            loss = criterion(model(g, s, iv), yb)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        preds, labels, probs = [], [], []
        with torch.no_grad():
            for g, s, iv, yb in val_loader:
                g, s, iv, yb = g.to(DEVICE), s.to(DEVICE), iv.to(DEVICE), yb.to(DEVICE)
                logits = model(g, s, iv)
                preds += logits.argmax(1).cpu().tolist()
                labels += yb.cpu().tolist()
                probs += torch.softmax(logits, 1)[:, 1].cpu().tolist()

        acc = accuracy_score(labels, preds)
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "best_full_fusion.pth")
            
        # 统一输出格式，添加 Train Loss
        print(f"Epoch {epoch+1:03d}/{EPOCHS:03d} | Train Loss: {avg_train_loss:.4f} | Val Acc: {acc:.4f} | F1: {f1_score(labels, preds):.4f} | AUC: {roc_auc_score(labels, probs):.4f}")
        
    print(f"\n✅ 训练完成。最佳验证准确率: {best_acc:.4f}")