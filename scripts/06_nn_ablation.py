import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import roc_auc_score, average_precision_score

torch.manual_seed(42)
np.random.seed(42)

df = pd.read_parquet("data_real/ulb_cleaned.parquet")
vcols = [f"V{i}" for i in range(1, 29)]
X_raw = np.column_stack([df[vcols].to_numpy(dtype=np.float32), np.log1p(df["Amount"].to_numpy(dtype=np.float32))])
y = df["Class"].to_numpy(dtype=np.float32)
d1 = (df["Time"] < 86400).to_numpy()

sc_std = StandardScaler().fit(X_raw[d1])
Xtr_s, Xte_s = sc_std.transform(X_raw[d1]).astype(np.float32), sc_std.transform(X_raw[~d1]).astype(np.float32)
sc_rob = RobustScaler().fit(X_raw[d1])
Xtr_r, Xte_r = np.clip(sc_rob.transform(X_raw[d1]), -20, 20).astype(np.float32), np.clip(sc_rob.transform(X_raw[~d1]), -20, 20).astype(np.float32)
ytr, yte = y[d1], y[~d1]


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


print("=== 1. PYTORCH AUTOENCODER ABLATION (Day 1 -> Day 2, Unsupervised) ===", flush=True)
for tag, Xtr, Xte, bottleneck, loss_name in [
    ("Std + MSE, b=6", Xtr_s, Xte_s, 6, "mse"),
    ("Std + Huber, b=6", Xtr_s, Xte_s, 6, "huber"),
    ("Std + L1, b=6", Xtr_s, Xte_s, 6, "l1"),
    ("Std + Huber, b=10", Xtr_s, Xte_s, 10, "huber"),
    ("ClipRob + Huber, b=6", Xtr_r, Xte_r, 6, "huber"),
]:
    torch.manual_seed(42)
    ae = nn.Sequential(
        nn.Linear(29, 16), nn.ReLU(),
        nn.Linear(16, bottleneck), nn.ReLU(),
        nn.Linear(bottleneck, 16), nn.ReLU(),
        nn.Linear(16, 29),
    )
    opt = torch.optim.AdamW(ae.parameters(), lr=3e-3, weight_decay=1e-4)
    crit = {"mse": nn.MSELoss(), "huber": nn.SmoothL1Loss(), "l1": nn.L1Loss()}[loss_name]
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr)), batch_size=1024, shuffle=True)
    t0 = time.perf_counter()
    ae.train()
    for _ in range(15):
        for (xb,) in dl:
            opt.zero_grad()
            loss = crit(ae(xb), xb)
            loss.backward()
            opt.step()
    ae.eval()
    with torch.no_grad():
        rec = ae(torch.from_numpy(Xte)).numpy()
    err_l2 = np.mean((Xte - rec) ** 2, axis=1)
    err_l1 = np.mean(np.abs(Xte - rec), axis=1)
    print(
        f"  {tag:22s} | params={count_params(ae):4d} | t={time.perf_counter()-t0:4.1f}s | "
        f"L2-err: ROC={roc_auc_score(yte, err_l2):.4f} PR={average_precision_score(yte, err_l2):.4f} | "
        f"L1-err: ROC={roc_auc_score(yte, err_l1):.4f} PR={average_precision_score(yte, err_l1):.4f}",
        flush=True,
    )

print("\n=== 2. PYTORCH MLP ABLATION: SIZE, LOSS, DROPOUT (Day 1 -> Day 2) ===", flush=True)
Xtr_t, ytr_t, Xte_t = torch.from_numpy(Xtr_s), torch.from_numpy(ytr), torch.from_numpy(Xte_s)
N_tr = len(Xtr_s)

for tag, dims, drop, pos_w, wd in [
    ("Tiny (16) BCE", (16,), 0.2, 1.0, 1e-2),
    ("Small (32,16) BCE", (32, 16), 0.3, 1.0, 1e-2),
    ("Small (32,16) wBCE(10)", (32, 16), 0.3, 10.0, 1e-2),
    ("Small (32,16) wBCE(50)", (32, 16), 0.3, 50.0, 1e-2),
    ("Small (32,16) noDrop", (32, 16), 0.0, 1.0, 1e-4),
    ("Med (64,32) BCE", (64, 32), 0.3, 1.0, 1e-2),
    ("Large (128,64) BCE", (128, 64), 0.3, 1.0, 1e-2),
]:
    torch.manual_seed(42)
    layers = []
    in_d = 29
    for h in dims:
        layers += [nn.Linear(in_d, h), nn.BatchNorm1d(h), nn.ReLU()]
        if drop > 0:
            layers.append(nn.Dropout(drop))
        in_d = h
    layers.append(nn.Linear(in_d, 1))
    mlp = nn.Sequential(*layers)
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=wd)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w]))
    t0 = time.perf_counter()
    mlp.train()
    for _ in range(20):
        perm = torch.randperm(N_tr)
        for s in range(0, N_tr, 2048):
            idx = perm[s : s + 2048]
            opt.zero_grad()
            loss = crit(mlp(Xtr_t[idx]).squeeze(1), ytr_t[idx])
            loss.backward()
            opt.step()
    mlp.eval()
    with torch.no_grad():
        logits = mlp(Xte_t).squeeze(1).numpy()
    print(
        f"  {tag:24s} | params={count_params(mlp):5d} | t={time.perf_counter()-t0:4.1f}s | "
        f"ROC={roc_auc_score(yte, logits):.4f} | PR={average_precision_score(yte, logits):.4f}",
        flush=True,
    )
