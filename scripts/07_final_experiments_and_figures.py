"""
Final, strictly leakage-free experimental pipeline for 02807 Final Project.
All hyperparameter selections for PyTorch Huber Autoencoder and Tiny Regularized MLP
are performed strictly inside Day 1 via 4-fold blocked-time CV (the four 6-hour blocks).
Final models are refit on full Day 1 across 5 random seeds and evaluated ONCE on untouched Day 2.
Generates all canonical tables (results/*.json, *.csv) and 300-DPI figures (report/figures/*.png).
"""

import json
import math
import os
import sys
import time
from collections import Counter
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import kurtosis
from sklearn.cluster import DBSCAN
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    davies_bouldin_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath("src"))
from algorithms import (
    ScalableRandomHyperplaneLSH,
    apriori,
    apriori_pairs,
    custom_kmeans_scalable,
    fit_cure_representatives,
    kmeans_nearest_dist,
    pcy_pairs,
    score_cure_out_of_sample,
    son_apriori,
)

os.makedirs("results", exist_ok=True)
os.makedirs("report/figures", exist_ok=True)


# =============================================================================
# PyTorch Models (Beyond-Course Contribution — Person 4)
# =============================================================================
def build_autoencoder(in_dim, bottleneck=6):
    return nn.Sequential(
        nn.Linear(in_dim, 16),
        nn.ReLU(),
        nn.Linear(16, bottleneck),
        nn.ReLU(),
        nn.Linear(bottleneck, 16),
        nn.ReLU(),
        nn.Linear(16, in_dim),
    )


def train_eval_autoencoder(X_tr, X_ev, bottleneck=6, loss_name="huber", epochs=15, batch_size=2048, lr=3e-3, wd=1e-4, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    in_dim = X_tr.shape[1]
    model = build_autoencoder(in_dim, bottleneck=bottleneck)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    crit = {"mse": nn.MSELoss(), "huber": nn.SmoothL1Loss(), "l1": nn.L1Loss()}[loss_name]

    Xtr_t = torch.from_numpy(X_tr.astype(np.float32))
    Xev_t = torch.from_numpy(X_ev.astype(np.float32))
    n = len(X_tr)

    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for s in range(0, n, batch_size):
            xb = Xtr_t[perm[s : s + batch_size]]
            opt.zero_grad()
            loss = crit(model(xb), xb)
            loss.backward()
            opt.step()
    t_train = time.perf_counter() - t0

    t1 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        rec = model(Xev_t).numpy()
    t_inf = time.perf_counter() - t1

    if loss_name == "mse":
        scores = np.mean((X_ev - rec) ** 2, axis=1)
    else:
        scores = np.mean(np.abs(X_ev - rec), axis=1)
    n_params = sum(p.numel() for p in model.parameters())
    return scores, t_train, t_inf, n_params


def build_mlp(in_dim, hidden=(32, 16), dropout=0.3):
    layers = []
    d = in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        d = h
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


def train_eval_mlp(X_tr, y_tr, X_ev, hidden=(32, 16), dropout=0.3, pos_weight=1.0, epochs=20, batch_size=2048, lr=3e-3, wd=1e-2, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    in_dim = X_tr.shape[1]
    model = build_mlp(in_dim, hidden=hidden, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32))

    Xtr_t = torch.from_numpy(X_tr.astype(np.float32))
    ytr_t = torch.from_numpy(y_tr.astype(np.float32))
    Xev_t = torch.from_numpy(X_ev.astype(np.float32))
    n = len(X_tr)

    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 2:
                continue  # BatchNorm1d requires batch > 1
            opt.zero_grad()
            loss = crit(model(Xtr_t[idx]).squeeze(1), ytr_t[idx])
            loss.backward()
            opt.step()
    t_train = time.perf_counter() - t0

    t1 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        logits = model(Xev_t).squeeze(1).numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    t_inf = time.perf_counter() - t1

    n_params = sum(p.numel() for p in model.parameters())
    return probs, t_train, t_inf, n_params


def compute_metrics(name, y_true, amounts, scores, extra=None):
    n_pos = int(y_true.sum())
    n_tot = len(y_true)
    order = np.argsort(scores)[::-1]
    k_05 = max(1, int(round(0.005 * n_tot)))
    k_1 = max(1, int(round(0.010 * n_tot)))
    k_5 = max(1, int(round(0.050 * n_tot)))

    top_pos = order[:n_pos]
    top_05, top_1, top_5 = order[:k_05], order[:k_1], order[:k_5]
    tot_stolen = max(float(amounts[y_true == 1].sum()), 1e-9)

    row = {
        "method": name,
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "p_at_f": round(float(y_true[top_pos].mean()), 4),
        "r_at_0.5pct": round(float(y_true[top_05].sum() / n_pos), 4),
        "p_at_0.5pct": round(float(y_true[top_05].mean()), 4),
        "r_at_1pct": round(float(y_true[top_1].sum() / n_pos), 4),
        "p_at_1pct": round(float(y_true[top_1].mean()), 4),
        "dollar_r_1pct": round(float(amounts[top_1][y_true[top_1] == 1].sum() / tot_stolen), 4),
        "r_at_5pct": round(float(y_true[top_5].sum() / n_pos), 4),
        "dollar_r_5pct": round(float(amounts[top_5][y_true[top_5] == 1].sum() / tot_stolen), 4),
    }
    if extra:
        row.update(extra)
    return row


def make_tail_baskets(df_tr, df_te, vcols, q_lo=0.025, q_hi=0.975):
    lo = df_tr[vcols].quantile(q_lo).to_numpy()[None, :]
    hi = df_tr[vcols].quantile(q_hi).to_numpy()[None, :]
    amt_hi = float(df_tr["Amount"].quantile(0.95))
    amt_vhi = float(df_tr["Amount"].quantile(0.99))

    vocab = []
    for c in vcols:
        vocab.extend([f"{c}_low", f"{c}_high"])
    vocab += ["amt_zero", "amt_high", "amt_vhigh", "night", "FRAUD"]
    ids = {nm: i for i, nm in enumerate(vocab)}
    fid = ids["FRAUD"]

    def conv(part, inc_fraud):
        V = part[vcols].to_numpy()
        lm_all = V < lo
        hm_all = V > hi
        amt = part["Amount"].to_numpy()
        hr = ((part["Time"].to_numpy() // 3600) % 24).astype(int)
        cls = part["Class"].to_numpy()
        out = []
        for i in range(len(part)):
            b = [2 * int(j) for j in np.flatnonzero(lm_all[i])] + [2 * int(j) + 1 for j in np.flatnonzero(hm_all[i])]
            if amt[i] == 0.0:
                b.append(ids["amt_zero"])
            elif amt[i] > amt_vhi:
                b.append(ids["amt_vhigh"])
            elif amt[i] > amt_hi:
                b.append(ids["amt_high"])
            if hr[i] <= 5:
                b.append(ids["night"])
            if inc_fraud and cls[i] == 1:
                b.append(fid)
            b.sort()
            out.append(tuple(b))
        return out

    return conv(df_tr, True), conv(df_te, False), vocab, fid


def main():
    summary = {}
    df = pd.read_parquet("data_real/ulb_cleaned.parquet")
    vcols = [f"V{i}" for i in range(1, 29)]
    X_raw = np.column_stack([df[vcols].to_numpy(dtype=np.float64), np.log1p(df["Amount"].to_numpy(dtype=np.float64))])
    y = df["Class"].to_numpy()
    t = df["Time"].to_numpy()
    amt = df["Amount"].to_numpy()

    d1_mask = t < 86400
    tr_df = df[d1_mask].reset_index(drop=True)
    te_df = df[~d1_mask].reset_index(drop=True)
    X_d1_raw, y_d1 = X_raw[d1_mask], y[d1_mask]
    X_d2_raw, y_d2, amt_d2 = X_raw[~d1_mask], y[~d1_mask], amt[~d1_mask]

    # Fit scaler strictly on Day 1
    scaler_d1 = StandardScaler().fit(X_d1_raw)
    X_d1 = scaler_d1.transform(X_d1_raw)
    X_d2 = scaler_d1.transform(X_d2_raw)

    # =========================================================================
    # 1. STRICT 4-FOLD BLOCKED-TIME CV INSIDE DAY 1 (ZERO DAY-2 PEEKING!)
    # =========================================================================
    print("=== 1. STRICT 4-FOLD BLOCKED-TIME CV INSIDE DAY 1 (6h BLOCKS) ===", flush=True)
    d1_blocks = (tr_df["Time"].to_numpy() // (6 * 3600)).astype(int)  # 0, 1, 2, 3

    ae_configs = [
        ("AE_MSE_b6", 6, "mse"),
        ("AE_Huber_b6", 6, "huber"),
        ("AE_L1_b6", 6, "l1"),
        ("AE_Huber_b10", 10, "huber"),
    ]
    ae_cv_rows = []
    for name, b_dim, l_name in ae_configs:
        rocs, prs = [], []
        for val_b in range(4):
            tr_m = d1_blocks != val_b
            va_m = d1_blocks == val_b
            sc_f = StandardScaler().fit(X_d1_raw[tr_m])
            Xtr_f, Xva_f = sc_f.transform(X_d1_raw[tr_m]), sc_f.transform(X_d1_raw[va_m])
            sc_va, _, _, n_p = train_eval_autoencoder(Xtr_f, Xva_f, bottleneck=b_dim, loss_name=l_name, epochs=15, seed=42)
            rocs.append(roc_auc_score(y_d1[va_m], sc_va))
            prs.append(average_precision_score(y_d1[va_m], sc_va))
        row = {
            "config": name,
            "bottleneck": b_dim,
            "loss": l_name,
            "params": n_p,
            "cv_roc_mean": round(float(np.mean(rocs)), 4),
            "cv_roc_std": round(float(np.std(rocs)), 4),
            "cv_pr_mean": round(float(np.mean(prs)), 4),
            "cv_pr_std": round(float(np.std(prs)), 4),
        }
        ae_cv_rows.append(row)
        print(f"  {name:16s} | params={n_p:4d} | Day1-CV ROC={row['cv_roc_mean']:.4f}+/-{row['cv_roc_std']:.4f} | PR={row['cv_pr_mean']:.4f}+/-{row['cv_pr_std']:.4f}", flush=True)

    mlp_configs = [
        ("MLP_16_BCE", (16,), 0.2, 1.0, 1e-2),
        ("MLP_32_16_BCE", (32, 16), 0.3, 1.0, 1e-2),
        ("MLP_32_16_wBCE10", (32, 16), 0.3, 10.0, 1e-2),
        ("MLP_32_16_noDrop", (32, 16), 0.0, 1.0, 1e-4),
        ("MLP_128_64_BCE", (128, 64), 0.3, 1.0, 1e-2),
    ]
    mlp_cv_rows = []
    for name, hid, dr, pw, wd in mlp_configs:
        rocs, prs = [], []
        for val_b in range(4):
            tr_m = d1_blocks != val_b
            va_m = d1_blocks == val_b
            sc_f = StandardScaler().fit(X_d1_raw[tr_m])
            Xtr_f, Xva_f = sc_f.transform(X_d1_raw[tr_m]), sc_f.transform(X_d1_raw[va_m])
            p_va, _, _, n_p = train_eval_mlp(Xtr_f, y_d1[tr_m], Xva_f, hidden=hid, dropout=dr, pos_weight=pw, epochs=20, wd=wd, seed=42)
            rocs.append(roc_auc_score(y_d1[va_m], p_va))
            prs.append(average_precision_score(y_d1[va_m], p_va))
        row = {
            "config": name,
            "hidden": str(hid),
            "dropout": dr,
            "pos_weight": pw,
            "params": n_p,
            "cv_roc_mean": round(float(np.mean(rocs)), 4),
            "cv_roc_std": round(float(np.std(rocs)), 4),
            "cv_pr_mean": round(float(np.mean(prs)), 4),
            "cv_pr_std": round(float(np.std(prs)), 4),
        }
        mlp_cv_rows.append(row)
        print(f"  {name:18s} | params={n_p:5d} | Day1-CV ROC={row['cv_roc_mean']:.4f}+/-{row['cv_roc_std']:.4f} | PR={row['cv_pr_mean']:.4f}+/-{row['cv_pr_std']:.4f}", flush=True)

    best_ae_cfg = max(ae_cv_rows, key=lambda r: r["cv_pr_mean"])
    best_mlp_cfg = max(mlp_cv_rows, key=lambda r: r["cv_pr_mean"])
    print(f"  -> Selected strictly on Day-1 CV: AE={best_ae_cfg['config']} (CV PR={best_ae_cfg['cv_pr_mean']}), MLP={best_mlp_cfg['config']} (CV PR={best_mlp_cfg['cv_pr_mean']})", flush=True)

    pd.DataFrame(ae_cv_rows).to_csv("results/day1_cv_autoencoder.csv", index=False)
    pd.DataFrame(mlp_cv_rows).to_csv("results/day1_cv_mlp.csv", index=False)
    summary["day1_cv_ae"] = ae_cv_rows
    summary["day1_cv_mlp"] = mlp_cv_rows

    # =========================================================================
    # 2. UNTOUCHED DAY-2 EVALUATION (5-SEED MEAN +/- STD FOR NNs + ALL COURSE METHODS)
    # =========================================================================
    print("\n=== 2. FINAL UNTOUCHED DAY-2 EVALUATION (201 TEST FRAUDS) ===", flush=True)
    pr_curves = {}
    ulb_rows = []

    # 2a. Sanity baseline: L2 Norm
    l2_d2 = np.linalg.norm(X_d2, axis=1)
    ulb_rows.append(compute_metrics("L2 Norm (29D baseline)", y_d2, amt_d2, l2_d2))

    # 2b. K-Means (k=8)
    t0 = time.perf_counter()
    km_tr_lab, km_cents = custom_kmeans_scalable(X_d1, k=8, seed=42)
    km_te_lab, km_te_dist = kmeans_nearest_dist(X_d2, km_cents)
    t_km = time.perf_counter() - t0
    ulb_rows.append(compute_metrics("K-Means (k=8, centroid dist)", y_d2, amt_d2, km_te_dist, {"time_s": round(t_km, 2)}))
    pr_curves["K-Means dist"] = km_te_dist

    # Cluster 5 high-risk membership check
    tr_rates = pd.Series(y_d1).groupby(km_tr_lab).mean()
    c_best = int(tr_rates.idxmax())
    summary["kmeans_c5"] = {
        "cluster_id": c_best,
        "day1_n": int((km_tr_lab == c_best).sum()),
        "day1_frauds": int(y_d1[km_tr_lab == c_best].sum()),
        "day2_n": int((km_te_lab == c_best).sum()),
        "day2_frauds": int(y_d2[km_te_lab == c_best].sum()),
    }

    # 2c. CURE & Ward (8k subsample) + DBSCAN core-dist (15k subsample)
    rng = np.random.default_rng(42)
    sub8 = rng.choice(len(X_d1), size=8000, replace=False)
    reps, rcids, ward_lab = fit_cure_representatives(X_d1[sub8], n_clusters=8, n_reps=10, shrink=0.5)
    _, cure_d2 = score_cure_out_of_sample(X_d2, reps, rcids)
    ward_cents = np.vstack([X_d1[sub8][ward_lab == c].mean(axis=0) for c in range(8)])
    _, ward_d2 = kmeans_nearest_dist(X_d2, ward_cents)
    ulb_rows.append(compute_metrics("Ward Hierarchical (8k sub)", y_d2, amt_d2, ward_d2))
    ulb_rows.append(compute_metrics("CURE (8k sub, r=10)", y_d2, amt_d2, cure_d2))

    sub15 = rng.choice(len(X_d1), size=15000, replace=False)
    db = DBSCAN(eps=6.5, min_samples=15, n_jobs=-1).fit(X_d1[sub15])
    core_pts = X_d1[sub15][db.core_sample_indices_]
    db_d2, _ = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=-1).fit(core_pts).kneighbors(X_d2)
    db_d2 = db_d2.ravel()
    ulb_rows.append(compute_metrics("DBSCAN core-dist (eps=6.5, 15k)", y_d2, amt_d2, db_d2))
    pr_curves["DBSCAN core-dist"] = db_d2

    # 2d. Frequent Itemsets & PCY/Multistage/SON + Day-1 Rules -> Day 2
    tr_b, te_b, vocab, fid = make_tail_baskets(tr_df, te_df, vcols)
    tr_b_nf = [tuple(i for i in b if i != fid) for b in tr_b]
    pcy_rows = []
    for ms in [0.002, 0.005, 0.01, 0.02, 0.05]:
        mc = math.ceil(ms * len(tr_b_nf))
        ap_p, ap_c = apriori_pairs(tr_b_nf, mc)
        pcy_p, pcy_c = pcy_pairs(tr_b_nf, mc, n_buckets=2000, variant="pcy")
        ms_p, ms_c = pcy_pairs(tr_b_nf, mc, n_buckets=2000, variant="multistage")
        mh_p, mh_c = pcy_pairs(tr_b_nf, mc, n_buckets=2000, variant="multihash")
        assert ap_p == pcy_p == ms_p == mh_p
        pcy_rows.append({"minsup_pct": ms * 100, "A-Priori": ap_c, "PCY": pcy_c, "Multistage": ms_c, "Multihash": mh_c, "Frequent": len(ap_p)})
    pcy_df = pd.DataFrame(pcy_rows)
    pcy_df.to_csv("results/ulb_pcy_candidates.csv", index=False)

    f_tr_b = [tuple(i for i in b if i != fid) for b in tr_b if fid in b]
    f_pats = apriori(f_tr_b, 15, max_k=3)
    k_max = max(len(p) for p in f_pats)
    tot_c = Counter()
    for b in tr_b_nf:
        for k in range(1, min(k_max, len(b)) + 1):
            for c in combinations(b, k):
                if c in f_pats:
                    tot_c[c] += 1
    p_f_tr = len(f_tr_b) / len(tr_b)
    cmap = {x: f_pats[x] / tot_c[x] for x in f_pats}
    cmap[()] = p_f_tr
    nr_rules = []
    for x, fc in f_pats.items():
        bsub = max(cmap.get(s, 0.0) for k in range(len(x)) for s in combinations(x, k))
        if cmap[x] > bsub:
            nr_rules.append((set(x), cmap[x]))
    nr_rules.sort(key=lambda t: t[1], reverse=True)
    rule_d2 = np.zeros(len(te_b), dtype=np.float64)
    for idx_b, b in enumerate(te_b):
        if not b:
            continue
        bs = set(b)
        for ant, cf in nr_rules:
            if ant <= bs:
                rule_d2[idx_b] = cf
                break
    ulb_rows.append(compute_metrics("Assoc. Rules (Day-1 max-conf)", y_d2, amt_d2, rule_d2))
    pr_curves["Assoc. Rules"] = rule_d2

    # 2e. Indexed Numba Random-Hyperplane LSH-kNN
    ScalableRandomHyperplaneLSH(n_tables=4, n_planes=8, seed=42).fit(X_d1[:500]).query_knn(X_d2[:50], k=10)
    t0 = time.perf_counter()
    lsh = ScalableRandomHyperplaneLSH(n_tables=12, n_planes=12, seed=42).fit(X_d1)
    t_lsh_fit = time.perf_counter() - t0
    t1 = time.perf_counter()
    lsh_d2, lsh_nbrs_15, lsh_cands = lsh.query_knn(X_d2, k=15, max_candidates_per_query=6000)
    t_lsh_qry = time.perf_counter() - t1
    # Also exact k=10 score for consistency with Person 5
    lsh_d2_k10, _, _ = lsh.query_knn(X_d2, k=10, max_candidates_per_query=6000)
    ulb_rows.append(compute_metrics("LSH-kNN (b=12, r=12, k=10)", y_d2, amt_d2, lsh_d2_k10, {"time_s": round(t_lsh_fit + t_lsh_qry, 2), "pct_cands": round(100.0 * float(lsh_cands.mean()) / len(X_d1), 2)}))
    pr_curves["LSH-kNN (unsup)"] = lsh_d2_k10

    # 2f. LSH-Kernel (semi-supervised / full Day-1 labels reusing Frederic's LSH neighbors!)
    valid = lsh_nbrs_15 >= 0
    safe_n = np.where(valid, lsh_nbrs_15, 0)
    diffs = X_d1[safe_n] - X_d2[:, None, :]
    d_lsh = np.sqrt(np.sum(diffs * diffs, axis=2))
    sigma = float(np.median(d_lsh[valid]))
    w_lsh = np.where(valid, np.exp(-(d_lsh ** 2) / (2.0 * sigma ** 2)), 0.0)
    w_sum = np.maximum(w_lsh.sum(axis=1), 1e-12)
    lsh_kern_full = (w_lsh * y_d1[safe_n]).sum(axis=1) / w_sum
    ulb_rows.append(compute_metrics("LSH-Kernel (Day-1 labels)", y_d2, amt_d2, lsh_kern_full))
    pr_curves["LSH-Kernel"] = lsh_kern_full

    # 2g. Beyond-Course: 5-seed PyTorch Huber Autoencoder (selected on Day-1 CV!) + MSE baseline comparison
    seeds5 = [0, 1, 2, 3, 4]
    ae_huber_scores, ae_huber_prs, ae_huber_rocs, ae_times = [], [], [], []
    for sd in seeds5:
        sc_a, t_tr, t_in, n_p_ae = train_eval_autoencoder(X_d1, X_d2, bottleneck=best_ae_cfg["bottleneck"], loss_name=best_ae_cfg["loss"], epochs=15, seed=sd)
        ae_huber_scores.append(sc_a)
        ae_huber_prs.append(average_precision_score(y_d2, sc_a))
        ae_huber_rocs.append(roc_auc_score(y_d2, sc_a))
        ae_times.append(t_tr + t_in)
    ae_mean_score = np.mean(ae_huber_scores, axis=0)
    ulb_rows.append(
        compute_metrics(
            f"Huber Autoencoder (b={best_ae_cfg['bottleneck']}, 5-seed)",
            y_d2,
            amt_d2,
            ae_mean_score,
            {
                "single_seed_pr_mean": round(float(np.mean(ae_huber_prs)), 4),
                "single_seed_pr_std": round(float(np.std(ae_huber_prs)), 4),
                "single_seed_roc_mean": round(float(np.mean(ae_huber_rocs)), 4),
                "params": n_p_ae,
                "time_s": round(float(np.mean(ae_times)), 2),
            },
        )
    )
    pr_curves["Huber Autoencoder"] = ae_mean_score

    # MSE Autoencoder reference (shows why Huber loss mattered)
    ae_mse_sc, _, _, _ = train_eval_autoencoder(X_d1, X_d2, bottleneck=6, loss_name="mse", epochs=15, seed=42)
    ulb_rows.append(compute_metrics("MSE Autoencoder (b=6, naive)", y_d2, amt_d2, ae_mse_sc))
    pr_curves["MSE Autoencoder"] = ae_mse_sc

    # Hybrid LSH-Kernel + Huber AE (full Day-1 labels)
    ae_norm = (ae_mean_score - np.percentile(ae_mean_score, 50)) / max(np.percentile(ae_mean_score, 99) - np.percentile(ae_mean_score, 50), 1e-6)
    lsh_ae_full = lsh_kern_full + 0.05 * np.clip(ae_norm, 0, 5)
    ulb_rows.append(compute_metrics("LSH-Kernel + Huber AE", y_d2, amt_d2, lsh_ae_full))

    # 2h. Beyond-Course: 5-seed PyTorch Tiny Regularized MLP (selected strictly on Day-1 CV!)
    hid_map = {"MLP_16_BCE": ((16,), 0.2, 1.0, 1e-2), "MLP_32_16_BCE": ((32, 16), 0.3, 1.0, 1e-2), "MLP_32_16_wBCE10": ((32, 16), 0.3, 10.0, 1e-2), "MLP_32_16_noDrop": ((32, 16), 0.0, 1.0, 1e-4), "MLP_128_64_BCE": ((128, 64), 0.3, 1.0, 1e-2)}
    b_hid, b_dr, b_pw, b_wd = hid_map[best_mlp_cfg["config"]]
    mlp_scores, mlp_prs, mlp_rocs, mlp_times = [], [], [], []
    for sd in seeds5:
        p_m, t_tr, t_in, n_p_mlp = train_eval_mlp(X_d1, y_d1, X_d2, hidden=b_hid, dropout=b_dr, pos_weight=b_pw, epochs=20, wd=b_wd, seed=sd)
        mlp_scores.append(p_m)
        mlp_prs.append(average_precision_score(y_d2, p_m))
        mlp_rocs.append(roc_auc_score(y_d2, p_m))
        mlp_times.append(t_tr + t_in)
    mlp_mean_score = np.mean(mlp_scores, axis=0)
    ulb_rows.append(
        compute_metrics(
            f"Tiny MLP ({best_mlp_cfg['config']}, 5-seed)",
            y_d2,
            amt_d2,
            mlp_mean_score,
            {
                "single_seed_pr_mean": round(float(np.mean(mlp_prs)), 4),
                "single_seed_pr_std": round(float(np.std(mlp_prs)), 4),
                "single_seed_roc_mean": round(float(np.mean(mlp_rocs)), 4),
                "params": n_p_mlp,
                "time_s": round(float(np.mean(mlp_times)), 2),
            },
        )
    )
    pr_curves["Tiny MLP (PyTorch)"] = mlp_mean_score

    # Also test standard MLP (32,16) BCE if Day-1 CV picked Tiny(16) or wBCE10, for transparency
    if best_mlp_cfg["config"] != "MLP_32_16_BCE":
        alt_prs, alt_rocs = [], []
        for sd in seeds5:
            pm, _, _, _ = train_eval_mlp(X_d1, y_d1, X_d2, hidden=(32, 16), dropout=0.3, pos_weight=1.0, epochs=20, wd=1e-2, seed=sd)
            alt_prs.append(average_precision_score(y_d2, pm))
            alt_rocs.append(roc_auc_score(y_d2, pm))
        summary["mlp_32_16_5seed"] = {"pr_mean": round(float(np.mean(alt_prs)), 4), "pr_std": round(float(np.std(alt_prs)), 4), "roc_mean": round(float(np.mean(alt_rocs)), 4)}

    # 2i. Classical supervised baselines (LogReg, HistGBDT, RF)
    lr = LogisticRegression(class_weight="balanced", C=0.01, max_iter=1000).fit(X_d1, y_d1)
    p_lr = lr.predict_proba(X_d2)[:, 1]
    ulb_rows.append(compute_metrics("Logistic Regression (C=0.01)", y_d2, amt_d2, p_lr))
    pr_curves["Logistic Reg"] = p_lr

    gb = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.03, l2_regularization=1.0, class_weight="balanced", random_state=42).fit(X_d1, y_d1)
    p_gb = gb.predict_proba(X_d2)[:, 1]
    ulb_rows.append(compute_metrics("HistGBDT (d=3, balanced)", y_d2, amt_d2, p_gb))

    rf = RandomForestClassifier(n_estimators=200, max_depth=12, n_jobs=-1, random_state=42).fit(X_d1, y_d1)
    p_rf = rf.predict_proba(X_d2)[:, 1]
    ulb_rows.append(compute_metrics("Random Forest (200, d=12)", y_d2, amt_d2, p_rf))
    pr_curves["Random Forest"] = p_rf

    ulb_df = pd.DataFrame(ulb_rows)
    ulb_df.to_csv("results/final_ulb_table.csv", index=False)
    print(ulb_df[["method", "roc_auc", "pr_auc", "p_at_f", "r_at_1pct", "dollar_r_1pct"]].to_string(index=False), flush=True)

    # =========================================================================
    # 3. SCARCE-LABEL (PU) CURVE ON ULB: LSH-Kernel, LSH-Kernel+AE, Tiny MLP, LogReg
    # =========================================================================
    print("\n=== 3. SCARCE-LABEL (PU) CURVE (5 SEEDS) ===", flush=True)
    d1_f_idx = np.where(y_d1 == 1)[0]
    pu_rows = []
    for nk in [15, 30, 50, 100, len(d1_f_idx)]:
        sds = [42] if nk == len(d1_f_idx) else seeds5
        lsh_k_p, lsh_ae_p, mlp_p, lr_p = [], [], [], []
        lsh_k_r, lsh_ae_r, mlp_r = [], [], []
        for sd in sds:
            r_pu = np.random.default_rng(sd)
            known = r_pu.choice(d1_f_idx, size=nk, replace=False) if nk < len(d1_f_idx) else d1_f_idx
            y_pu = np.zeros(len(y_d1), dtype=int)
            y_pu[known] = 1

            sc_k = (w_lsh * y_pu[safe_n]).sum(axis=1) / w_sum
            sc_kae = sc_k + 0.05 * np.clip(ae_norm, 0, 5)
            p_m, _, _, _ = train_eval_mlp(X_d1, y_pu, X_d2, hidden=b_hid, dropout=b_dr, pos_weight=b_pw, epochs=18, wd=b_wd, seed=sd)
            p_l = LogisticRegression(class_weight="balanced", C=0.01, max_iter=1000).fit(X_d1, y_pu).predict_proba(X_d2)[:, 1]

            lsh_k_p.append(average_precision_score(y_d2, sc_k)); lsh_k_r.append(roc_auc_score(y_d2, sc_k))
            lsh_ae_p.append(average_precision_score(y_d2, sc_kae)); lsh_ae_r.append(roc_auc_score(y_d2, sc_kae))
            mlp_p.append(average_precision_score(y_d2, p_m)); mlp_r.append(roc_auc_score(y_d2, p_m))
            lr_p.append(average_precision_score(y_d2, p_l))
        pu_row = {
            "known_frauds": nk,
            "lsh_k_pr": round(float(np.mean(lsh_k_p)), 4), "lsh_k_std": round(float(np.std(lsh_k_p)), 4), "lsh_k_roc": round(float(np.mean(lsh_k_r)), 4),
            "lsh_ae_pr": round(float(np.mean(lsh_ae_p)), 4), "lsh_ae_std": round(float(np.std(lsh_ae_p)), 4), "lsh_ae_roc": round(float(np.mean(lsh_ae_r)), 4),
            "mlp_pr": round(float(np.mean(mlp_p)), 4), "mlp_std": round(float(np.std(mlp_p)), 4), "mlp_roc": round(float(np.mean(mlp_r)), 4),
            "lr_pr": round(float(np.mean(lr_p)), 4), "lr_std": round(float(np.std(lr_p)), 4),
        }
        pu_rows.append(pu_row)
        print(f"  Known={nk:3d}/272 | LSH-K={pu_row['lsh_k_pr']:.3f} | LSH-K+AE={pu_row['lsh_ae_pr']:.3f} (ROC={pu_row['lsh_ae_roc']:.3f}) | MLP={pu_row['mlp_pr']:.3f} | LogReg={pu_row['lr_pr']:.3f}", flush=True)
    pu_df = pd.DataFrame(pu_rows)
    pu_df.to_csv("results/final_pu_curve.csv", index=False)

    # =========================================================================
    # 4. KAGGLE 10k NN CHECK (COMPLETE APPLES-TO-APPLES TABLE)
    # =========================================================================
    print("\n=== 4. KAGGLE 10k NN EVALUATION (70/30 STRATIFIED, 5 SEEDS) ===", flush=True)
    kdf = pd.read_csv("data/credit_card_fraud_cleaned.csv")
    f7 = ["amount", "transaction_hour", "device_trust_score", "velocity_last_24h", "foreign_transaction", "location_mismatch", "cardholder_age"]
    Xk = kdf[f7].to_numpy(dtype=np.float64)
    yk = kdf["is_fraud"].to_numpy()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    ktr, kte = next(sss.split(Xk, yk))
    sck = StandardScaler().fit(Xk[ktr])
    Xktr, Xkte = sck.transform(Xk[ktr]), sck.transform(Xk[kte])
    yktr, ykte = yk[ktr], yk[kte]
    kae_prs, kmlp_prs = [], []
    for sd in seeds5:
        s_kae, _, _, _ = train_eval_autoencoder(Xktr, Xkte, bottleneck=3, loss_name="huber", epochs=25, batch_size=256, seed=sd)
        s_kmlp, _, _, _ = train_eval_mlp(Xktr, yktr, Xkte, hidden=(32, 16), dropout=0.2, pos_weight=1.0, epochs=35, batch_size=256, seed=sd)
        kae_prs.append(average_precision_score(ykte, s_kae))
        kmlp_prs.append(average_precision_score(ykte, s_kmlp))
    summary["kaggle_nn"] = {
        "ae_pr_mean": round(float(np.mean(kae_prs)), 4), "ae_pr_std": round(float(np.std(kae_prs)), 4),
        "mlp_pr_mean": round(float(np.mean(kmlp_prs)), 4), "mlp_pr_std": round(float(np.std(kmlp_prs)), 4),
    }
    print("  Kaggle Huber AE PR-AUC:", summary["kaggle_nn"]["ae_pr_mean"], "| Tiny MLP PR-AUC:", summary["kaggle_nn"]["mlp_pr_mean"], flush=True)

    # =========================================================================
    # 5. SCALABILITY BENCHMARK WITH NN INFERENCE INCLUDED (5,000 QUERIES)
    # =========================================================================
    print("\n=== 5. SCALABILITY BENCHMARK (29D, 5,000 QUERIES) ===", flush=True)
    q_idx = rng.choice(len(X_d2), size=5000, replace=False)
    Xq = X_d2[q_idx]
    scale_rows = []
    for n_idx in [10000, 25000, 50000, 100000, len(X_d1)]:
        X_sub = X_d1[:n_idx]
        t0 = time.perf_counter()
        nn_ex = NearestNeighbors(n_neighbors=10, algorithm="brute", n_jobs=-1).fit(X_sub)
        _, i_ex = nn_ex.kneighbors(Xq)
        t_ex = time.perf_counter() - t0

        t0 = time.perf_counter()
        lsh_s = ScalableRandomHyperplaneLSH(n_tables=12, n_planes=12, seed=42).fit(X_sub)
        _, i_lsh, c_lsh = lsh_s.query_knn(Xq, k=10, max_candidates_per_query=6000)
        t_lsh = time.perf_counter() - t0
        rec10 = float(np.mean([len(set(i_lsh[j]) & set(i_ex[j])) / 10.0 for j in range(len(Xq))]))

        # NN inference time (independent of N_index!)
        _, _, t_ae_inf, _ = train_eval_autoencoder(X_sub[:4000], Xq, bottleneck=6, loss_name="huber", epochs=1, seed=42)
        scale_rows.append({"N": n_idx, "exact_s": round(t_ex, 3), "lsh_s": round(t_lsh, 3), "ae_inf_s": round(t_ae_inf, 4), "rec10": round(rec10, 3), "cands": round(float(c_lsh.mean()), 1)})
    scale_df = pd.DataFrame(scale_rows)
    scale_df.to_csv("results/final_scalability.csv", index=False)
    print(scale_df.to_string(index=False), flush=True)

    # =========================================================================
    # 6. HARD & NOISY CASES ON DAY 2 (UNSUPERVISED AE+LSH+DBSCAN VS SUPERVISED MLP)
    # =========================================================================
    k1pct = int(round(0.01 * len(y_d2)))
    in_ae = np.zeros(len(y_d2), dtype=bool); in_ae[np.argsort(ae_mean_score)[::-1][:k1pct]] = True
    in_lsh = np.zeros(len(y_d2), dtype=bool); in_lsh[np.argsort(lsh_d2_k10)[::-1][:k1pct]] = True
    in_db = np.zeros(len(y_d2), dtype=bool); in_db[np.argsort(db_d2)[::-1][:k1pct]] = True
    in_mlp = np.zeros(len(y_d2), dtype=bool); in_mlp[np.argsort(mlp_mean_score)[::-1][:k1pct]] = True

    f_m = y_d2 == 1
    unsup_any = in_ae | in_lsh | in_db
    unsup_all = in_ae & in_lsh & in_db
    stealth = f_m & (~unsup_any)
    caught_unsup = f_m & unsup_all
    hard_fp = (~f_m) & unsup_all
    mlp_recovers_stealth = int((stealth & in_mlp).sum())
    mlp_misses = int((f_m & (~in_mlp)).sum())

    summary["hard_cases"] = {
        "top1pct_alerts": k1pct,
        "caught_ae": int(in_ae[f_m].sum()),
        "caught_lsh": int(in_lsh[f_m].sum()),
        "caught_db": int(in_db[f_m].sum()),
        "caught_mlp": int(in_mlp[f_m].sum()),
        "unsup_union_caught": int(unsup_any[f_m].sum()),
        "stealth_missed_all_unsup": int(stealth.sum()),
        "mlp_recovers_of_stealth": mlp_recovers_stealth,
        "mlp_missed_total": mlp_misses,
        "hard_legit_fp_all3": int(hard_fp.sum()),
        "l2_caught": round(float(l2_d2[caught_unsup].mean()), 2),
        "l2_stealth": round(float(l2_d2[stealth].mean()), 2),
        "l2_hard_fp": round(float(l2_d2[hard_fp].mean()), 2),
        "l2_legit": round(float(l2_d2[~f_m].mean()), 2),
        "amt_med_caught": round(float(np.median(amt_d2[caught_unsup])), 2),
        "amt_med_stealth": round(float(np.median(amt_d2[stealth])), 2),
        "amt_med_hard_fp": round(float(np.median(amt_d2[hard_fp])), 2),
        "amt_mean_hard_fp": round(float(amt_d2[hard_fp].mean()), 2),
    }
    print("\n=== 6. HARD CASES SUMMARY ===", flush=True)
    print(json.dumps(summary["hard_cases"], indent=2), flush=True)

    with open("results/final_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # =========================================================================
    # 7. GENERATE 4 CLEAN 300-DPI PUBLICATION FIGURES
    # =========================================================================
    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # --- FIGURE 1: ULB 48h Temporal Split & Overnight Fraud Concept Shift ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.55), dpi=300)
    b6 = (t // (6 * 3600)).astype(int)
    blk = pd.DataFrame({"b": b6, "y": y}).groupby("b")["y"].agg(["count", "sum", "mean"])
    x_pos = np.arange(len(blk))
    bar_cols = ["#4C78A8"] * 4 + ["#E45756"] * 4
    ax1.bar(x_pos, blk["count"] / 1000.0, color=bar_cols, alpha=0.45, width=0.68, label="Transactions (k)")
    ax1.axvline(3.5, color="#222222", linestyle="--", linewidth=1.1)
    ax1.text(1.5, 53.5, "Day 1 (Train)\n272 frauds", ha="center", fontsize=7.5, color="#2B547E", fontweight="bold")
    ax1.text(5.5, 53.5, "Day 2 (Test)\n201 frauds", ha="center", fontsize=7.5, color="#A82424", fontweight="bold")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["0-6", "6-12", "12-18", "18-24", "24-30", "30-36", "36-42", "42-48"], rotation=30)
    ax1.set_xlabel("Elapsed hour (48h window)")
    ax1.set_ylabel("Transactions (thousands)", color="#444444")
    ax1.set_ylim(0, 62)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x_pos, blk["mean"] * 100, color="#111111", marker="o", linewidth=1.6, markersize=4, label="Fraud rate (%)")
    ax1_r.set_ylabel("Fraud rate (%)", color="#111111")
    ax1_r.set_ylim(0, 0.65)
    ax1.set_title("(a) Diurnal cycle and chronological split")

    # Right panel: Top 6 shifted PCA features in frauds (Day 1 vs Day 2)
    f_d1_m = tr_df[tr_df["Class"] == 1][vcols].mean()
    f_d2_m = te_df[te_df["Class"] == 1][vcols].mean()
    top6 = (f_d2_m - f_d1_m).abs().sort_values(ascending=False).head(6).index.tolist()
    yp = np.arange(len(top6))
    ax2.barh(yp - 0.18, [f_d1_m[c] for c in top6], height=0.34, color="#4C78A8", label="Day 1 frauds")
    ax2.barh(yp + 0.18, [f_d2_m[c] for c in top6], height=0.34, color="#E45756", label="Day 2 frauds")
    ax2.axvline(0, color="#333333", linewidth=0.8)
    ax2.set_yticks(yp)
    ax2.set_yticklabels(top6)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean PCA coordinate (fraud class)")
    ax2.set_title("(b) Overnight fraud concept shift (Day 1 vs. Day 2)")
    ax2.legend(frameon=False, loc="lower left")
    ax2.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig("report/figures/fig1_ulb_split_and_drift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 2: PCY Candidate Pruning & LSH/NN Scalability ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.55), dpi=300)
    cols_p = {"A-Priori": "#2a78d6", "PCY": "#eb6834", "Multistage": "#1baf7a", "Multihash": "#eda100"}
    for nm, col in cols_p.items():
        ax1.plot(pcy_df["minsup_pct"], pcy_df[nm], marker="o", linewidth=1.6, markersize=4, color=col, label=nm)
    ax1.plot(pcy_df["minsup_pct"], pcy_df["A-Priori"] / 3.0, linestyle=":", color="#444444", linewidth=1.2, label="A-Priori / 3 (break-even)")
    ax1.plot(pcy_df["minsup_pct"], pcy_df["Frequent"], linestyle="--", color="#777777", linewidth=1.0, label="Frequent pairs")
    ax1.set_xscale("log")
    ax1.xaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5]))
    ax1.xaxis.set_major_formatter(FixedFormatter(["0.2", "0.5", "1", "2", "5"]))
    ax1.xaxis.set_minor_locator(FixedLocator([]))
    ax1.set_xlabel("Support threshold (%)")
    ax1.set_ylabel("Candidate pairs counted")
    ax1.set_title("(a) ULB tail-basket pruning (61 items, 144k rows)")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", ncol=2, loc="center", bbox_to_anchor=(0.48, 0.56), fontsize=6.4)

    ax2.plot(scale_df["N"] / 1000.0, scale_df["exact_s"], marker="s", linewidth=1.7, color="#333333", label="Exact kNN (BLAS brute)")
    ax2.plot(scale_df["N"] / 1000.0, scale_df["lsh_s"], marker="o", linewidth=1.7, color="#2a78d6", label="Indexed Numba LSH-kNN")
    ax2.plot(scale_df["N"] / 1000.0, scale_df["ae_inf_s"], marker="^", linewidth=1.7, color="#1baf7a", label="PyTorch AE scoring (O(1) in N)")
    ax2.set_xlabel("Indexed Day-1 transactions (thousands)")
    ax2.set_ylabel("Query time for 5,000 rows (s)")
    ax2.set_title("(b) 29D query scaling on real ULB data")
    ax2.grid(alpha=0.25)
    ax2.legend(frameon=False, loc="upper left", fontsize=7.0)
    plt.tight_layout()
    fig.savefig("report/figures/fig2_pcy_and_lsh_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 3: Day-2 Precision-Recall Curves & Scarce-Label (PU) Curve ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.65), dpi=300)
    curve_styles = [
        ("Tiny MLP (PyTorch)", "#d62728", "-", 1.9),
        ("Random Forest", "#ff7f0e", "--", 1.4),
        ("LSH-Kernel", "#1f77b4", "-", 1.6),
        ("Assoc. Rules", "#9467bd", "-.", 1.4),
        ("DBSCAN core-dist", "#2ca02c", "-", 1.4),
        ("Huber Autoencoder", "#17becf", "-", 1.6),
        ("LSH-kNN (unsup)", "#7f7f7f", ":", 1.3),
        ("MSE Autoencoder", "#bcbd22", ":", 1.2),
    ]
    for nm, col, ls, lw in curve_styles:
        p_c, r_c, _ = precision_recall_curve(y_d2, pr_curves[nm])
        ap_v = average_precision_score(y_d2, pr_curves[nm])
        ax1.plot(r_c, p_c, color=col, linestyle=ls, linewidth=lw, label=f"{nm} ({ap_v:.2f})")
    ax1.set_xlabel("Recall (Day 2 frauds)")
    ax1.set_ylabel("Precision")
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 1.02)
    ax1.set_title("(a) Precision-Recall on untouched Day 2")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="lower left", bbox_to_anchor=(0.01, 0.23), fontsize=6.0)

    # Right panel: Scarce-label PU curve
    ax2.errorbar(pu_df["known_frauds"], pu_df["mlp_pr"], yerr=pu_df["mlp_std"], marker="o", color="#d62728", linewidth=1.7, capsize=2.5, label="Tiny MLP (PyTorch)")
    ax2.errorbar(pu_df["known_frauds"], pu_df["lsh_ae_pr"], yerr=pu_df["lsh_ae_std"], marker="^", color="#1f77b4", linewidth=1.7, capsize=2.5, label="LSH-Kernel + Huber AE")
    ax2.errorbar(pu_df["known_frauds"], pu_df["lsh_k_pr"], yerr=pu_df["lsh_k_std"], marker="s", color="#17becf", linestyle="--", linewidth=1.4, capsize=2.5, label="LSH-Kernel only")
    ax2.errorbar(pu_df["known_frauds"], pu_df["lr_pr"], yerr=pu_df["lr_std"], marker="d", color="#7f7f7f", linestyle=":", linewidth=1.3, capsize=2.5, label="Logistic Reg (C=0.01)")
    ax2.axhline(average_precision_score(y_d2, ae_mean_score), color="#2ca02c", linestyle="-.", linewidth=1.1, label=f"Huber AE (0 labels: {average_precision_score(y_d2, ae_mean_score):.2f})")
    ax2.set_xlabel("Confirmed Day-1 frauds available (of 272)")
    ax2.set_ylabel("Day-2 PR-AUC (5-seed mean)")
    ax2.set_title("(b) Scarce-label (PU) chargeback-delay test")
    ax2.set_ylim(0, 0.90)
    ax2.grid(alpha=0.25)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="lower right", bbox_to_anchor=(0.99, 0.14), fontsize=6.3)
    plt.tight_layout()
    fig.savefig("report/figures/fig3_pr_curves_and_pu.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 4: Hard & Noisy Day-2 Cases Geometry (Why Unsupervised Hits a Precision Wall) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.55), dpi=300)
    # Sample 4,000 typical legit points for background scatter
    leg_bg = rng.choice(np.where((~f_m) & (~hard_fp))[0], size=4000, replace=False)
    ax1.scatter(np.log1p(amt_d2[leg_bg]), l2_d2[leg_bg], s=4, alpha=0.22, color="#aaaaaa", label="Typical legit")
    ax1.scatter(np.log1p(amt_d2[hard_fp]), l2_d2[hard_fp], s=10, alpha=0.55, color="#ff7f0e", marker="x", label=f"Hard legit FPs (n={hard_fp.sum()})")
    ax1.scatter(np.log1p(amt_d2[caught_unsup]), l2_d2[caught_unsup], s=16, alpha=0.85, color="#1f77b4", label=f"Caught frauds (n={caught_unsup.sum()})")
    ax1.scatter(np.log1p(amt_d2[stealth]), l2_d2[stealth], s=18, alpha=0.90, color="#d62728", marker="^", label=f"Stealth missed (n={stealth.sum()})")
    ax1.set_xlabel("log(1 + Amount in EUR)")
    ax1.set_ylabel("Standardized 29D L2 norm")
    ax1.set_ylim(0, 76)
    ax1.set_title("(a) Unsupervised blind spot: stealth vs. legit outliers")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper right", fontsize=6.1)
    ax1.grid(alpha=0.25)

    # Right panel: Huber AE vs Tiny MLP on Day 2 (showing how supervised direction separates what unsupervised distance cannot!)
    ax2.scatter(ae_mean_score[leg_bg], mlp_mean_score[leg_bg], s=4, alpha=0.20, color="#aaaaaa", label="Typical legit")
    ax2.scatter(ae_mean_score[hard_fp], mlp_mean_score[hard_fp], s=10, alpha=0.55, color="#ff7f0e", marker="x", label="Hard legit FPs")
    ax2.scatter(ae_mean_score[caught_unsup], mlp_mean_score[caught_unsup], s=16, alpha=0.85, color="#1f77b4", label="Caught frauds")
    ax2.scatter(ae_mean_score[stealth], mlp_mean_score[stealth], s=18, alpha=0.90, color="#d62728", marker="^", label="Stealth missed (unsup)")
    ax2.set_xlabel("Huber Autoencoder L1 error (unsupervised)")
    ax2.set_ylabel("Tiny MLP probability (supervised)")
    ax2.set_xlim(0, min(float(np.percentile(ae_mean_score, 99.8)), 8.0))
    ax2.set_ylim(-0.03, 1.05)
    ax2.set_title("(b) AE error vs. MLP score on Day 2")
    ax2.grid(alpha=0.25)
    plt.tight_layout(w_pad=2.0)
    fig.savefig("report/figures/fig4_hard_cases_geometry.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\nAll 4 figures saved to report/figures/ and all CSV/JSON tables saved to results/!", flush=True)


if __name__ == "__main__":
    main()
