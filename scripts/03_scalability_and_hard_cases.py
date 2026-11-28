"""
Deep analysis of ULB real-world fraud challenges:
  1. Data cleaning & concept drift (Day 1 -> Day 2) + burst-leakage test (Random vs. Chronological split)
  2. Scalability wall benchmark: Exact kNN vs. Indexed Numba LSH-kNN vs. Custom iForest / EIF
  3. Semi-supervised LSH-Graph Personalized PageRank (PU scarce labels) on REAL ULB
  4. Hard / noisy cases error analysis (missed frauds vs. high-scoring legitimate outliers)
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, os.path.abspath("src"))
from algorithms import ScalableRandomHyperplaneLSH, CustomIsolationForest


def main():
    df = pd.read_parquet("data_real/ulb_cleaned.parquet")
    vcols = [f"V{i}" for i in range(1, 29)]
    X_all_raw = np.column_stack([df[vcols].to_numpy(dtype=np.float64), np.log1p(df["Amount"].to_numpy(dtype=np.float64))])
    y_all = df["Class"].to_numpy()
    t_all = df["Time"].to_numpy()
    amt_all = df["Amount"].to_numpy()

    d1 = t_all < 86400
    print("=== 1. TEMPORAL STRUCTURE, BURSTS & CONCEPT DRIFT ===")
    ft = t_all[y_all == 1]
    gaps = np.diff(ft)
    print(f"Total clean rows={len(df)}, frauds={y_all.sum()} ({y_all.mean()*100:.4f}%)")
    print(f"Amount == 0 rows: {(amt_all==0).sum()} (frauds: {y_all[amt_all==0].sum()})")
    print(f"Fraud bursts: {(gaps<60).sum()}/{len(gaps)} consecutive frauds within 60s, {(gaps<300).sum()}/{len(gaps)} within 5 min (median gap={np.median(gaps):.1f}s)")

    f_d1 = df[d1 & (df["Class"] == 1)][vcols].mean()
    f_d2 = df[~d1 & (df["Class"] == 1)][vcols].mean()
    drift = pd.DataFrame({"Day1_fraud": f_d1, "Day2_fraud": f_d2, "diff": f_d2 - f_d1, "abs": (f_d2 - f_d1).abs()})
    print("Top 6 shifted PCA features for fraud (Day 1 -> Day 2):")
    print(drift.sort_values("abs", ascending=False).head(6).round(3).to_string())

    # Compare Random 50/50 split vs Chronological Day1->Day2 split!
    print("\n=== 2. SPLIT LEAKAGE CHECK: RANDOM 50/50 VS CHRONOLOGICAL DAY1 -> DAY2 ===")
    sss = StratifiedShuffleSplit(n_splits=1, test_size=int((~d1).sum()), random_state=42)
    r_tr, r_te = next(sss.split(X_all_raw, y_all))

    for split_name, tr_idx, te_idx in [
        ("Random 50/50 (LEAKS BURSTS!)", r_tr, r_te),
        ("Chronological Day1 -> Day2", np.where(d1)[0], np.where(~d1)[0]),
    ]:
        sc = StandardScaler().fit(X_all_raw[tr_idx])
        Xtr, Xte = sc.transform(X_all_raw[tr_idx]), sc.transform(X_all_raw[te_idx])
        ytr, yte = y_all[tr_idx], y_all[te_idx]

        # Test LSH-kNN, Custom iForest, LogReg, HistGBDT
        lsh = ScalableRandomHyperplaneLSH(n_tables=12, n_planes=12, seed=42).fit(Xtr)
        s_lsh, _, _ = lsh.query_knn(Xte, k=10, max_candidates_per_query=6000)
        s_if = CustomIsolationForest(n_trees=200, max_samples=256, extension_level=0, seed=42).fit(Xtr).anomaly_score(Xte)
        s_eif = CustomIsolationForest(n_trees=200, max_samples=256, extension_level=28, seed=42).fit(Xtr).anomaly_score(Xte)
        s_gb = HistGradientBoostingClassifier(max_depth=5, max_iter=200, learning_rate=0.05, random_state=42).fit(Xtr, ytr).predict_proba(Xte)[:, 1]

        print(f"\n  [{split_name}] (test frauds={yte.sum()})")
        for mname, s in [("LSH-kNN", s_lsh), ("iForest(256)", s_if), ("EIF(256)", s_eif), ("HistGBDT", s_gb)]:
            print(f"    {mname:14s}: ROC={roc_auc_score(yte, s):.4f} | PR-AUC={average_precision_score(yte, s):.4f}")

    # 3. Scalability benchmark (N_index = 10k, 25k, 50k, 100k, 144k; query = 5,000 Day-2 rows)
    print("\n=== 3. SCALABILITY BENCHMARK (29D REAL DATA, 5,000 QUERIES) ===")
    sc_d1 = StandardScaler().fit(X_all_raw[d1])
    X_d1 = sc_d1.transform(X_all_raw[d1])
    X_d2 = sc_d1.transform(X_all_raw[~d1])
    y_d1 = y_all[d1]
    y_d2 = y_all[~d1]

    rng = np.random.default_rng(42)
    q_idx = rng.choice(len(X_d2), size=5000, replace=False)
    Xq = X_d2[q_idx]
    # Warm up Numba (LSH + iForest + EIF) so JIT compilation isn't measured in timing loop
    ScalableRandomHyperplaneLSH(n_tables=12, n_planes=12, seed=42).fit(X_d1[:2000]).query_knn(Xq[:100], k=10)
    CustomIsolationForest(n_trees=4, max_samples=32, extension_level=0, seed=42).fit(X_d1[:200]).anomaly_score(Xq[:20])
    CustomIsolationForest(n_trees=4, max_samples=32, extension_level=28, seed=42).fit(X_d1[:200]).anomaly_score(Xq[:20])

    scale_rows = []
    for n_idx in [10000, 25000, 50000, 100000, len(X_d1)]:
        X_sub = X_d1[:n_idx]

        t0 = time.perf_counter()
        nn_ex = NearestNeighbors(n_neighbors=10, algorithm="brute", n_jobs=-1).fit(X_sub)
        d_ex, i_ex = nn_ex.kneighbors(Xq)
        t_ex = time.perf_counter() - t0

        t0 = time.perf_counter()
        lsh = ScalableRandomHyperplaneLSH(n_tables=12, n_planes=12, seed=42).fit(X_sub)
        s_lsh, i_lsh, c_lsh = lsh.query_knn(Xq, k=10, max_candidates_per_query=6000)
        t_lsh = time.perf_counter() - t0
        rec10 = float(np.mean([len(set(i_lsh[j]) & set(i_ex[j])) / 10.0 for j in range(len(Xq))]))

        t0 = time.perf_counter()
        if_m = CustomIsolationForest(n_trees=200, max_samples=256, extension_level=0, seed=42).fit(X_sub)
        _ = if_m.anomaly_score(Xq)
        t_if = time.perf_counter() - t0

        t0 = time.perf_counter()
        eif_m = CustomIsolationForest(n_trees=200, max_samples=256, extension_level=28, seed=42).fit(X_sub)
        _ = eif_m.anomaly_score(Xq)
        t_eif = time.perf_counter() - t0

        row = {
            "n_index": n_idx,
            "exact_knn_s": round(t_ex, 3),
            "lsh_knn_s": round(t_lsh, 3),
            "lsh_speedup": round(t_ex / max(t_lsh, 1e-6), 2),
            "lsh_recall10": round(rec10, 3),
            "lsh_avg_cands": round(float(c_lsh.mean()), 1),
            "iforest_s": round(t_if, 3),
            "eif_s": round(t_eif, 3),
        }
        scale_rows.append(row)
        print(
            f"  N={n_idx:6d} | Exact={t_ex:5.2f}s | LSH={t_lsh:5.2f}s ({t_ex/t_lsh:4.1f}x, Rec@10={rec10:.3f}, cands={c_lsh.mean():.0f}) | "
            f"iForest={t_if:4.2f}s | EIF={t_eif:4.2f}s"
        )
    pd.DataFrame(scale_rows).to_csv("results/ulb_scalability.csv", index=False)

    # 4. Semi-supervised LSH-Graph Personalized PageRank / Label Propagation on REAL ULB (Day 1 -> Day 2, scarce frauds!)
    print("\n=== 4. SCARCE-LABEL (PU) TEST ON REAL ULB: LSH-kNN GRAPH PROPAGATION VS LOGREG / GBDT ===")
    # For each Day-2 test point, use its LSH top-k neighbors in Day-1 (already computed!) to compute Gaussian-weighted fraud affinity!
    lsh_full = ScalableRandomHyperplaneLSH(n_tables=12, n_planes=12, seed=42).fit(X_d1)
    s_lsh_d2, nbrs_d2, _ = lsh_full.query_knn(X_d2, k=15, max_candidates_per_query=6000)
    # Compute exact Euclidean distances to those k=15 LSH neighbors
    k_g = 15
    valid = nbrs_d2 >= 0
    safe_nbrs = np.where(valid, nbrs_d2, 0)
    diffs = X_d1[safe_nbrs] - X_d2[:, None, :]
    d2_dists = np.sqrt(np.sum(diffs * diffs, axis=2))
    sigma = float(np.median(d2_dists[valid]))
    weights = np.where(valid, np.exp(-(d2_dists ** 2) / (2.0 * sigma ** 2)), 0.0)
    w_sum = np.maximum(weights.sum(axis=1), 1e-12)

    d1_fraud_idx = np.where(y_d1 == 1)[0]
    for n_known in [15, 50, 100, len(d1_fraud_idx)]:
        rng_p = np.random.default_rng(42)
        known = rng_p.choice(d1_fraud_idx, size=n_known, replace=False) if n_known < len(d1_fraud_idx) else d1_fraud_idx
        y_pu = np.zeros(len(y_d1), dtype=np.float64)
        y_pu[known] = 1.0

        # 1-hop LSH-kNN kernel propagation (fraud density among LSH neighbors)
        lsh_kernel_score = (weights * y_pu[safe_nbrs]).sum(axis=1) / w_sum
        # Combine LSH-kNN isolation distance + LSH-kNN fraud neighbor kernel (hybrid!)
        comb = (
            0.5 * pd.Series(s_lsh_d2).rank(pct=True).to_numpy()
            + 0.5 * pd.Series(lsh_kernel_score).rank(pct=True).to_numpy()
        )
        # PU baselines
        lr_pu = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X_d1, y_pu.astype(int))
        p_lr = lr_pu.predict_proba(X_d2)[:, 1]
        gb_pu = HistGradientBoostingClassifier(max_depth=4, max_iter=150, random_state=42).fit(X_d1, y_pu.astype(int))
        p_gb = gb_pu.predict_proba(X_d2)[:, 1]

        print(
            f"  Known Day-1 frauds = {n_known:3d}/{len(d1_fraud_idx)} | "
            f"LSH-Kernel PR={average_precision_score(y_d2, lsh_kernel_score):.4f} (ROC={roc_auc_score(y_d2, lsh_kernel_score):.4f}) | "
            f"LogReg-PU PR={average_precision_score(y_d2, p_lr):.4f} | GBDT-PU PR={average_precision_score(y_d2, p_gb):.4f}"
        )

    # 5. Hard / Noisy Cases Analysis on Day 2!
    print("\n=== 5. HARD & NOISY CASES ON DAY 2 ===")
    s_if_d2 = CustomIsolationForest(n_trees=200, max_samples=256, extension_level=0, seed=42).fit(X_d1).anomaly_score(X_d2)
    s_eif_d2 = CustomIsolationForest(n_trees=200, max_samples=256, extension_level=28, seed=42).fit(X_d1).anomaly_score(X_d2)
    top1pct = int(round(0.01 * len(X_d2)))  # ~1,390 alerts
    in_lsh = np.zeros(len(y_d2), dtype=bool); in_lsh[np.argsort(s_lsh_d2)[::-1][:top1pct]] = True
    in_if = np.zeros(len(y_d2), dtype=bool); in_if[np.argsort(s_if_d2)[::-1][:top1pct]] = True
    in_eif = np.zeros(len(y_d2), dtype=bool); in_eif[np.argsort(s_eif_d2)[::-1][:top1pct]] = True

    f_mask = y_d2 == 1
    l2_d2 = np.linalg.norm(X_d2, axis=1)
    print(f"Day-2 frauds (n={f_mask.sum()}) caught in top 1% ({top1pct} alerts):")
    print(f"  LSH-kNN: {in_lsh[f_mask].sum()} | iForest: {in_if[f_mask].sum()} | EIF: {in_eif[f_mask].sum()}")
    print(f"  Caught by ANY of (LSH, iForest, EIF): {(in_lsh | in_if | in_eif)[f_mask].sum()} | Caught by ALL three: {(in_lsh & in_if & in_eif)[f_mask].sum()}")
    print(f"  Missed by ALL three (hard stealth frauds): {(~(in_lsh | in_if | in_eif))[f_mask].sum()}")

    caught_all = f_mask & (in_lsh & in_if & in_eif)
    missed_all = f_mask & (~(in_lsh | in_if | in_eif))
    hard_fp = (~f_mask) & (in_lsh & in_if & in_eif)
    print(f"  Mean L2 norm | Caught frauds: {l2_d2[caught_all].mean():.2f} | Stealth missed frauds: {l2_d2[missed_all].mean():.2f} | Hard legit FPs (flagged by all 3, n={hard_fp.sum()}): {l2_d2[hard_fp].mean():.2f} | Typical legit: {l2_d2[~f_mask].mean():.2f}")
    print(f"  Median Amount | Caught frauds: ${amt_all[~d1][caught_all].mean():.2f} (med ${np.median(amt_all[~d1][caught_all]):.2f}) | Missed frauds: ${amt_all[~d1][missed_all].mean():.2f} (med ${np.median(amt_all[~d1][missed_all]):.2f}) | Hard legit FPs: ${amt_all[~d1][hard_fp].mean():.2f} (med ${np.median(amt_all[~d1][hard_fp]):.2f})")


if __name__ == "__main__":
    main()
