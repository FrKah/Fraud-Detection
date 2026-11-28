"""
Fast 5-seed verification on real ULB Day 1 -> Day 2:
  1. Scarce-label (Positive-Unlabeled) regime: LSH-Kernel vs. LSH-Kernel+iForest Hybrid
     vs. Regularized LogReg vs. Regularized HistGBDT
  2. Does adding unsupervised course anomaly scores help strong supervised models (LogReg, HistGBDT, RF)?
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

sys.path.insert(0, os.path.abspath("src"))
from algorithms import ScalableRandomHyperplaneLSH, CustomIsolationForest, custom_kmeans_scalable, kmeans_nearest_dist


def main():
    df = pd.read_parquet("data_real/ulb_cleaned.parquet")
    vcols = [f"V{i}" for i in range(1, 29)]
    X_raw = np.column_stack([df[vcols].to_numpy(dtype=np.float64), np.log1p(df["Amount"].to_numpy(dtype=np.float64))])
    y = df["Class"].to_numpy()
    d1 = (df["Time"] < 86400).to_numpy()

    sc = StandardScaler().fit(X_raw[d1])
    Xtr, Xte = sc.transform(X_raw[d1]), sc.transform(X_raw[~d1])
    ytr, yte = y[d1], y[~d1]

    # Build LSH index + iForest + K-Means once on Day 1
    lsh = ScalableRandomHyperplaneLSH(n_tables=12, n_planes=12, seed=42).fit(Xtr)
    s_lsh_te, nbrs_te, _ = lsh.query_knn(Xte, k=15, max_candidates_per_query=6000)
    s_if_te = CustomIsolationForest(n_trees=200, max_samples=1024, extension_level=0, seed=42).fit(Xtr).anomaly_score(Xte)
    s_if_rank = pd.Series(s_if_te).rank(pct=True).to_numpy()

    valid = nbrs_te >= 0
    safe_n = np.where(valid, nbrs_te, 0)
    diffs = Xtr[safe_n] - Xte[:, None, :]
    dists = np.sqrt(np.sum(diffs * diffs, axis=2))
    sigma = float(np.median(dists[valid]))
    w = np.where(valid, np.exp(-(dists ** 2) / (2.0 * sigma ** 2)), 0.0)
    w_sum = np.maximum(w.sum(axis=1), 1e-12)

    d1_f = np.where(ytr == 1)[0]
    print("=== 1. 5-SEED SCARCE-LABEL (PU) ON REAL ULB (Day 1 -> Day 2, PR-AUC) ===", flush=True)
    for n_known in [15, 30, 50, 100, len(d1_f)]:
        k_prs, hyb_prs, lr_prs, gb_prs = [], [], [], []
        k_rocs, hyb_rocs, lr_rocs, gb_rocs = [], [], [], []
        seeds = [42] if n_known == len(d1_f) else [0, 1, 2, 3, 4]
        for sd in seeds:
            rng = np.random.default_rng(sd)
            known = rng.choice(d1_f, size=n_known, replace=False) if n_known < len(d1_f) else d1_f
            y_pu = np.zeros(len(ytr), dtype=int)
            y_pu[known] = 1

            sc_k = (w * y_pu[safe_n]).sum(axis=1) / w_sum
            # Hybrid: LSH-Kernel (known fraud patterns) + scaled unsupervised iForest (novel fraud patterns!)
            sc_hyb = sc_k + 0.15 * np.maximum(s_if_te - 0.5, 0.0)

            lr = LogisticRegression(class_weight="balanced", C=0.01, max_iter=1000).fit(Xtr, y_pu)
            p_lr = lr.predict_proba(Xte)[:, 1]
            gb = HistGradientBoostingClassifier(
                max_depth=3, max_iter=150, learning_rate=0.03, l2_regularization=2.0, class_weight="balanced", random_state=sd
            ).fit(Xtr, y_pu)
            p_gb = gb.predict_proba(Xte)[:, 1]

            k_prs.append(average_precision_score(yte, sc_k)); k_rocs.append(roc_auc_score(yte, sc_k))
            hyb_prs.append(average_precision_score(yte, sc_hyb)); hyb_rocs.append(roc_auc_score(yte, sc_hyb))
            lr_prs.append(average_precision_score(yte, p_lr)); lr_rocs.append(roc_auc_score(yte, p_lr))
            gb_prs.append(average_precision_score(yte, p_gb)); gb_rocs.append(roc_auc_score(yte, p_gb))

        print(
            f"  Known={n_known:3d}/272 | "
            f"LSH-Kernel PR={np.mean(k_prs):.3f}+/-{np.std(k_prs):.3f} (ROC={np.mean(k_rocs):.3f}) | "
            f"LSH-Kernel+iF PR={np.mean(hyb_prs):.3f}+/-{np.std(hyb_prs):.3f} (ROC={np.mean(hyb_rocs):.3f}) | "
            f"LogReg(C=.01) PR={np.mean(lr_prs):.3f}+/-{np.std(lr_prs):.3f} | "
            f"HistGBDT PR={np.mean(gb_prs):.3f}+/-{np.std(gb_prs):.3f}",
            flush=True,
        )

    print("\n=== 2. SUPERVISED + UNSUPERVISED COURSE/iFOREST FEATURES (Day 1 -> Day 2) ===", flush=True)
    s_lsh_tr, _, _ = lsh.query_knn(Xtr, k=15, exclude_self=True, max_candidates_per_query=6000)
    if_m = CustomIsolationForest(n_trees=200, max_samples=1024, extension_level=0, seed=42).fit(Xtr)
    s_if_tr = if_m.anomaly_score(Xtr)
    tr_lab, cents = custom_kmeans_scalable(Xtr, k=8, seed=42)
    _, km_d_tr = kmeans_nearest_dist(Xtr, cents)
    _, km_d_te = kmeans_nearest_dist(Xte, cents)
    l2_tr = np.linalg.norm(Xtr, axis=1)
    l2_te = np.linalg.norm(Xte, axis=1)

    Xtr_aug = np.column_stack([Xtr, s_lsh_tr, s_if_tr, km_d_tr, l2_tr])
    Xte_aug = np.column_stack([Xte, s_lsh_te, s_if_te, km_d_te, l2_te])
    sc_a = StandardScaler().fit(Xtr_aug)
    Xtr_as, Xte_as = sc_a.transform(Xtr_aug), sc_a.transform(Xte_aug)

    for label, model_fn in [
        ("LogReg(C=0.01, bal)", lambda: LogisticRegression(class_weight="balanced", C=0.01, max_iter=1000)),
        ("HistGBDT(d=3, bal)", lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.03, l2_regularization=1.0, class_weight="balanced", random_state=42)),
        ("RandomForest(200, d=12)", lambda: RandomForestClassifier(n_estimators=200, max_depth=12, n_jobs=-1, random_state=42)),
    ]:
        m_raw = model_fn().fit(Xtr, ytr)
        p_raw = m_raw.predict_proba(Xte)[:, 1]
        m_aug = model_fn().fit(Xtr_as, ytr)
        p_aug = m_aug.predict_proba(Xte_as)[:, 1]
        print(
            f"  {label:24s} | Raw: ROC={roc_auc_score(yte, p_raw):.4f} PR={average_precision_score(yte, p_raw):.4f} | "
            f"+Unsup: ROC={roc_auc_score(yte, p_aug):.4f} PR={average_precision_score(yte, p_aug):.4f} "
            f"(dPR={average_precision_score(yte, p_aug)-average_precision_score(yte, p_raw):+.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
