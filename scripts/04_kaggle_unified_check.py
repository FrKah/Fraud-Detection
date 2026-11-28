"""
Apples-to-apples benchmark on the original 10k Kaggle synthetic dataset
(credit_card_fraud_cleaned.csv) using the EXACT same metric suite and
strict out-of-sample split (70/30 stratified, seed=42, matching Person 3),
so Kaggle (synthetic) vs. ULB (real) can be compared cleanly side by side.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.abspath("src"))
from algorithms import (
    custom_kmeans_scalable,
    kmeans_nearest_dist,
    fit_cure_representatives,
    score_cure_out_of_sample,
    ScalableRandomHyperplaneLSH,
    CustomIsolationForest,
)


def eval_row(name, y_true, amounts, scores):
    n_pos = int(y_true.sum())
    order = np.argsort(scores)[::-1]
    top_pos = order[:n_pos]
    top5 = order[: max(1, int(round(0.05 * len(y_true))))]
    roc = roc_auc_score(y_true, scores)
    pr = average_precision_score(y_true, scores)
    p_pos = float(y_true[top_pos].mean())
    r5 = float(y_true[top5].sum() / n_pos)
    dr5 = float(amounts[top5][y_true[top5] == 1].sum() / max(amounts[y_true == 1].sum(), 1e-9))
    print(f"{name:36s} | ROC={roc:.4f} | PR={pr:.4f} | P@F={p_pos:.3f} | R@5%={r5:.3f} | $R@5%={dr5:.3f}")
    return {"method": name, "roc_auc": round(roc, 4), "pr_auc": round(pr, 4), "p_at_n_fraud": round(p_pos, 4), "r_at_5pct": round(r5, 4), "dollar_r_5pct": round(dr5, 4)}


def main():
    df = pd.read_csv("data/credit_card_fraud_cleaned.csv")
    y = df["is_fraud"].to_numpy()
    amt = df["amount"].to_numpy()

    # Frederic's 7 numeric features
    f7 = ["amount", "transaction_hour", "device_trust_score", "velocity_last_24h", "foreign_transaction", "location_mismatch", "cardholder_age"]
    X_raw = df[f7].to_numpy(dtype=np.float64)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr, te = next(sss.split(X_raw, y))
    sc = StandardScaler().fit(X_raw[tr])
    Xtr, Xte = sc.transform(X_raw[tr]), sc.transform(X_raw[te])
    ytr, yte, ate = y[tr], y[te], amt[te]

    print(f"=== KAGGLE 10k (70/30 Stratified Out-of-Sample: train={len(tr)}, test={len(te)}, test_frauds={yte.sum()}) ===")
    rows = []

    # L2 norm baseline
    rows.append(eval_row("L2 Norm (7D)", yte, ate, np.linalg.norm(Xte, axis=1)))

    # K-Means (k=7)
    _, cents = custom_kmeans_scalable(Xtr, k=7, seed=42)
    _, km_d = kmeans_nearest_dist(Xte, cents)
    rows.append(eval_row("K-Means (k=7, nearest-cent dist)", yte, ate, km_d))

    # CURE (n_sub=2000, k=7, r=5, a=0.5)
    rng = np.random.default_rng(42)
    sub = rng.choice(len(Xtr), size=2000, replace=False)
    reps, rcids, _ = fit_cure_representatives(Xtr[sub], n_clusters=7, n_reps=5, shrink=0.5)
    _, cure_d = score_cure_out_of_sample(Xte, reps, rcids)
    rows.append(eval_row("CURE (n_sub=2k, k=7, r=5, a=0.5)", yte, ate, cure_d))

    # DBSCAN core distance (eps=1.3, min_samples=10 on 7D)
    db = DBSCAN(eps=1.3, min_samples=10).fit(Xtr)
    cores = Xtr[db.core_sample_indices_]
    d_core, _ = NearestNeighbors(n_neighbors=1).fit(cores).kneighbors(Xte)
    rows.append(eval_row("DBSCAN core-dist (eps=1.3)", yte, ate, d_core.ravel()))

    # Indexed LSH-kNN (b=10, r=10, k=10)
    lsh = ScalableRandomHyperplaneLSH(n_tables=10, n_planes=10, seed=42).fit(Xtr)
    lsh_s, _, _ = lsh.query_knn(Xte, k=10)
    rows.append(eval_row("LSH-kNN (b=10, r=10, k=10)", yte, ate, lsh_s))

    # Custom iForest & EIF
    if_s = CustomIsolationForest(n_trees=200, max_samples=256, extension_level=0, seed=42).fit(Xtr).anomaly_score(Xte)
    rows.append(eval_row("Custom iForest (axis, psi=256)", yte, ate, if_s))

    eif_s = CustomIsolationForest(n_trees=200, max_samples=256, extension_level=6, seed=42).fit(Xtr).anomaly_score(Xte)
    rows.append(eval_row("Custom EIF (full hyperplanes, 256)", yte, ate, eif_s))

    # LOF novelty
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Xtr)
    rows.append(eval_row("LOF novelty (k=20)", yte, ate, -lof.decision_function(Xte)))

    # Rank fusion (LSH + iForest)
    rf_s = 0.5 * pd.Series(lsh_s).rank(pct=True).to_numpy() + 0.5 * pd.Series(if_s).rank(pct=True).to_numpy()
    rows.append(eval_row("RankFusion: LSH-kNN + iForest", yte, ate, rf_s))

    # Supervised references
    lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Xtr, ytr)
    rows.append(eval_row("Supervised Ref: LogisticReg", yte, ate, lr.predict_proba(Xte)[:, 1]))
    gb = HistGradientBoostingClassifier(max_depth=5, max_iter=200, random_state=42).fit(Xtr, ytr)
    rows.append(eval_row("Supervised Ref: HistGBDT", yte, ate, gb.predict_proba(Xte)[:, 1]))

    # Exact synthetic 3-of-6 rule check on test
    r_te = (
        (df.iloc[te]["transaction_hour"] <= 3).astype(int)
        + (df.iloc[te]["device_trust_score"] < 40).astype(int)
        + (df.iloc[te]["velocity_last_24h"] >= 5).astype(int)
        + df.iloc[te]["foreign_transaction"]
        + df.iloc[te]["location_mismatch"]
        + (df.iloc[te]["amount"] > 900).astype(int)
    ).to_numpy()
    rows.append(eval_row("Diagnostic: 3-of-6 rule (exact)", yte, ate, (r_te >= 3).astype(float)))

    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rows).to_csv("results/kaggle_benchmark_results.csv", index=False)
    print("Saved results/kaggle_benchmark_results.csv")


if __name__ == "__main__":
    main()
