"""
Comprehensive benchmark of all course-taught methods and beyond-course methods
on the real ULB European Credit Card Fraud dataset (284,807 raw -> deduplicated),
using a strict chronological Train -> Test split (no future leakage, no burst leakage).
"""

import os
import sys
import time
import json
import math
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.metrics import roc_auc_score, average_precision_score, davies_bouldin_score, silhouette_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.abspath("src"))
from algorithms import (
    custom_kmeans_scalable,
    kmeans_nearest_dist,
    fit_cure_representatives,
    score_cure_out_of_sample,
    apriori_pairs,
    pcy_pairs,
    apriori,
    son_apriori,
    ScalableRandomHyperplaneLSH,
    CustomIsolationForest,
)


def load_and_clean_ulb():
    if os.path.exists("data_real/ulb_cleaned.parquet"):
        df = pd.read_parquet("data_real/ulb_cleaned.parquet")
        return df, None

    if os.path.exists("data_real/creditcard.csv"):
        df = pd.read_csv("data_real/creditcard.csv")
    elif os.path.exists("data_real/ulb_42175.parquet"):
        df = pd.read_parquet("data_real/ulb_42175.parquet")
    else:
        raise FileNotFoundError("No ULB dataset found in data_real/")

    cls_col = "Class" if "Class" in df.columns else df.columns[-1]
    df["Class"] = (
        df[cls_col].astype(str).str.replace("'", "", regex=False).str.replace('"', "", regex=False).astype(float).astype(int)
    )
    if cls_col != "Class":
        df = df.drop(columns=[cls_col])

    raw_n = len(df)
    raw_f = int(df["Class"].sum())
    dup_mask = df.duplicated(keep="first")
    dup_n = int(dup_mask.sum())
    dup_f = int(df.loc[dup_mask, "Class"].sum())

    df = df[~dup_mask].sort_values("Time", kind="mergesort").reset_index(drop=True)
    df.to_parquet("data_real/ulb_cleaned.parquet", index=False)
    info = {
        "raw_n": raw_n,
        "raw_frauds": raw_f,
        "dup_rows": dup_n,
        "dup_frauds": dup_f,
        "clean_n": len(df),
        "clean_frauds": int(df["Class"].sum()),
        "zero_amt_rows": int((df["Amount"] == 0).sum()),
        "zero_amt_frauds": int(df.loc[df["Amount"] == 0, "Class"].sum()),
    }
    return df, info


def eval_ranking(name, y_true, amounts, scores, extra=None):
    n_pos = int(y_true.sum())
    n_tot = len(y_true)
    roc = roc_auc_score(y_true, scores)
    pr = average_precision_score(y_true, scores)

    order = np.argsort(scores)[::-1]
    top_pos = order[:n_pos]
    p_at_pos = float(y_true[top_pos].mean())

    k_05pct = max(1, int(round(0.005 * n_tot)))   # Top 0.5% alert budget (~425-700 reviews)
    k_1pct = max(1, int(round(0.010 * n_tot)))    # Top 1.0% alert budget
    k_5pct = max(1, int(round(0.050 * n_tot)))    # Top 5.0% alert budget

    top_05 = order[:k_05pct]
    top_1 = order[:k_1pct]
    top_5 = order[:k_5pct]

    r_05 = float(y_true[top_05].sum() / n_pos)
    p_05 = float(y_true[top_05].mean())
    r_1 = float(y_true[top_1].sum() / n_pos)
    p_1 = float(y_true[top_1].mean())
    r_5 = float(y_true[top_5].sum() / n_pos)
    total_stolen = float(amounts[y_true == 1].sum())
    dollar_r_1 = float(amounts[top_1][y_true[top_1] == 1].sum() / max(total_stolen, 1e-9))
    dollar_r_5 = float(amounts[top_5][y_true[top_5] == 1].sum() / max(total_stolen, 1e-9))

    row = {
        "method": name,
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
        "p_at_n_fraud": round(p_at_pos, 4),
        "p_at_0.5pct": round(p_05, 4),
        "r_at_0.5pct": round(r_05, 4),
        "p_at_1pct": round(p_1, 4),
        "r_at_1pct": round(r_1, 4),
        "r_at_5pct": round(r_5, 4),
        "dollar_r_1pct": round(dollar_r_1, 4),
        "dollar_r_5pct": round(dollar_r_5, 4),
    }
    if extra:
        row.update(extra)
    print(
        f"{name:38s} | ROC={roc:.4f} | PR={pr:.4f} | P@F={p_at_pos:.3f} | "
        f"R@0.5%={r_05:.3f} (P={p_05:.3f}) | R@1%={r_1:.3f} ($R={dollar_r_1:.3f}) | R@5%={r_5:.3f}"
    )
    return row


def make_tail_baskets(df_train, df_test, vcols, q_lo=0.025, q_hi=0.975):
    """
    Build sparse extreme-tail transaction baskets strictly from Train quantiles.
    An item Vi_low or Vi_high is added only if Vi falls outside [q_lo, q_hi],
    yielding high-cardinality (~60 items) sparse baskets ideal for PCY / Multistage / SON.
    """
    lo = df_train[vcols].quantile(q_lo)
    hi = df_train[vcols].quantile(q_hi)
    amt_hi = df_train["Amount"].quantile(0.95)
    amt_vhi = df_train["Amount"].quantile(0.99)

    vocab = []
    for c in vcols:
        vocab.append(f"{c}_low")
        vocab.append(f"{c}_high")
    vocab += ["amt_zero", "amt_high", "amt_vhigh", "night", "FRAUD"]
    ids = {name: idx for idx, name in enumerate(vocab)}
    fraud_id = ids["FRAUD"]

    def convert(df_part, include_fraud=False):
        n = len(df_part)
        V = df_part[vcols].to_numpy()
        lo_arr = lo.to_numpy()[None, :]
        hi_arr = hi.to_numpy()[None, :]
        low_mask = V < lo_arr
        high_mask = V > hi_arr
        amt = df_part["Amount"].to_numpy()
        hr = ((df_part["Time"].to_numpy() // 3600) % 24).astype(int)
        cls = df_part["Class"].to_numpy()

        baskets = []
        for i in range(n):
            b = []
            # fast bit scan over 28 cols
            lm = np.flatnonzero(low_mask[i])
            for j in lm:
                b.append(2 * int(j))
            hm = np.flatnonzero(high_mask[i])
            for j in hm:
                b.append(2 * int(j) + 1)
            if amt[i] == 0.0:
                b.append(ids["amt_zero"])
            elif amt[i] > amt_vhi:
                b.append(ids["amt_vhigh"])
            elif amt[i] > amt_hi:
                b.append(ids["amt_high"])
            if hr[i] <= 5:
                b.append(ids["night"])
            if include_fraud and cls[i] == 1:
                b.append(fraud_id)
            b.sort()
            baskets.append(tuple(b))
        return baskets

    return convert(df_train, include_fraud=True), convert(df_test, include_fraud=False), vocab, fraud_id


def main():
    df, clean_info = load_and_clean_ulb()
    print("=== DATA SUMMARY ===")
    if clean_info:
        print(json.dumps(clean_info, indent=2))
    print(f"Loaded ulb_cleaned: shape={df.shape}, frauds={int(df['Class'].sum())} ({df['Class'].mean()*100:.4f}%)")

    # Inspect temporal splits: Day 1 (<86400s) vs Day 2 (>=86400s), and Chrono 70/30
    d1_mask = (df["Time"] < 86400).to_numpy()
    print(
        f"Day 1 (<24h): n={int(d1_mask.sum())}, frauds={int(df.loc[d1_mask, 'Class'].sum())} "
        f"({df.loc[d1_mask, 'Class'].mean()*100:.4f}%) | "
        f"Day 2 (>=24h): n={int((~d1_mask).sum())}, frauds={int(df.loc[~d1_mask, 'Class'].sum())} "
        f"({df.loc[~d1_mask, 'Class'].mean()*100:.4f}%)"
    )

    # Use strict Day 1 -> Day 2 chronological split (realistic next-day deployment, ~51%/49% rows, ~281 train / ~192 test frauds!)
    train_df = df[d1_mask].reset_index(drop=True)
    test_df = df[~d1_mask].reset_index(drop=True)
    y_train = train_df["Class"].to_numpy()
    y_test = test_df["Class"].to_numpy()
    amt_test = test_df["Amount"].to_numpy()
    vcols = [f"V{i}" for i in range(1, 29)]

    # Feature matrix: V1..V28 + log1p(Amount) + cyclic time-of-day (31 dims -> standardized STRICTLY on train!)
    def build_features(part):
        hour = (part["Time"].to_numpy() % 86400) / 86400.0 * 2.0 * np.pi
        return np.column_stack([
            part[vcols].to_numpy(dtype=np.float64),
            np.log1p(part["Amount"].to_numpy(dtype=np.float64)),
            np.sin(hour),
            np.cos(hour),
        ])

    X_tr_raw = build_features(train_df)
    X_te_raw = build_features(test_df)
    scaler = StandardScaler().fit(X_tr_raw)
    X_tr = scaler.transform(X_tr_raw)
    X_te = scaler.transform(X_te_raw)

    # Also test without cyclic time (29 pure transaction features: V1..V28 + log1p(Amount))
    X_tr_29 = X_tr[:, :29]
    X_te_29 = X_te[:, :29]

    print(f"\nSplit: Day 1 Train (n={len(X_tr)}, frauds={y_train.sum()}) -> Day 2 Test (n={len(X_te)}, frauds={y_test.sum()})")
    print(f"Base fraud rate on Day 2 test: {y_test.mean():.5f} ({y_test.mean()*100:.3f}%)")
    print(f"Total stolen value on Day 2 test: ${amt_test[y_test==1].sum():,.2f}\n")

    results = []
    score_store = {}

    # -------------------------------------------------------------------------
    # A. SANITY BASELINE: Mahalanobis / L2 Norm (since V1..V28 are PCA components!)
    # -------------------------------------------------------------------------
    print("=== 0. SANITY BASELINES (PCA NORM / MAHALANOBIS) ===")
    l2_norm = np.linalg.norm(X_te_29, axis=1)
    results.append(eval_ranking("L2 Norm (V1..V28 + logAmt)", y_test, amt_test, l2_norm))
    score_store["l2"] = l2_norm

    cov = np.cov(X_tr_29, rowvar=False)
    inv_cov = np.linalg.pinv(cov)
    mu = X_tr_29.mean(axis=0)
    diff = X_te_29 - mu
    maha = np.sqrt(np.sum((diff @ inv_cov) * diff, axis=1))
    results.append(eval_ranking("Mahalanobis Distance (29D)", y_test, amt_test, maha))
    score_store["maha"] = maha

    # -------------------------------------------------------------------------
    # B. COURSE TOPIC 1: K-MEANS (Person 1 - Francisco, scaled to full Day 1)
    # -------------------------------------------------------------------------
    print("\n=== 1. COURSE METHOD: SCALABLE K-MEANS (Person 1) ===")
    for k in [5, 8, 12]:
        t0 = time.perf_counter()
        tr_lab, centroids = custom_kmeans_scalable(X_tr_29, k=k, seed=42)
        te_lab, te_dist = kmeans_nearest_dist(X_te_29, centroids)
        dt = time.perf_counter() - t0
        dbi = davies_bouldin_score(X_tr_29, tr_lab)
        # Check highest-risk cluster in-sample vs out-of-sample
        tr_rates = pd.Series(y_train).groupby(tr_lab).mean()
        best_c = int(tr_rates.idxmax())
        te_best_mask = te_lab == best_c
        te_prec = y_test[te_best_mask].mean() if te_best_mask.any() else 0.0
        te_rec = y_test[te_best_mask].sum() / y_test.sum()
        r = eval_ranking(
            f"K-Means (k={k}, nearest-cent dist)",
            y_test,
            amt_test,
            te_dist,
            extra={"time_s": round(dt, 2), "dbi": round(dbi, 3), "best_c_te_prec": round(te_prec, 4), "best_c_te_rec": round(te_rec, 4)},
        )
        results.append(r)
        if k == 8:
            score_store["kmeans8"] = te_dist

    # -------------------------------------------------------------------------
    # C. COURSE TOPIC 2: DBSCAN, WARD, CURE (Person 2 - Nicolas, adapted for 284k)
    # -------------------------------------------------------------------------
    print("\n=== 2. COURSE METHOD: CURE, WARD, DBSCAN (Person 2) ===")
    rng = np.random.default_rng(42)
    # Subsample 8,000 from Day 1 for Ward/CURE (O(n^2) infeasible on 144k!)
    sub_idx = rng.choice(len(X_tr_29), size=8000, replace=False)
    X_sub = X_tr_29[sub_idx]

    t0 = time.perf_counter()
    reps, rep_cids, ward_sub_lab = fit_cure_representatives(X_sub, n_clusters=8, n_reps=10, shrink=0.5)
    cure_te_lab, cure_te_dist = score_cure_out_of_sample(X_te_29, reps, rep_cids)
    dt_cure = time.perf_counter() - t0
    results.append(eval_ranking("CURE (n_sub=8k, k=8, r=10, a=0.5)", y_test, amt_test, cure_te_dist, extra={"time_s": round(dt_cure, 2)}))
    score_store["cure"] = cure_te_dist

    # Ward centroids from same 8k sample
    ward_cents = np.vstack([X_sub[ward_sub_lab == c].mean(axis=0) for c in range(8)])
    _, ward_te_dist = kmeans_nearest_dist(X_te_29, ward_cents)
    results.append(eval_ranking("Ward Hierarchical (n_sub=8k, k=8)", y_test, amt_test, ward_te_dist))

    # DBSCAN on 15,000 train sample -> core-point nearest distance for test!
    sub_db_idx = rng.choice(len(X_tr_29), size=15000, replace=False)
    X_sub_db = X_tr_29[sub_db_idx]
    for eps in [4.5, 5.5, 6.5]:
        t0 = time.perf_counter()
        db = DBSCAN(eps=eps, min_samples=15, n_jobs=-1).fit(X_sub_db)
        core_pts = X_sub_db[db.core_sample_indices_]
        noise_frac_tr = float((db.labels_ == -1).mean())
        n_clust = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
        if len(core_pts) > 50:
            nn_core = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=-1).fit(core_pts)
            d_core, _ = nn_core.kneighbors(X_te_29)
            d_core = d_core.ravel()
            te_noise = d_core > eps
            te_p = float(y_test[te_noise].mean()) if te_noise.any() else 0.0
            te_r = float(y_test[te_noise].sum() / y_test.sum())
            dt_db = time.perf_counter() - t0
            print(f"  [DBSCAN eps={eps}: clusters={n_clust}, tr_noise={noise_frac_tr:.2%}, te_noise={te_noise.mean():.2%}, te_P={te_p:.4f}, te_R={te_r:.4f}, t={dt_db:.1f}s]")
            results.append(eval_ranking(f"DBSCAN core-dist (eps={eps}, n=15k)", y_test, amt_test, d_core, extra={"time_s": round(dt_db, 2)}))
            if eps == 5.5:
                score_store["dbscan"] = d_core

    # -------------------------------------------------------------------------
    # D. COURSE TOPIC 3: FREQUENT ITEMSETS — A-PRIORI, PCY, MULTISTAGE, SON (Person 3 - David)
    # -------------------------------------------------------------------------
    print("\n=== 3. COURSE METHOD: FREQUENT ITEMSETS & RULES (Person 3) ===")
    t0 = time.perf_counter()
    tr_baskets, te_baskets, vocab, fraud_id = make_tail_baskets(train_df, test_df, vcols, q_lo=0.025, q_hi=0.975)
    avg_len = np.mean([len(b) for b in tr_baskets])
    print(f"Tail baskets built in {time.perf_counter()-t0:.2f}s | vocab={len(vocab)} items | avg_len={avg_len:.2f} items/basket")

    # Compare A-Priori vs PCY vs Multistage vs Multihash on Day 1 baskets (memory & candidates!)
    tr_baskets_nofraud = [tuple(i for i in b if i != fraud_id) for b in tr_baskets]
    for minsup in [0.005, 0.01, 0.02]:
        mc = math.ceil(minsup * len(tr_baskets_nofraud))
        t_ap = time.perf_counter()
        ap_p, ap_c = apriori_pairs(tr_baskets_nofraud, mc)
        t_ap = time.perf_counter() - t_ap

        t_pcy = time.perf_counter()
        pcy_p, pcy_c = pcy_pairs(tr_baskets_nofraud, mc, n_buckets=2000, variant="pcy")
        t_pcy = time.perf_counter() - t_pcy

        t_ms = time.perf_counter()
        ms_p, ms_c = pcy_pairs(tr_baskets_nofraud, mc, n_buckets=2000, variant="multistage")
        t_ms = time.perf_counter() - t_ms

        t_mh = time.perf_counter()
        mh_p, mh_c = pcy_pairs(tr_baskets_nofraud, mc, n_buckets=2000, variant="multihash")
        t_mh = time.perf_counter() - t_mh

        # Memory check: A-Priori = 4*ap_c, PCY = 12*c + bitmap
        mem_ap = 4 * ap_c
        mem_pcy = 12 * pcy_c + 2000 / 8
        mem_ms = 12 * ms_c + 4000 / 8
        print(
            f"  minsup={minsup*100:4.1f}% | freq_pairs={len(ap_p):3d} | cands: AP={ap_c:4d} ({t_ap:.2f}s), "
            f"PCY={pcy_c:4d} ({t_pcy:.2f}s, saves={mem_pcy<mem_ap}), "
            f"MultiStage={ms_c:4d} ({t_ms:.2f}s, saves={mem_ms<mem_ap}), MultiHash={mh_c:4d} | exact={ap_p==pcy_p==ms_p==mh_p}"
        )

    # SON verification on Day 1 at 1% support
    t_son = time.perf_counter()
    son_res, son_cands = son_apriori(tr_baskets_nofraud, minsup=0.01, n_chunks=4, max_k=3)
    t_son = time.perf_counter() - t_son
    ap_res = apriori(tr_baskets_nofraud, math.ceil(0.01 * len(tr_baskets_nofraud)), max_k=3)
    print(f"  SON (4 chunks, 1% minsup): {son_cands} candidates, {len(son_res)} frequent, exact={son_res==ap_res}, t={t_son:.2f}s")

    # Mine fraud rules X -> FRAUD strictly on Day 1!
    # Mine frequent patterns inside Day-1 fraud baskets (min_fraud=15, ~5.3% of Day-1 frauds), then count exact support across all Day-1 baskets!
    fraud_tr_b = [tuple(i for i in b if i != fraud_id) for b in tr_baskets if fraud_id in b]
    min_fraud = 15
    f_pats = apriori(fraud_tr_b, min_fraud, max_k=3)
    k_max_f = max(len(p) for p in f_pats)
    # Count exact Day-1 total matches for every fraud-frequent pattern
    tot_counts = Counter()
    for b in tr_baskets_nofraud:
        blen = len(b)
        for k in range(1, min(k_max_f, blen) + 1):
            for c in combinations(b, k):
                if c in f_pats:
                    tot_counts[c] += 1
    p_fraud_tr = len(fraud_tr_b) / len(tr_baskets)
    conf_map = {x: f_pats[x] / tot_counts[x] for x in f_pats}
    conf_map[()] = p_fraud_tr
    rules_list = []
    for x, fc in f_pats.items():
        best_sub = max(conf_map.get(s, 0.0) for k in range(len(x)) for s in combinations(x, k))
        imp = conf_map[x] - best_sub
        if imp > 0:
            rules_list.append({
                "antecedent": x,
                "rule": "{" + ", ".join(vocab[i] for i in x) + "}",
                "fraud_cases": fc,
                "matches": tot_counts[x],
                "conf": conf_map[x],
                "lift": conf_map[x] / p_fraud_tr,
                "imp": imp,
            })
    rules_df = pd.DataFrame(rules_list).sort_values("conf", ascending=False).reset_index(drop=True)
    print(f"  Mined {len(f_pats)} candidate fraud patterns -> {len(rules_df)} non-redundant Day-1 rules (min_fraud={min_fraud})")
    print("  Top 8 Day-1 non-redundant fraud rules:")
    print(rules_df[["rule", "fraud_cases", "matches", "conf", "lift"]].head(8).round(3).to_string(index=False))

    # Score Day 2 test baskets continuously: max confidence among matching non-redundant rules!
    rule_sets = [(set(r["antecedent"]), r["conf"]) for _, r in rules_df.iterrows()]
    te_rule_score = np.zeros(len(te_baskets), dtype=np.float64)
    for idx_b, b in enumerate(te_baskets):
        if not b:
            continue
        bs = set(b)
        best_c = 0.0
        for ant, cf in rule_sets:
            if ant <= bs:
                best_c = cf  # rules_df is sorted descending by conf!
                break
        te_rule_score[idx_b] = best_c
    results.append(eval_ranking("Associative Rules (max-conf score)", y_test, amt_test, te_rule_score))
    score_store["rules"] = te_rule_score

    # Also check discrete associative classifier thresholds on Day 2
    for c_th in [0.10, 0.25, 0.50]:
        pred = te_rule_score >= c_th
        tp = int((pred & (y_test == 1)).sum())
        pr_c = tp / max(int(pred.sum()), 1)
        rc_c = tp / int(y_test.sum())
        print(f"    Rule Classifier (c>={c_th:.0%}): alerts={int(pred.sum()):5d}, TP={tp:3d}/{y_test.sum()}, P={pr_c:.3f}, R={rc_c:.3f}")

    # -------------------------------------------------------------------------
    # E. COURSE TOPIC 4: SCALABLE RANDOM-HYPERPLANE LSH-kNN (Person 5 - Frederic)
    # -------------------------------------------------------------------------
    print("\n=== 4. COURSE METHOD: INDEXED RANDOM-HYPERPLANE LSH-kNN (Person 5) ===")
    # Warm up Numba JIT on tiny slice
    ScalableRandomHyperplaneLSH(n_tables=4, n_planes=8, seed=42).fit(X_tr_29[:500]).query_knn(X_te_29[:50], k=10)

    for b, r_p in [(8, 12), (12, 12), (16, 14)]:
        t0 = time.perf_counter()
        lsh = ScalableRandomHyperplaneLSH(n_tables=b, n_planes=r_p, seed=42).fit(X_tr_29)
        t_fit = time.perf_counter() - t0
        t1 = time.perf_counter()
        lsh_scores, lsh_nbrs, cand_cnt = lsh.query_knn(X_te_29, k=10, max_candidates_per_query=6000)
        t_qry = time.perf_counter() - t1
        avg_c = float(cand_cnt.mean())
        pct_c = 100.0 * avg_c / len(X_tr_29)
        results.append(
            eval_ranking(
                f"LSH-kNN (b={b}, r={r_p}, k=10)",
                y_test,
                amt_test,
                lsh_scores,
                extra={"fit_s": round(t_fit, 2), "qry_s": round(t_qry, 2), "avg_cands": round(avg_c, 1), "pct_cands": round(pct_c, 2)},
            )
        )
        if (b, r_p) == (12, 12):
            score_store["lsh"] = lsh_scores
            lsh_ref_nbrs = lsh_nbrs

    # Exact kNN benchmark on 2,000 random Day-2 queries against full Day-1 train (to measure exact Recall@10 & extrapolated speedup!)
    q_sub_idx = rng.choice(len(X_te_29), size=2000, replace=False)
    t0 = time.perf_counter()
    nn_exact = NearestNeighbors(n_neighbors=10, algorithm="brute", n_jobs=-1).fit(X_tr_29)
    ex_d, ex_idx = nn_exact.kneighbors(X_te_29[q_sub_idx])
    t_exact_2k = time.perf_counter() - t0
    est_exact_full = t_exact_2k * (len(X_te_29) / 2000.0)
    rec10 = np.mean([len(set(lsh_ref_nbrs[qi]) & set(ex_idx[j])) / 10.0 for j, qi in enumerate(q_sub_idx)])
    corr_ex = np.corrcoef(score_store["lsh"][q_sub_idx], ex_d.mean(axis=1))[0, 1]
    print(f"  Exact kNN vs LSH(b=12,r=12) on 2k queries: Recall@10={rec10:.3f}, score_corr={corr_ex:.4f}, exact_2k={t_exact_2k:.2f}s (est full Day-2={est_exact_full:.1f}s)")

    # -------------------------------------------------------------------------
    # F. BEYOND-COURSE METHODS (Person 4 - Frederik)
    # -------------------------------------------------------------------------
    print("\n=== 5. BEYOND-COURSE: CUSTOM ISOLATION FOREST & EXTENDED iFOREST (Person 4) ===")
    # Warm up Numba for both axis & plane isolation forests
    CustomIsolationForest(n_trees=4, max_samples=32, extension_level=0, seed=42).fit(X_tr_29[:200]).anomaly_score(X_te_29[:20])
    CustomIsolationForest(n_trees=4, max_samples=32, extension_level=28, seed=42).fit(X_tr_29[:200]).anomaly_score(X_te_29[:20])

    for ext_name, ext_lvl, psi in [
        ("Custom iForest (axis, psi=256)", 0, 256),
        ("Custom iForest (axis, psi=1024)", 0, 1024),
        ("Custom EIF (ext=4, psi=256)", 4, 256),
        ("Custom EIF (full hyperplanes, psi=256)", 28, 256),
        ("Custom EIF (full hyperplanes, psi=1024)", 28, 1024),
    ]:
        t0 = time.perf_counter()
        iforest = CustomIsolationForest(n_trees=200, max_samples=psi, extension_level=ext_lvl, seed=42).fit(X_tr_29)
        t_fit = time.perf_counter() - t0
        t1 = time.perf_counter()
        sc = iforest.anomaly_score(X_te_29)
        t_sc = time.perf_counter() - t1
        results.append(eval_ranking(ext_name, y_test, amt_test, sc, extra={"fit_s": round(t_fit, 2), "qry_s": round(t_sc, 2)}))
        if ext_lvl == 0 and psi == 256:
            score_store["iforest_256"] = sc
        if ext_lvl == 28 and psi == 256:
            score_store["eif_256"] = sc

    # Also test LOF (novelty mode on 15k train subsample with brute BLAS for fast exact distances in 29D)
    t0 = time.perf_counter()
    lof_sub = rng.choice(len(X_tr_29), size=15000, replace=False)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True, algorithm="brute", n_jobs=-1).fit(X_tr_29[lof_sub])
    lof_sc = -lof.decision_function(X_te_29)
    results.append(eval_ranking("LOF novelty (k=20, n_tr=15k)", y_test, amt_test, lof_sc, extra={"time_s": round(time.perf_counter()-t0, 2)}))
    score_store["lof"] = lof_sc

    # Unsupervised Rank Fusion combining Course + Beyond-Course signals!
    print("\n=== 6. UNSUPERVISED RANK FUSION & HYBRID COMBINATIONS ===")
    def pct_rank(a):
        return pd.Series(a).rank(pct=True).to_numpy()

    def z_norm(a):
        s = np.std(a)
        return (a - np.mean(a)) / (s if s > 1e-12 else 1.0)

    results.append(eval_ranking("RankFusion: LSH-kNN + iForest", y_test, amt_test, 0.5 * pct_rank(score_store["lsh"]) + 0.5 * pct_rank(score_store["iforest_256"])))
    results.append(eval_ranking("RankFusion: LSH-kNN + EIF", y_test, amt_test, 0.5 * pct_rank(score_store["lsh"]) + 0.5 * pct_rank(score_store["eif_256"])))
    results.append(eval_ranking("Z-Fusion: LSH-kNN + EIF + KMeans", y_test, amt_test, (z_norm(score_store["lsh"]) + z_norm(score_store["eif_256"]) + z_norm(score_store["kmeans8"])) / 3.0))
    # Semi-supervised fusion: Unsupervised (LSH + iForest) + Day-1 Rule Confidence!
    results.append(eval_ranking("Hybrid: Rules + Z(LSH + iForest)", y_test, amt_test, 2.0 * score_store["rules"] + 0.5 * z_norm(score_store["lsh"]) + 0.5 * z_norm(score_store["iforest_256"])))

    # -------------------------------------------------------------------------
    # G. SUPERVISED UPPER-BOUND CEILING ON DAY 1 -> DAY 2 (for honest calibration!)
    # -------------------------------------------------------------------------
    print("\n=== 7. SUPERVISED REFERENCE CEILING (Day 1 -> Day 2, Raw vs +Course Features) ===")
    lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X_tr_29, y_train)
    results.append(eval_ranking("Supervised Ref: LogisticReg (29D)", y_test, amt_test, lr.predict_proba(X_te_29)[:, 1]))

    gb = HistGradientBoostingClassifier(max_depth=5, max_iter=200, learning_rate=0.05, random_state=42).fit(X_tr_29, y_train)
    results.append(eval_ranking("Supervised Ref: HistGBDT (29D)", y_test, amt_test, gb.predict_proba(X_te_29)[:, 1]))

    # Check if adding unsupervised anomaly scores (LSH, iForest, EIF, KMeans, Rules) helps LogisticReg / GBDT!
    # Compute Day-1 training scores cleanly (exclude_self for LSH!)
    tr_lsh_sc, _, _ = lsh.query_knn(X_tr_29, k=10, exclude_self=True, max_candidates_per_query=6000)
    if256_m = CustomIsolationForest(n_trees=200, max_samples=256, extension_level=0, seed=42).fit(X_tr_29)
    tr_if_sc = if256_m.anomaly_score(X_tr_29)
    eif256_m = CustomIsolationForest(n_trees=200, max_samples=256, extension_level=28, seed=42).fit(X_tr_29)
    tr_eif_sc = eif256_m.anomaly_score(X_tr_29)
    _, tr_km_dist = kmeans_nearest_dist(X_tr_29, custom_kmeans_scalable(X_tr_29, k=8, seed=42)[1])

    X_tr_aug = np.column_stack([X_tr_29, tr_lsh_sc, tr_if_sc, tr_eif_sc, tr_km_dist])
    X_te_aug = np.column_stack([X_te_29, score_store["lsh"], score_store["iforest_256"], score_store["eif_256"], score_store["kmeans8"]])
    sc_aug = StandardScaler().fit(X_tr_aug)
    lr_aug = LogisticRegression(class_weight="balanced", max_iter=1000).fit(sc_aug.transform(X_tr_aug), y_train)
    results.append(eval_ranking("Supervised + Unsup Scores: LogReg", y_test, amt_test, lr_aug.predict_proba(sc_aug.transform(X_te_aug))[:, 1]))

    gb_aug = HistGradientBoostingClassifier(max_depth=5, max_iter=200, learning_rate=0.05, random_state=42).fit(X_tr_aug, y_train)
    results.append(eval_ranking("Supervised + Unsup Scores: HistGBDT", y_test, amt_test, gb_aug.predict_proba(X_te_aug)[:, 1]))

    os.makedirs("results", exist_ok=True)
    pd.DataFrame(results).to_csv("results/ulb_benchmark_results.csv", index=False)
    print("\nSaved results/ulb_benchmark_results.csv")


if __name__ == "__main__":
    main()
