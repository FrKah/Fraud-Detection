"""
Regenerate polished publication figures (fig2, fig3, and compact single-column fig4)
with clean non-overlapping legends, and verify LSH-Kernel + L2 vs. LSH-Kernel + Huber AE.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

sys.path.insert(0, os.path.abspath("src"))
sys.path.insert(0, os.path.abspath("scripts"))
from algorithms import ScalableRandomHyperplaneLSH, apriori
from importlib import import_module
m07 = import_module("07_final_experiments_and_figures")

plt.rcParams.update({
    "font.size": 8.3,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# --- Polish Fig 2 directly from saved CSVs ---
pcy_df = pd.read_csv("results/ulb_pcy_candidates.csv")
scale_df = pd.read_csv("results/final_scalability.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.45), dpi=300)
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
ax1.set_ylim(-60, 1920)
ax1.set_title("(a) ULB tail-basket pruning (61 items, 144k rows)")
ax1.grid(alpha=0.25)
ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", ncol=2, loc="center", bbox_to_anchor=(0.45, 0.56), fontsize=6.2)

ax2.plot(scale_df["N"] / 1000.0, scale_df["exact_s"], marker="s", linewidth=1.7, color="#333333", label="Exact kNN (BLAS brute)")
ax2.plot(scale_df["N"] / 1000.0, scale_df["lsh_s"], marker="o", linewidth=1.7, color="#2a78d6", label="Indexed Numba LSH-kNN")
ax2.plot(scale_df["N"] / 1000.0, scale_df["ae_inf_s"], marker="^", linewidth=1.7, color="#1baf7a", label="PyTorch AE scoring (~1 ms)")
ax2.set_xlabel("Indexed Day-1 transactions (thousands)")
ax2.set_ylabel("Query time for 5,000 rows (s)")
ax2.set_title("(b) 29D query scaling on real ULB data")
ax2.grid(alpha=0.25)
ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", loc="upper left", fontsize=6.6)
plt.tight_layout(w_pad=1.6)
fig.savefig("report/figures/fig2_pcy_and_lsh_scaling.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# --- Recompute Day-2 arrays (no CV, fast ~18s) for clean Fig 3 + single-col Fig 4 + LSH+L2 check ---
df = pd.read_parquet("data_real/ulb_cleaned.parquet")
vcols = [f"V{i}" for i in range(1, 29)]
X_raw = np.column_stack([df[vcols].to_numpy(dtype=np.float64), np.log1p(df["Amount"].to_numpy(dtype=np.float64))])
y = df["Class"].to_numpy()
d1 = (df["Time"] < 86400).to_numpy()
sc = StandardScaler().fit(X_raw[d1])
X_d1, y_d1 = sc.transform(X_raw[d1]), y[d1]
X_d2, y_d2 = sc.transform(X_raw[~d1]), y[~d1]
tr_df, te_df = df[d1].reset_index(drop=True), df[~d1].reset_index(drop=True)

rng = np.random.default_rng(42)
_ = rng.choice(len(X_d1), size=8000, replace=False)  # match 07_final_experiments RNG stream before sub15
sub15 = rng.choice(len(X_d1), size=15000, replace=False)
db = DBSCAN(eps=6.5, min_samples=15, n_jobs=-1).fit(X_d1[sub15])
db_d2, _ = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=-1).fit(X_d1[sub15][db.core_sample_indices_]).kneighbors(X_d2)
db_d2 = db_d2.ravel()

lsh = ScalableRandomHyperplaneLSH(n_tables=12, n_planes=12, seed=42).fit(X_d1)
lsh_d2, lsh_nbrs, _ = lsh.query_knn(X_d2, k=15, max_candidates_per_query=6000)
lsh_k10, _, _ = lsh.query_knn(X_d2, k=10, max_candidates_per_query=6000)
valid = lsh_nbrs >= 0
safe_n = np.where(valid, lsh_nbrs, 0)
diffs = X_d1[safe_n] - X_d2[:, None, :]
d_lsh = np.sqrt(np.sum(diffs * diffs, axis=2))
sigma = float(np.median(d_lsh[valid]))
w_lsh = np.where(valid, np.exp(-(d_lsh ** 2) / (2.0 * sigma ** 2)), 0.0)
lsh_kern = (w_lsh * y_d1[safe_n]).sum(axis=1) / np.maximum(w_lsh.sum(axis=1), 1e-12)

# 5-seed AE and MLP (exact match to script 07)
ae_sc = np.mean([m07.train_eval_autoencoder(X_d1, X_d2, bottleneck=6, loss_name="huber", epochs=15, seed=sd)[0] for sd in range(5)], axis=0)
ae_mse = m07.train_eval_autoencoder(X_d1, X_d2, bottleneck=6, loss_name="mse", epochs=15, seed=42)[0]
mlp_sc = np.mean([m07.train_eval_mlp(X_d1, y_d1, X_d2, hidden=(32, 16), dropout=0.0, pos_weight=1.0, epochs=20, wd=1e-4, seed=sd)[0] for sd in range(5)], axis=0)
rf_sc = RandomForestClassifier(n_estimators=200, max_depth=12, n_jobs=-1, random_state=42).fit(X_d1, y_d1).predict_proba(X_d2)[:, 1]

# Sanity check: LSH-Kernel + L2 norm vs LSH-Kernel + Huber AE!
l2_d2 = np.linalg.norm(X_d2, axis=1)
l2_norm = (l2_d2 - np.percentile(l2_d2, 50)) / max(np.percentile(l2_d2, 99) - np.percentile(l2_d2, 50), 1e-6)
ae_norm = (ae_sc - np.percentile(ae_sc, 50)) / max(np.percentile(ae_sc, 99) - np.percentile(ae_sc, 50), 1e-6)
lsh_l2 = lsh_kern + 0.05 * np.clip(l2_norm, 0, 5)
lsh_ae = lsh_kern + 0.05 * np.clip(ae_norm, 0, 5)
print(f"CHECK LSH-Kernel+L2:   ROC={roc_auc_score(y_d2, lsh_l2):.4f} | PR={average_precision_score(y_d2, lsh_l2):.4f}")
print(f"CHECK LSH-Kernel+AE:   ROC={roc_auc_score(y_d2, lsh_ae):.4f} | PR={average_precision_score(y_d2, lsh_ae):.4f}")

# Rules score for Fig 3a
from collections import Counter
from itertools import combinations
tr_b, te_b, vocab, fid = m07.make_tail_baskets(tr_df, te_df, vcols)
tr_b_nf = [tuple(i for i in b if i != fid) for b in tr_b]
f_tr_b = [tuple(i for i in b if i != fid) for b in tr_b if fid in b]
f_pats = apriori(f_tr_b, 15, max_k=3)
k_max = max(len(p) for p in f_pats)
tot_c = Counter()
for b in tr_b_nf:
    for k in range(1, min(k_max, len(b)) + 1):
        for c in combinations(b, k):
            if c in f_pats:
                tot_c[c] += 1
cmap = {x: f_pats[x] / tot_c[x] for x in f_pats}
cmap[()] = len(f_tr_b) / len(tr_b)
nr_rules = sorted([(set(x), cmap[x]) for x in f_pats if cmap[x] > max(cmap.get(s, 0.0) for k in range(len(x)) for s in combinations(x, k))], key=lambda z: z[1], reverse=True)
rule_d2 = np.zeros(len(te_b))
for idx_b, b in enumerate(te_b):
    if b:
        bs = set(b)
        for ant, cf in nr_rules:
            if ant <= bs:
                rule_d2[idx_b] = cf
                break

# --- Polish Fig 3 (PR curves + PU curve, clean non-overlapping legends) ---
pu_df = pd.read_csv("results/final_pu_curve.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.55), dpi=300)
pr_map = [
    ("Tiny MLP (0.78)", mlp_sc, "#d62728", "-", 1.8),
    ("Random Forest (0.77)", rf_sc, "#ff7f0e", "--", 1.35),
    ("LSH-Kernel + AE (0.75)", lsh_ae, "#1f77b4", "-", 1.55),
    ("Assoc. Rules (0.23)", rule_d2, "#9467bd", "-.", 1.3),
    ("DBSCAN core (0.14)", db_d2, "#2ca02c", "-", 1.35),
    ("Huber AE (0.09)", ae_sc, "#17becf", "-", 1.45),
    ("LSH-kNN unsup (0.08)", lsh_k10, "#7f7f7f", ":", 1.25),
    ("MSE AE (0.03)", ae_mse, "#bcbd22", ":", 1.15),
]
for lab, sc_v, col, ls, lw in pr_map:
    p_c, r_c, _ = precision_recall_curve(y_d2, sc_v)
    ax1.plot(r_c, p_c, color=col, linestyle=ls, linewidth=lw, label=lab)
ax1.set_xlabel("Recall (Day-2 frauds)")
ax1.set_ylabel("Precision")
ax1.set_xlim(0, 1.0)
ax1.set_ylim(0, 1.02)
ax1.set_title("(a) Precision-Recall on untouched Day 2")
ax1.grid(alpha=0.25)
ax1.legend(frameon=True, facecolor="white", framealpha=0.93, edgecolor="#dddddd", loc="lower left", bbox_to_anchor=(0.01, 0.24), fontsize=5.9)

ax2.errorbar(pu_df["known_frauds"], pu_df["mlp_pr"], yerr=pu_df["mlp_std"], marker="o", color="#d62728", linewidth=1.6, capsize=2.5, label="Tiny MLP (PyTorch)")
ax2.errorbar(pu_df["known_frauds"], pu_df["lsh_ae_pr"], yerr=pu_df["lsh_ae_std"], marker="^", color="#1f77b4", linewidth=1.6, capsize=2.5, label="LSH-Kernel + Huber AE")
ax2.errorbar(pu_df["known_frauds"], pu_df["lsh_k_pr"], yerr=pu_df["lsh_k_std"], marker="s", color="#17becf", linestyle="--", linewidth=1.35, capsize=2.5, label="LSH-Kernel only")
ax2.errorbar(pu_df["known_frauds"], pu_df["lr_pr"], yerr=pu_df["lr_std"], marker="d", color="#7f7f7f", linestyle=":", linewidth=1.25, capsize=2.5, label="Logistic Reg (C=0.01)")
ax2.axhline(average_precision_score(y_d2, ae_sc), color="#2ca02c", linestyle="-.", linewidth=1.1, label="Huber AE (0 labels: 0.09)")
ax2.set_xlabel("Confirmed Day-1 frauds available (of 272)")
ax2.set_ylabel("Day-2 PR-AUC (5-seed mean)")
ax2.set_title("(b) Scarce-label (PU) chargeback-delay test")
ax2.set_ylim(0, 0.90)
ax2.grid(alpha=0.25)
ax2.legend(frameon=True, facecolor="white", framealpha=0.93, edgecolor="#dddddd", loc="lower right", bbox_to_anchor=(0.99, 0.14), fontsize=6.1)
plt.tight_layout(w_pad=1.6)
fig.savefig("report/figures/fig3_pr_curves_and_pu.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# --- Compact Single-Column Fig 4: AE error vs. MLP score on Day 2 ---
k1pct = int(round(0.01 * len(y_d2)))
in_ae = np.zeros(len(y_d2), dtype=bool); in_ae[np.argsort(ae_sc)[::-1][:k1pct]] = True
in_lsh = np.zeros(len(y_d2), dtype=bool); in_lsh[np.argsort(lsh_k10)[::-1][:k1pct]] = True
in_db = np.zeros(len(y_d2), dtype=bool); in_db[np.argsort(db_d2)[::-1][:k1pct]] = True
f_m = y_d2 == 1
unsup_any = in_ae | in_lsh | in_db
unsup_all = in_ae & in_lsh & in_db
stealth = f_m & (~unsup_any)
caught = f_m & unsup_all
hard_fp = (~f_m) & unsup_all
leg_bg = rng.choice(np.where((~f_m) & (~hard_fp))[0], size=3500, replace=False)

fig, ax = plt.subplots(figsize=(3.35, 2.35), dpi=300)
ax.scatter(ae_sc[leg_bg], mlp_sc[leg_bg], s=4, alpha=0.18, color="#aaaaaa", label="Typical legit")
ax.scatter(ae_sc[hard_fp], mlp_sc[hard_fp], s=10, alpha=0.55, color="#ff7f0e", marker="x", label=f"Legit outliers (n={hard_fp.sum()})")
ax.scatter(ae_sc[caught], mlp_sc[caught], s=14, alpha=0.85, color="#1f77b4", label=f"Caught unsup. (n={caught.sum()})")
ax.scatter(ae_sc[stealth], mlp_sc[stealth], s=16, alpha=0.92, color="#d62728", marker="^", label=f"Stealth missed (n={stealth.sum()})")
ax.set_xlabel("Huber AE L1 error (unsupervised)")
ax.set_ylabel("Tiny MLP probability (supervised)")
ax.set_xlim(0, min(float(np.percentile(ae_sc, 99.8)), 3.2))
ax.set_ylim(-0.04, 1.04)
ax.grid(alpha=0.25)
ax.legend(frameon=True, facecolor="white", framealpha=0.93, edgecolor="#dddddd", loc="upper left", fontsize=6.0)
plt.tight_layout()
fig.savefig("report/figures/fig4_ae_vs_mlp.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Polished fig2, fig3, and single-column fig4_ae_vs_mlp.png successfully!")
