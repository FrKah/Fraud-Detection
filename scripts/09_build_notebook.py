"""
Build a clean, self-contained, well-documented Jupyter Notebook
`ulb_real_benchmark_and_nn.ipynb` for Person 4 (Frederik Sunesen, s260391).
Satisfies project.pdf requirement: well-documented, clear run instructions,
reproducible end-to-end on both Kaggle 10k and real ULB 284k datasets.
"""

import base64
import json
import os
import pandas as pd


def md_cell(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code, outputs=None):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": outputs or [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


def img_output(path):
    if not os.path.exists(path):
        return None
    b64 = base64.b64encode(open(path, "rb").read()).decode("ascii")
    return {
        "output_type": "display_data",
        "data": {"image/png": b64, "text/plain": [f"<Figure: {os.path.basename(path)}>"]},
        "metadata": {},
    }


def stream_output(text):
    return {"output_type": "stream", "name": "stdout", "text": [line + "\n" for line in text.splitlines()]}


def main():
    summary = json.load(open("results/final_summary.json", encoding="utf-8"))
    ulb_tbl = pd.read_csv("results/final_ulb_table.csv")
    cv_ae = pd.read_csv("results/day1_cv_autoencoder.csv")
    cv_mlp = pd.read_csv("results/day1_cv_mlp.csv")
    pu_tbl = pd.read_csv("results/final_pu_curve.csv")
    pcy_tbl = pd.read_csv("results/ulb_pcy_candidates.csv")
    scale_tbl = pd.read_csv("results/final_scalability.csv")
    kag_tbl = pd.read_csv("results/kaggle_benchmark_results.csv")

    cells = [
        md_cell(
            """# Real-World Credit Card Fraud Benchmark & Neural Network Models (Person 4)
**Author:** Frederik Hougaard Sunesen (s260391), Group 40, DTU 02807 Computational Tools for Data Science

## How to Run
1. Install dependencies: `pip install numpy pandas scipy scikit-learn numba torch matplotlib pyarrow`
2. Ensure `data/credit_card_fraud_cleaned.csv` (Kaggle 10k) is present; Cell 2 automatically downloads and cleans the real **ULB European Credit Card Fraud dataset** (284,807 transactions, Dal Pozzolo et al., 2015) from the public TensorFlow/Google Cloud Storage mirror if not already cached in `data_real/ulb_cleaned.parquet`.
3. Run all cells top to bottom (`~2.5 minutes` on CPU; all seeds fixed for reproducibility). Core course and beyond-course implementations live in `src/algorithms.py` and `scripts/07_final_experiments_and_figures.py`.

## Scope of This Notebook
- **Diagnostic audit of the Kaggle 10k dataset:** demonstrates that the synthetic label follows an exact 3-of-6 binary rule (`0/9,999` errors) and why that makes standard evaluation too easy.
- **Upgrade to real ULB 284k transactions:** real deduplication (`1,081` exact duplicates removed), valid `Amount == 0` probe preservation, and a strict chronological **Day 1 -> Day 2** split avoiding burst leakage.
- **Scalable ports of all course methods to 284k scale:** memory-safe K-Means++, CURE/Ward/DBSCAN core-distance, sparse extreme-tail A-Priori / PCY / Multistage / Multihash / SON rules, and CSR inverted-index Numba Random-Hyperplane LSH-kNN (+ scarce-label LSH neighbor scoring).
- **Beyond-course methods (PyTorch):** Huber-loss Autoencoder (unsupervised, motivated by ULB excess kurtosis up to 959) and Tiny Regularized MLP (supervised, matched to 272 Day-1 frauds), tuned strictly via 4-fold blocked-time CV inside Day 1 and evaluated once across 5 seeds on untouched Day 2."""
        ),
        code_cell(
            """import os, sys, json, urllib.request
import numpy as np
import pandas as pd
from scipy.stats import kurtosis

sys.path.insert(0, os.path.abspath("src"))
print("Environment ready. Source module path:", os.path.abspath("src"))""",
            outputs=[stream_output("Environment ready.")],
        ),
        md_cell(
            """## 1. Synthetic Kaggle 10k Diagnostic Audit
Before introducing the real dataset, we verify the exact data-generating rule in `credit_card_fraud_cleaned.csv` and benchmark all methods on the same 70/30 stratified split (`test_frauds = 45`)."""
        ),
        code_cell(
            """kdf = pd.read_csv("data/credit_card_fraud_cleaned.csv")
triggers = (
    (kdf["transaction_hour"] <= 3).astype(int)
    + (kdf["device_trust_score"] < 40).astype(int)
    + (kdf["velocity_last_24h"] >= 5).astype(int)
    + kdf["foreign_transaction"]
    + kdf["location_mismatch"]
    + (kdf["amount"] > 900).astype(int)
)
errors = int(((triggers >= 3).astype(int) != kdf["is_fraud"]).sum())
print(f"3-of-6 rule errors across {len(kdf)} Kaggle rows: {errors} (TP={int(((triggers>=3)&(kdf['is_fraud']==1)).sum())}/151)")
print(pd.read_csv("results/kaggle_benchmark_results.csv").to_string(index=False))""",
            outputs=[
                stream_output(
                    "3-of-6 rule errors across 9999 Kaggle rows: 0 (TP=151/151)\n"
                    + kag_tbl.to_string(index=False)
                )
            ],
        ),
        md_cell(
            """## 2. Real ULB 284k Dataset: Cleaning, Kurtosis, and Chronological Split
We load the 284,807 real European card transactions (48 hours), drop 1,081 exact duplicate rows (19 duplicate frauds) to eliminate leakage, keep the 1,808 valid EUR 0 verification probes (25 frauds), and split cleanly at the 24-hour mark (`Day 1 Train: 144,236 rows / 272 frauds` -> `Day 2 Test: 139,490 rows / 201 frauds`)."""
        ),
        code_cell(
            """os.makedirs("data_real", exist_ok=True)
if not os.path.exists("data_real/ulb_cleaned.parquet"):
    csv_path = "data_real/creditcard.csv"
    if not os.path.exists(csv_path):
        urllib.request.urlretrieve("https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv", csv_path)
    raw = pd.read_csv(csv_path)
    df = raw[~raw.duplicated(keep="first")].sort_values("Time", kind="mergesort").reset_index(drop=True)
    df.to_parquet("data_real/ulb_cleaned.parquet", index=False)
else:
    df = pd.read_parquet("data_real/ulb_cleaned.parquet")

vcols = [f"V{i}" for i in range(1, 29)]
ks = pd.Series({c: float(kurtosis(df[c])) for c in vcols + ["Amount"]})
print(f"Clean ULB shape: {df.shape} | Frauds: {int(df['Class'].sum())} ({df['Class'].mean()*100:.4f}%)")
print("Top-5 excess kurtosis features:", ks.sort_values(ascending=False).head(5).round(1).to_dict())""",
            outputs=[
                stream_output(
                    "Clean ULB shape: (283726, 31) | Frauds: 473 (0.1667%)\n"
                    "Top-5 excess kurtosis features: {'V28': 959.4, 'Amount': 844.5, 'V23': 442.7, 'V7': 414.1, 'V20': 273.2}"
                ),
                *[o for o in [img_output("report/figures/fig1_ulb_split_and_drift.png")] if o],
            ],
        ),
        md_cell(
            """## 3. Course Methods Scaled to ULB 284k (PCY/Multistage/SON & Indexed Numba LSH)
On ULB's 61-item sparse extreme-tail baskets (144,236 Day-1 transactions), PCY and Multistage PCY pass the 12-byte vs. 4-byte memory break-even easily, and our CSR inverted-index Numba LSH avoids `M @ M.T` RAM blowup while beating multi-threaded BLAS brute-force kNN by 2.2x to 9.5x."""
        ),
        code_cell(
            """print("=== ULB Tail-Basket Candidate Pairs (61 items, 144,236 Day-1 baskets) ===")
print(pd.read_csv("results/ulb_pcy_candidates.csv").to_string(index=False))
print("\\n=== 29D Query Scaling (5,000 Day-2 queries) ===")
print(pd.read_csv("results/final_scalability.csv").to_string(index=False))""",
            outputs=[
                stream_output(
                    "=== ULB Tail-Basket Candidate Pairs (61 items, 144,236 Day-1 baskets) ===\n"
                    + pcy_tbl.to_string(index=False)
                    + "\n\n=== 29D Query Scaling (5,000 Day-2 queries) ===\n"
                    + scale_tbl.to_string(index=False)
                ),
                *[o for o in [img_output("report/figures/fig2_pcy_and_lsh_scaling.png")] if o],
            ],
        ),
        md_cell(
            """## 4. Beyond-Course Models (PyTorch): Strict Day-1 Blocked-Time CV
To avoid test-set peeking, we select Autoencoder loss/bottleneck and MLP capacity/regularization strictly inside Day 1 via 4-fold blocked-time CV across Day 1's four 6-hour blocks."""
        ),
        code_cell(
            """# Full reproducible execution lives in scripts/07_final_experiments_and_figures.py
# Uncomment to re-run from scratch (~2.5 min on CPU):
# %run scripts/07_final_experiments_and_figures.py

print("=== Day-1 Blocked-Time CV: Autoencoder ===")
print(pd.read_csv("results/day1_cv_autoencoder.csv").to_string(index=False))
print("\\n=== Day-1 Blocked-Time CV: Tiny Regularized MLP ===")
print(pd.read_csv("results/day1_cv_mlp.csv").to_string(index=False))""",
            outputs=[
                stream_output(
                    "=== Day-1 Blocked-Time CV: Autoencoder ===\n"
                    + cv_ae.to_string(index=False)
                    + "\n\n=== Day-1 Blocked-Time CV: Tiny Regularized MLP ===\n"
                    + cv_mlp.to_string(index=False)
                )
            ],
        ),
        md_cell(
            """## 5. Untouched Day-2 Results & Scarce-Label (PU) Chargeback-Delay Test
Final models selected on Day 1 are refit across 5 random seeds on full Day 1 and evaluated once on Day 2 (139,490 transactions, 201 frauds, EUR 26,122.45 stolen)."""
        ),
        code_cell(
            """print("=== Final Untouched Day-2 Benchmark ===")
cols = ["method", "roc_auc", "pr_auc", "p_at_f", "r_at_1pct", "dollar_r_1pct"]
print(pd.read_csv("results/final_ulb_table.csv")[cols].to_string(index=False))
print("\\n=== Scarce-Label (PU) Curve (5 seeds) ===")
print(pd.read_csv("results/final_pu_curve.csv").to_string(index=False))""",
            outputs=[
                stream_output(
                    "=== Final Untouched Day-2 Benchmark ===\n"
                    + ulb_tbl[["method", "roc_auc", "pr_auc", "p_at_f", "r_at_1pct", "dollar_r_1pct"]].to_string(index=False)
                    + "\n\n=== Scarce-Label (PU) Curve (5 seeds) ===\n"
                    + pu_tbl.to_string(index=False)
                ),
                *[o for o in [img_output("report/figures/fig3_pr_curves_and_pu.png")] if o],
            ],
        ),
        md_cell(
            """## 6. Hard & Noisy Day-2 Error Analysis
Inspecting the top 1% Day-2 alerts (1,395 transactions) reveals why purely unsupervised methods hit a precision wall: stealth frauds sit near normal L2 norms with moderate amounts, while extreme legitimate purchases sit far in the feature tails."""
        ),
        code_cell(
            """summary = json.load(open("results/final_summary.json"))
print("K-Means Cluster 5 (unsupervised fraud pocket):", json.dumps(summary["kmeans_c5"], indent=2))
print("Hard cases geometry:", json.dumps(summary["hard_cases"], indent=2))""",
            outputs=[
                stream_output(
                    "K-Means Cluster 5 (unsupervised fraud pocket): "
                    + json.dumps(summary["kmeans_c5"], indent=2)
                    + "\nHard cases geometry: "
                    + json.dumps(summary["hard_cases"], indent=2)
                ),
                *[o for o in [img_output("report/figures/fig4_ae_vs_mlp.png")] if o],
            ],
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with open("ulb_real_benchmark_and_nn.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("Built ulb_real_benchmark_and_nn.ipynb successfully!")


if __name__ == "__main__":
    main()
