import os
import time
import urllib.request
import numpy as np
import pandas as pd

os.makedirs("data_real", exist_ok=True)

URLS = [
    ("42175", "https://data.openml.org/datasets/0004/42175/dataset_42175.pq"),
    ("1597", "https://data.openml.org/datasets/0000/1597/dataset_1597.pq"),
]

df = None
used_id = None
for did, url in URLS:
    out = f"data_real/ulb_{did}.parquet"
    t0 = time.time()
    print(f"Downloading OpenML {did} from {url} ...", flush=True)
    urllib.request.urlretrieve(url, out)
    size_mb = os.path.getsize(out) / 1e6
    tmp = pd.read_parquet(out)
    print(f"  -> {size_mb:.2f} MB in {time.time() - t0:.2f}s | shape={tmp.shape} | cols[:5]={list(tmp.columns[:5])} ... {list(tmp.columns[-3:])}")
    if "Time" in tmp.columns:
        df = tmp
        used_id = did
        break

if df is None:
    df = pd.read_parquet("data_real/ulb_1597.parquet")
    used_id = "1597"

# Standardize target column to int 0/1
cls_col = "Class" if "Class" in df.columns else df.columns[-1]
df["Class"] = df[cls_col].astype(str).str.replace("'", "", regex=False).str.replace('"', "", regex=False).astype(float).astype(int)
if cls_col != "Class":
    df = df.drop(columns=[cls_col])

print(f"\n=== USING OpenML {used_id} ===")
print("Shape:", df.shape)
print("Missing values:", int(df.isna().sum().sum()))
print("Fraud count (raw):", int(df["Class"].sum()), f"({df['Class'].mean() * 100:.4f}%)")

# Exact duplicate check
dup_mask = df.duplicated(keep="first")
print(f"Exact duplicate rows: {int(dup_mask.sum())} (of which frauds: {int(df.loc[dup_mask, 'Class'].sum())})")

# Feature-only duplicates (same features, check if conflicting labels exist!)
feat_cols = [c for c in df.columns if c != "Class"]
feat_dup = df.duplicated(subset=feat_cols, keep=False)
label_conflicts = df[feat_dup].groupby(feat_cols)["Class"].nunique()
print(f"Feature-identical rows with conflicting labels: {int((label_conflicts > 1).sum())}")

df_clean = df[~dup_mask].reset_index(drop=True)
print(f"Clean deduplicated shape: {df_clean.shape} | frauds: {int(df_clean['Class'].sum())} ({df_clean['Class'].mean() * 100:.4f}%)")
print(f"Amount == 0 rows (clean): {int((df_clean['Amount'] == 0).sum())} | frauds with Amount==0: {int(df_clean.loc[df_clean['Amount'] == 0, 'Class'].sum())}")
print(f"Amount quantiles: {df_clean['Amount'].quantile([0, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]).round(2).to_dict()}")
print(f"Fraud Amount median={df_clean.loc[df_clean['Class']==1, 'Amount'].median():.2f}, mean={df_clean.loc[df_clean['Class']==1, 'Amount'].mean():.2f} | "
      f"Legit median={df_clean.loc[df_clean['Class']==0, 'Amount'].median():.2f}, mean={df_clean.loc[df_clean['Class']==0, 'Amount'].mean():.2f}")

if "Time" in df_clean.columns:
    # Sort chronologically just to verify monotonic ordering
    is_mono = df_clean["Time"].is_monotonic_increasing
    print(f"Time monotonic increasing: {is_mono} | min={df_clean['Time'].min()} | max={df_clean['Time'].max()} ({df_clean['Time'].max()/3600:.2f}h)")
    df_clean = df_clean.sort_values("Time", kind="mergesort").reset_index(drop=True)

    # Check Day 1 vs Day 2 (24h boundary = 86400s) and 70/30 chronological split
    d1 = df_clean["Time"] < 86400
    print(f"Day 1 (<24h): n={int(d1.sum())}, frauds={int(df_clean.loc[d1, 'Class'].sum())} ({df_clean.loc[d1, 'Class'].mean()*100:.4f}%)")
    print(f"Day 2 (>=24h): n={int((~d1).sum())}, frauds={int(df_clean.loc[~d1, 'Class'].sum())} ({df_clean.loc[~d1, 'Class'].mean()*100:.4f}%)")

    cut70 = int(0.70 * len(df_clean))
    t70 = df_clean.loc[cut70, "Time"]
    tr70 = df_clean.iloc[:cut70]
    te70 = df_clean.iloc[cut70:]
    print(f"Chrono 70/30 (t={t70:.0f}s = {t70/3600:.1f}h): train n={len(tr70)}, frauds={int(tr70['Class'].sum())} ({tr70['Class'].mean()*100:.4f}%) | "
          f"test n={len(te70)}, frauds={int(te70['Class'].sum())} ({te70['Class'].mean()*100:.4f}%)")

    # Check fraud rate by hour-of-day (0..23)
    df_clean["hour_of_day"] = ((df_clean["Time"] // 3600) % 24).astype(int)
    hr = df_clean.groupby("hour_of_day")["Class"].agg(["count", "sum", "mean"])
    print("\nTop 6 fraud-rate hours of day (real ULB):")
    print(hr.sort_values("mean", ascending=False).head(6).to_string())

    # Check Day 1 vs Day 2 drift on key PCA features (mean shift of frauds!)
    vcols = [f"V{i}" for i in range(1, 29)]
    f_d1 = df_clean[d1 & (df_clean["Class"] == 1)][vcols].mean()
    f_d2 = df_clean[~d1 & (df_clean["Class"] == 1)][vcols].mean()
    drift = pd.DataFrame({"Day1_fraud_mean": f_d1, "Day2_fraud_mean": f_d2, "abs_diff": (f_d1 - f_d2).abs()})
    print("\nLargest fraud-profile shifts between Day 1 and Day 2 (concept shift):")
    print(drift.sort_values("abs_diff", ascending=False).head(8).round(3).to_string())

    # Check temporal fraud bursts (gap < 300s between consecutive frauds)
    ftimes = df_clean.loc[df_clean["Class"] == 1, "Time"].to_numpy()
    gaps = np.diff(ftimes)
    print(f"\nFraud temporal bursts: {int((gaps < 60).sum())}/{len(gaps)} consecutive frauds within 60s, "
          f"{int((gaps < 300).sum())}/{len(gaps)} within 5 min (median gap={np.median(gaps):.1f}s)")

# Save canonical cleaned file
df_clean.drop(columns=["hour_of_day"], errors="ignore").to_parquet("data_real/ulb_cleaned.parquet", index=False)
print("\nSaved cleaned dataset to data_real/ulb_cleaned.parquet")
