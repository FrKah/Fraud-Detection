# Credit Card Fraud Detection (DTU 02807, Group 40)

- `report/`: report LaTeX and figures
- `notebooks/`: one notebook per method
  - `credit_card_fraud_eda.ipynb`: Kaggle cleaning and EDA
  - `K_means_alg.ipynb`: K-Means
  - `dbscan_ward_cure.ipynb`: DBSCAN, Ward, CURE
  - `frequent_itemsets.ipynb`: A-Priori, PCY, Multistage, Multihash, SON
  - `LSH_kNN_anomaly.ipynb`: LSH-kNN
  - `ulb_real_benchmark_and_nn.ipynb`: ULB 284k benchmark, autoencoder and MLP
- `data/`: Kaggle dataset; `data_real/`: cleaned ULB dataset
- `src/`, `scripts/`: shared algorithms and experiment scripts (run from the repo root)
- `results/`: CSV/JSON outputs used in the report

Requirements: Python >= 3.10, `numpy pandas scipy scikit-learn numba torch matplotlib pyarrow`.
