#!/usr/bin/env python3
"""
run_afr_harmonized_cartesian.py

Harmonizes AFR to use the exact same Cartesian candidate pool grid as the other 4 continents:
  M_pair in [20, 30, 40, 50]
  4 Feature Selection Methods: SVM-RFE, L1-Lasso, Random-Forest-MDI, Pairwise-Fst
  10 Panel Sizes k: [20, 30, 40, 50, 60, 70, 75, 80, 90, 100]
  4 Classifiers: Linear_SVM, Logistic_Regression, Random_Forest, RBF_SVM
  5-Fold Stratified Cross-Validation

Updates:
  - results/tables/tier2_cartesian_ablation_afr.csv (640 rows)
  - results/tables/tier2_cartesian_master_benchmark.csv (3200 rows total, 640 per continent)
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

os.makedirs("results/tables", exist_ok=True)

# 1. Load Data
matrix_path = "data/processed/afr_tier2/afr_unlinked_matrix.npz"
data = np.load(matrix_path, allow_pickle=True)
X = data['X']
y = data['y']
pops = np.unique(y)
n_samples, n_snps = X.shape
print(f"Loaded AFR: {n_samples} samples, {n_snps} unlinked SNPs across {len(pops)} populations: {list(pops)}")

# 2. Compute Pairwise & Global Fst
freqs = {p: np.mean(X[y == p, :], axis=0) / 2.0 for p in pops}
pairs = [(pops[i], pops[j]) for i in range(len(pops)) for j in range(i + 1, len(pops))]

pairwise_fst = {}
for p1, p2 in pairs:
    pair_name = f"{p1}_vs_{p2}"
    f1 = freqs[p1]
    f2 = freqs[p2]
    p_bar = (f1 + f2) / 2.0
    denom = 4.0 * p_bar * (1.0 - p_bar)
    valid = denom > 1e-5
    fst = np.zeros_like(f1)
    fst[valid] = ((f1[valid] - f2[valid]) ** 2) / denom[valid]
    pairwise_fst[pair_name] = fst

global_p_bar = np.mean([freqs[p] for p in pops], axis=0)
global_var = np.mean([(freqs[p] - global_p_bar) ** 2 for p in pops], axis=0)
global_denom = global_p_bar * (1.0 - global_p_bar) + 1e-6
global_fst = global_var / global_denom

pair_ranked_indices = {p: np.argsort(-fst) for p, fst in pairwise_fst.items()}
global_ranked_indices = np.argsort(-global_fst)

# Exact same M_pair grid as EAS, EUR, SAS, AMR
m_grid = [20, 30, 40, 50]
m_global_ratio = 1.4

# Target k values
k_grid = [20, 30, 40, 50, 60, 70, 75, 80, 90, 100]

classifiers = {
    "Linear_SVM": lambda: LinearSVC(C=0.2, random_state=42, max_iter=1000, tol=1e-3),
    "Logistic_Regression": lambda: LogisticRegression(solver='lbfgs', C=1.0, max_iter=250, random_state=42),
    "Random_Forest": lambda: RandomForestClassifier(n_estimators=60, max_depth=8, random_state=42, n_jobs=2),
    "RBF_SVM": lambda: SVC(C=2.0, kernel='rbf', gamma='scale', random_state=42)
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
afr_records = []

for m in m_grid:
    t_m0 = time.time()
    cand_set = set()
    for p_name, ranked in pair_ranked_indices.items():
        cand_set.update(ranked[:m])
    m_glob = int(m * m_global_ratio)
    cand_set.update(global_ranked_indices[:m_glob])
    cand_list = sorted(list(cand_set))
    pool_size = len(cand_list)
    X_pool = X[:, cand_list]
    print(f"\n--- AFR | M_pair = {m:2d} -> Candidate Pool: {pool_size} SNPs ---")
    
    # 4 Feature Selection Methods
    # 1. Pairwise-Fst Stratified ranking
    def get_pw_fst_ranking():
        per_pair = max(1, int(np.ceil(pool_size / len(pairs))))
        sel = []
        sel_set = set()
        for p_name in pairwise_fst:
            f_arr = pairwise_fst[p_name][cand_list]
            ord_c = np.argsort(-f_arr)
            added = 0
            for idx in ord_c:
                if idx not in sel_set:
                    sel.append(idx)
                    sel_set.add(idx)
                    added += 1
                    if added >= per_pair:
                        break
        g_arr = global_fst[cand_list]
        for idx in np.argsort(-g_arr):
            if idx not in sel_set:
                sel.append(idx)
                sel_set.add(idx)
        return np.array(sel)
    pw_fst_ranking = get_pw_fst_ranking()
    
    # 2. L1-Lasso
    l1_lr = LogisticRegression(solver='saga', l1_ratio=1.0, penalty='elasticnet', C=0.35, max_iter=500, random_state=42, tol=1e-3)
    l1_lr.fit(X_pool, y)
    l1_ranking = np.argsort(-np.sum(np.abs(l1_lr.coef_), axis=0))
    
    # 3. SVM-RFE
    svc_base = LinearSVC(C=0.1, random_state=42, max_iter=1500)
    step = max(5, int(pool_size / 25))
    rfe = RFE(estimator=svc_base, n_features_to_select=min(k_grid), step=step)
    rfe.fit(X_pool, y)
    rfe_ranking = np.argsort(rfe.ranking_)
    
    # 4. Random Forest MDI
    rf_feat = RandomForestClassifier(n_estimators=80, max_depth=10, random_state=42, n_jobs=2)
    rf_feat.fit(X_pool, y)
    rf_ranking = np.argsort(-rf_feat.feature_importances_)
    
    fs_rankings = {
        "SVM-RFE": rfe_ranking,
        "L1-Lasso": l1_ranking,
        "Pairwise-Fst": pw_fst_ranking,
        "Random-Forest-MDI": rf_ranking
    }
    
    # Evaluate Cartesian Product across k and 4 classifiers
    for fs_name, ranking in fs_rankings.items():
        for k in k_grid:
            if k > pool_size:
                continue
            sel_idx = ranking[:k]
            X_sub = X_pool[:, sel_idx]
            
            for clf_name, clf_builder in classifiers.items():
                accs, f1s, baccs = [], [], []
                for tr, te in cv.split(X_sub, y):
                    clf = clf_builder()
                    clf.fit(X_sub[tr], y[tr])
                    preds = clf.predict(X_sub[te])
                    accs.append(accuracy_score(y[te], preds))
                    f1s.append(f1_score(y[te], preds, average='macro'))
                    baccs.append(balanced_accuracy_score(y[te], preds))
                
                afr_records.append({
                    "Superpopulation": "AFR",
                    "M_pair": m,
                    "Pool_Size": pool_size,
                    "FS_Method": fs_name,
                    "k_Panel": k,
                    "Classifier": clf_name,
                    "Accuracy_Mean": np.mean(accs) * 100.0,
                    "Accuracy_Std": np.std(accs) * 100.0,
                    "Macro_F1_Mean": np.mean(f1s),
                    "Balanced_Acc_Mean": np.mean(baccs) * 100.0
                })
    print(f"Completed M_pair={m} in {time.time()-t_m0:.1f}s.")

df_afr = pd.DataFrame(afr_records)
df_afr.to_csv("results/tables/tier2_cartesian_ablation_afr.csv", index=False)
print(f"\nSaved updated AFR Cartesian ablation to results/tables/tier2_cartesian_ablation_afr.csv ({len(df_afr)} rows)")

# Update Master table
master_records = []
for sp in ["EAS", "EUR", "SAS", "AMR"]:
    csv_p = f"results/tables/tier2_cartesian_ablation_{sp.lower()}.csv"
    if os.path.exists(csv_p):
        master_records.append(pd.read_csv(csv_p))
master_records.append(df_afr)
master_df = pd.concat(master_records, ignore_index=True)
master_df.to_csv("results/tables/tier2_cartesian_master_benchmark.csv", index=False)
print(f"Saved updated master benchmark to results/tables/tier2_cartesian_master_benchmark.csv ({len(master_df)} rows)")
