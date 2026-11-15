#!/usr/bin/env python3
"""
benchmark_eas_multik_ablation.py

Comprehensive 2D Grid Ablation:
Evaluating Candidate Pool Size (M_pair in [15, 20, 25, 30, 35, 40, 50, 75])
across multiple panel sizes (k in [20, 30, 50, 75, 100])
and 4 Feature Selection Methods:
  1. SVM-RFE
  2. L1-Lasso
  3. Pairwise-Fst
  4. Random Forest MDI (and Rosenberg's In)

Evaluates 5-Fold Stratified CV Accuracy, Macro-F1, Balanced Accuracy on Linear SVM & Logistic Regression.
Saves:
  - results/tables/tier2_eas_multik_candidate_ablation.csv
  - results/figures/tier2_eas_multik_candidate_ablation.png
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from sklearn.feature_selection import RFE

os.makedirs("results/tables", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

print("=" * 80)
print("EAS CANDIDATE POOL (M_pair) vs PANEL SIZE (k) MULTI-METHOD 2D GRID BENCHMARK")
print("=" * 80)

# 1. Load Genotype Dosage Matrix and Metadata
matrix_path = "data/processed/eas_tier2/eas_60k_matrix.npz"
bim_path = "data/processed/eas_tier2/eas_60k.bim"

data = np.load(matrix_path, allow_pickle=True)
X = data['X']  # Shape: (504, 60749)
y = data['y']  # Shape: (504,)
snp_cols = data['snp_cols']
bim = pd.read_csv(bim_path, sep=r'\s+', header=None, names=['CHR', 'SNP', 'CM', 'BP', 'A1', 'A2'])

pops = np.unique(y)
print(f"Loaded {X.shape[0]} samples, {X.shape[1]} SNPs across 5 EAS populations: {pops}")

# 2. Vectorized Pairwise & Global Fst, and Rosenberg In
freqs = {p: np.mean(X[y == p, :], axis=0) / 2.0 for p in pops}
pairs = []
for i in range(len(pops)):
    for j in range(i + 1, len(pops)):
        pairs.append((pops[i], pops[j]))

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

# Multi-class Rosenberg In
eps = 1e-9
K_pops = len(pops)
rosenberg_in = np.zeros(X.shape[1])
for p in pops:
    p_k = freqs[p]
    term1 = (p_k / K_pops) * np.log((p_k + eps) / (global_p_bar + eps))
    term2 = ((1.0 - p_k) / K_pops) * np.log((1.0 - p_k + eps) / (1.0 - global_p_bar + eps))
    rosenberg_in += term1 + term2

# Ranked order per pair
pair_ranked_indices = {pair_name: np.argsort(-fst) for pair_name, fst in pairwise_fst.items()}
global_ranked_indices = np.argsort(-global_fst)

m_values = [15, 20, 25, 30, 35, 40, 50, 75]
k_values = [20, 30, 50, 75, 100]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

records = []

print(f"\nRunning 2D Grid Ablation (8 M_pair values x 4 FS methods x 5 k values)...")

for m in m_values:
    # 1. Construct Candidate Pool
    candidate_indices = set()
    for pair_name, ranked in pair_ranked_indices.items():
        candidate_indices.update(ranked[:m])
    candidate_indices.update(global_ranked_indices[:m])
    cand_list = sorted(list(candidate_indices))
    pool_size = len(cand_list)
    X_pool = X[:, cand_list]
    
    print(f"\n---> M_pair = {m:2d} | Candidate Pool Size = {pool_size} SNPs")
    
    # Method 1: SVM-RFE Ranking
    t0 = time.time()
    svc_base = LinearSVC(C=0.1, random_state=42, max_iter=2000)
    # Step size proportional to pool size to be fast
    step = max(5, int(pool_size / 25))
    rfe = RFE(estimator=svc_base, n_features_to_select=min(k_values), step=step)
    rfe.fit(X_pool, y)
    rfe_ranking = np.argsort(rfe.ranking_)
    t_rfe = time.time() - t0
    
    # Method 2: L1-Lasso Ranking
    t0 = time.time()
    l1_lr = LogisticRegression(solver='saga', l1_ratio=1.0, penalty='elasticnet', C=0.35, max_iter=1000, random_state=42)
    l1_lr.fit(X_pool, y)
    l1_weights = np.sum(np.abs(l1_lr.coef_), axis=0)
    l1_ranking = np.argsort(-l1_weights)
    t_l1 = time.time() - t0
    
    # Method 3: Random Forest MDI Ranking
    t0 = time.time()
    rf_base = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
    rf_base.fit(X_pool, y)
    rf_ranking = np.argsort(-rf_base.feature_importances_)
    t_rf = time.time() - t0
    
    # Method 4: Stratified Pairwise-Fst Selection function
    def get_pairwise_fst_sub(target_k):
        per_pair = max(1, int(np.ceil(target_k / len(pairs))))
        sel = set()
        for pair_name in pairwise_fst:
            f_cand = pairwise_fst[pair_name][cand_list]
            ord_c = np.argsort(-f_cand)
            added = 0
            for idx in ord_c:
                if idx not in sel:
                    sel.add(idx)
                    added += 1
                    if added >= per_pair or len(sel) >= target_k:
                        break
                if len(sel) >= target_k:
                    break
            if len(sel) >= target_k:
                break
        if len(sel) < target_k:
            g_cand = global_fst[cand_list]
            rem = [i for i in np.argsort(-g_cand) if i not in sel]
            sel.update(rem[:target_k - len(sel)])
        return sorted(list(sel))[:target_k]

    fs_methods = {
        "SVM-RFE": lambda k: rfe_ranking[:min(k, pool_size)],
        "L1-Lasso": lambda k: l1_ranking[:min(k, pool_size)],
        "Pairwise-Fst": lambda k: get_pairwise_fst_sub(min(k, pool_size)),
        "RandomForest-MDI": lambda k: rf_ranking[:min(k, pool_size)]
    }
    
    for fs_name, selector in fs_methods.items():
        for k in k_values:
            if k > pool_size:
                continue  # Pool does not have enough features
            
            selected_indices = selector(k)
            actual_k = len(selected_indices)
            X_sub = X_pool[:, selected_indices]
            
            # 5-Fold Stratified CV on Linear SVM and Logistic Regression
            svm_accs, svm_f1s = [], []
            lr_accs, lr_f1s = [], []
            
            for train_idx, test_idx in cv.split(X_sub, y):
                # Linear SVM
                clf_svm = LinearSVC(C=0.2, random_state=42, max_iter=2000)
                clf_svm.fit(X_sub[train_idx], y[train_idx])
                p_svm = clf_svm.predict(X_sub[test_idx])
                svm_accs.append(accuracy_score(y[test_idx], p_svm))
                svm_f1s.append(f1_score(y[test_idx], p_svm, average='macro'))
                
                # Logistic Regression
                clf_lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
                clf_lr.fit(X_sub[train_idx], y[train_idx])
                p_lr = clf_lr.predict(X_sub[test_idx])
                lr_accs.append(accuracy_score(y[test_idx], p_lr))
                lr_f1s.append(f1_score(y[test_idx], p_lr, average='macro'))
            
            records.append({
                "M_pair": m,
                "Pool_Size": pool_size,
                "FS_Method": fs_name,
                "k_Panel": actual_k,
                "SVM_Acc_Mean": np.mean(svm_accs) * 100,
                "SVM_Acc_Std": np.std(svm_accs) * 100,
                "SVM_F1_Mean": np.mean(svm_f1s) * 100,
                "LR_Acc_Mean": np.mean(lr_accs) * 100,
                "LR_Acc_Std": np.std(lr_accs) * 100,
                "LR_F1_Mean": np.mean(lr_f1s) * 100
            })

df_grid = pd.DataFrame(records)
out_csv = "results/tables/tier2_eas_multik_candidate_ablation.csv"
df_grid.to_csv(out_csv, index=False)
print(f"\nSaved multi-k grid ablation results to {out_csv}")

# -----------------------------------------------------------------------------
# Generate Comprehensive Multi-Panel Publication Figure
# -----------------------------------------------------------------------------
sns.set_theme(style="whitegrid", font="sans-serif")
fig, axes = plt.subplots(2, 2, figsize=(18, 13))

# Panel A: SVM-RFE Accuracy vs M_pair across all k panels
ax = axes[0, 0]
sub_rfe = df_grid[df_grid['FS_Method'] == 'SVM-RFE']
palette_k = {20: "#1f77b4", 30: "#ff7f0e", 50: "#2ca02c", 75: "#d62728", 100: "#9467bd"}
markers_k = {20: "o", 30: "s", 50: "^", 75: "D", 100: "p"}

for k in k_values:
    k_df = sub_rfe[sub_rfe['k_Panel'] == k]
    ax.plot(
        k_df['M_pair'], k_df['SVM_Acc_Mean'],
        marker=markers_k[k], label=f"k = {k} SNPs",
        color=palette_k[k], linewidth=2.2, markersize=7
    )
    ax.fill_between(
        k_df['M_pair'],
        k_df['SVM_Acc_Mean'] - k_df['SVM_Acc_Std'],
        k_df['SVM_Acc_Mean'] + k_df['SVM_Acc_Std'],
        alpha=0.12, color=palette_k[k]
    )

ax.axvline(x=35, color='black', linestyle='--', linewidth=1.5, alpha=0.7, label="M_pair = 35 Point")
ax.set_title("(A) SVM-RFE: 5-Fold CV Accuracy vs M_pair across Panel Sizes (k)", fontsize=12, fontweight='bold', pad=10)
ax.set_xlabel("Number of Top Pairwise SNPs per Contrast (M_pair)", fontsize=10, fontweight='bold')
ax.set_ylabel("Linear SVM Accuracy (%)", fontsize=10, fontweight='bold')
ax.set_xticks(m_values)
ax.set_ylim(60, 100)
ax.legend(loc="lower right", frameon=True, fontsize=9)

# Panel B: L1-Lasso Accuracy vs M_pair across all k panels
ax = axes[0, 1]
sub_l1 = df_grid[df_grid['FS_Method'] == 'L1-Lasso']
for k in k_values:
    k_df = sub_l1[sub_l1['k_Panel'] == k]
    ax.plot(
        k_df['M_pair'], k_df['SVM_Acc_Mean'],
        marker=markers_k[k], label=f"k = {k} SNPs",
        color=palette_k[k], linewidth=2.2, markersize=7
    )

ax.axvline(x=35, color='black', linestyle='--', linewidth=1.5, alpha=0.7, label="M_pair = 35 Point")
ax.set_title("(B) L1-Lasso: 5-Fold CV Accuracy vs M_pair across Panel Sizes (k)", fontsize=12, fontweight='bold', pad=10)
ax.set_xlabel("Number of Top Pairwise SNPs per Contrast (M_pair)", fontsize=10, fontweight='bold')
ax.set_ylabel("Linear SVM Accuracy (%)", fontsize=10, fontweight='bold')
ax.set_xticks(m_values)
ax.set_ylim(60, 100)
ax.legend(loc="lower right", frameon=True, fontsize=9)

# Panel C: Comparison of 4 Feature Selection Methods at k = 50 vs M_pair
ax = axes[1, 0]
method_colors = {
    "SVM-RFE": "#1f77b4", "L1-Lasso": "#2ca02c", 
    "Pairwise-Fst": "#ff7f0e", "RandomForest-MDI": "#8c564b"
}
method_markers = {
    "SVM-RFE": "o", "L1-Lasso": "s", 
    "Pairwise-Fst": "^", "RandomForest-MDI": "v"
}

for method in fs_methods.keys():
    m_df = df_grid[(df_grid['FS_Method'] == method) & (df_grid['k_Panel'] == 50)]
    ax.plot(
        m_df['M_pair'], m_df['SVM_Acc_Mean'],
        marker=method_markers[method], label=f"{method}",
        color=method_colors[method], linewidth=2.2, markersize=7
    )

ax.axvline(x=35, color='red', linestyle='--', linewidth=1.6, label="M_pair = 35 Optimal Point")
ax.set_title("(C) Method Comparison at Standard Panel (k = 50 SNPs)", fontsize=12, fontweight='bold', pad=10)
ax.set_xlabel("Number of Top Pairwise SNPs per Contrast (M_pair)", fontsize=10, fontweight='bold')
ax.set_ylabel("Linear SVM Accuracy (%)", fontsize=10, fontweight='bold')
ax.set_xticks(m_values)
ax.set_ylim(65, 92)
ax.legend(loc="lower right", frameon=True, fontsize=9)

# Panel D: Comparison of 4 Feature Selection Methods at High-Accuracy Panel (k = 100 SNPs)
ax = axes[1, 1]
for method in fs_methods.keys():
    m_df = df_grid[(df_grid['FS_Method'] == method) & (df_grid['k_Panel'] == 100)]
    ax.plot(
        m_df['M_pair'], m_df['SVM_Acc_Mean'],
        marker=method_markers[method], label=f"{method}",
        color=method_colors[method], linewidth=2.2, markersize=7
    )

ax.axvline(x=35, color='red', linestyle='--', linewidth=1.6, label="M_pair = 35 Optimal Point")
ax.set_title("(D) Method Comparison at High-Resolution Panel (k = 100 SNPs)", fontsize=12, fontweight='bold', pad=10)
ax.set_xlabel("Number of Top Pairwise SNPs per Contrast (M_pair)", fontsize=10, fontweight='bold')
ax.set_ylabel("Linear SVM Accuracy (%)", fontsize=10, fontweight='bold')
ax.set_xticks(m_values)
ax.set_ylim(70, 98)
ax.legend(loc="lower right", frameon=True, fontsize=9)

plt.tight_layout()
out_png = "results/figures/tier2_eas_multik_candidate_ablation.png"
plt.savefig(out_png, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved comprehensive 4-panel figure to {out_png}")
print("Experiment successfully completed!")
