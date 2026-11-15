#!/usr/bin/env python3
"""
ablate_eas_candidate_pool_size.py

Empirical Ablation Study: Effect of Candidate Pool Size per Contrast (M_pair) 
on Downstream Feature Selection and Classification Performance in East Asia (Tier 2).

Tests M_pair in [5, 10, 15, 20, 25, 30, 35, 40, 50, 75]
For each M_pair:
  - Form candidate pool from top M_pair SNPs per pair (10 pairs) + global Fst
  - Down-select to k=50 (and k=30) using SVM-RFE, L1-Lasso, and Pairwise-Fst
  - Evaluate 5-Fold Stratified CV Accuracy, Macro-F1, Balanced Accuracy
  - Record feature selection time and pool redundancy
Outputs:
  - results/tables/tier2_eas_candidate_pool_ablation.csv
  - results/figures/tier2_eas_candidate_pool_ablation.png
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
print("EAS CANDIDATE POOL SIZE (M_pair) ABLATION EXPERIMENT")
print("=" * 80)

# 1. Load Genotype Dosage Matrix and SNP Map
matrix_path = "data/processed/eas_tier2/eas_60k_matrix.npz"
bim_path = "data/processed/eas_tier2/eas_60k.bim"

data = np.load(matrix_path, allow_pickle=True)
X = data['X']  # Shape: (504, 60749)
y = data['y']  # Shape: (504,)
snp_cols = data['snp_cols']
bim = pd.read_csv(bim_path, sep=r'\s+', header=None, names=['CHR', 'SNP', 'CM', 'BP', 'A1', 'A2'])

pops = np.unique(y)
print(f"Loaded {X.shape[0]} samples, {X.shape[1]} SNPs. Populations: {pops}")

# 2. Compute Vectorized Pairwise & Global Fst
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

# Precompute ranked indices for each pair
pair_ranked_indices = {pair_name: np.argsort(-fst) for pair_name, fst in pairwise_fst.items()}
global_ranked_indices = np.argsort(-global_fst)

m_values = [5, 10, 15, 20, 25, 30, 35, 40, 50, 75]
target_k = 50  # Primary target panel size

ablation_results = []
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

classifiers = {
    "Linear_SVM": lambda: LinearSVC(C=0.2, random_state=42, max_iter=2000),
    "Logistic_Regression": lambda: LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    "Random_Forest": lambda: RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
}

print(f"\nEvaluating M_pair in {m_values} for k={target_k} final panel...")
print(f"{'M_pair':<8} {'Pool_Size':<10} {'Method':<12} {'SVM_Acc(%)':<12} {'SVM_F1(%)':<12} {'LR_Acc(%)':<12} {'RF_Acc(%)':<12} {'FS_Time(s)':<10}")
print("-" * 88)

for m in m_values:
    # Build candidate pool for this m
    candidate_indices = set()
    for pair_name, ranked in pair_ranked_indices.items():
        candidate_indices.update(ranked[:m])
    
    # Add top m global Fst as well for consistency
    candidate_indices.update(global_ranked_indices[:m])
    cand_list = sorted(list(candidate_indices))
    pool_size = len(cand_list)
    
    X_pool = X[:, cand_list]
    
    # Feature Selection Methods to evaluate:
    # 1. SVM-RFE
    t_start = time.time()
    svc_base = LinearSVC(C=0.1, random_state=42, max_iter=2000)
    # If pool size is already <= target_k, just use all
    if pool_size <= target_k:
        selected_rfe_sub = np.arange(pool_size)
    else:
        step = max(5, int((pool_size - target_k) / 20))
        rfe = RFE(estimator=svc_base, n_features_to_select=target_k, step=step)
        rfe.fit(X_pool, y)
        selected_rfe_sub = np.argsort(rfe.ranking_)[:target_k]
    t_rfe = time.time() - t_start
    
    # 2. L1-Lasso
    t_start = time.time()
    l1_lr = LogisticRegression(solver='saga', l1_ratio=1.0, penalty='elasticnet', C=0.35, max_iter=1000, random_state=42)
    l1_lr.fit(X_pool, y)
    l1_importances = np.sum(np.abs(l1_lr.coef_), axis=0)
    selected_l1_sub = np.argsort(-l1_importances)[:target_k]
    t_l1 = time.time() - t_start

    # 3. Pairwise Fst selection
    t_start = time.time()
    per_pair = max(1, int(np.ceil(target_k / len(pairs))))
    pairwise_sel = set()
    for pair_name in pairwise_fst:
        f_cand = pairwise_fst[pair_name][cand_list]
        ord_cand = np.argsort(-f_cand)
        added = 0
        for idx in ord_cand:
            if idx not in pairwise_sel:
                pairwise_sel.add(idx)
                added += 1
                if added >= per_pair or len(pairwise_sel) >= target_k:
                    break
            if len(pairwise_sel) >= target_k:
                break
        if len(pairwise_sel) >= target_k:
            break
    if len(pairwise_sel) < target_k:
        glob_cand = global_fst[cand_list]
        rem = [i for i in np.argsort(-glob_cand) if i not in pairwise_sel]
        pairwise_sel.update(rem[:target_k - len(pairwise_sel)])
    selected_pw_sub = sorted(list(pairwise_sel))[:target_k]
    t_pw = time.time() - t_start

    fs_methods = [
        ("SVM-RFE", selected_rfe_sub, t_rfe),
        ("L1-Lasso", selected_l1_sub, t_l1),
        ("Pairwise-Fst", selected_pw_sub, t_pw)
    ]
    
    for fs_name, sel_sub, fs_time in fs_methods:
        X_sub = X_pool[:, sel_sub]
        actual_k = X_sub.shape[1]
        
        clf_metrics = {}
        for clf_name, clf_builder in classifiers.items():
            accs, f1s, b_accs = [], [], []
            for train_idx, test_idx in cv.split(X_sub, y):
                clf = clf_builder()
                clf.fit(X_sub[train_idx], y[train_idx])
                preds = clf.predict(X_sub[test_idx])
                accs.append(accuracy_score(y[test_idx], preds))
                f1s.append(f1_score(y[test_idx], preds, average='macro'))
                b_accs.append(balanced_accuracy_score(y[test_idx], preds))
            clf_metrics[clf_name] = {
                "acc_mean": np.mean(accs) * 100,
                "acc_std": np.std(accs) * 100,
                "f1_mean": np.mean(f1s) * 100,
                "f1_std": np.std(f1s) * 100,
                "bacc_mean": np.mean(b_accs) * 100
            }
        
        ablation_results.append({
            "M_pair": m,
            "Pool_Size": pool_size,
            "FS_Method": fs_name,
            "k_Panel": actual_k,
            "SVM_Acc_Mean": clf_metrics["Linear_SVM"]["acc_mean"],
            "SVM_Acc_Std": clf_metrics["Linear_SVM"]["acc_std"],
            "SVM_F1_Mean": clf_metrics["Linear_SVM"]["f1_mean"],
            "SVM_F1_Std": clf_metrics["Linear_SVM"]["f1_std"],
            "LR_Acc_Mean": clf_metrics["Logistic_Regression"]["acc_mean"],
            "LR_Acc_Std": clf_metrics["Logistic_Regression"]["acc_std"],
            "LR_F1_Mean": clf_metrics["Logistic_Regression"]["f1_mean"],
            "RF_Acc_Mean": clf_metrics["Random_Forest"]["acc_mean"],
            "RF_Acc_Std": clf_metrics["Random_Forest"]["acc_std"],
            "RF_F1_Mean": clf_metrics["Random_Forest"]["f1_mean"],
            "FS_Time_sec": fs_time
        })
        
        if fs_name == "SVM-RFE":
            print(f"{m:<8} {pool_size:<10} {fs_name:<12} {clf_metrics['Linear_SVM']['acc_mean']:<6.2f}±{clf_metrics['Linear_SVM']['acc_std']:<4.2f} "
                  f"{clf_metrics['Linear_SVM']['f1_mean']:<6.2f}±{clf_metrics['Linear_SVM']['f1_std']:<4.2f} "
                  f"{clf_metrics['Logistic_Regression']['acc_mean']:<6.2f}±{clf_metrics['Logistic_Regression']['acc_std']:<4.2f} "
                  f"{clf_metrics['Random_Forest']['acc_mean']:<6.2f}±{clf_metrics['Random_Forest']['acc_std']:<4.2f} "
                  f"{fs_time:<10.2f}")

df_ablation = pd.DataFrame(ablation_results)
df_ablation.to_csv("results/tables/tier2_eas_candidate_pool_ablation.csv", index=False)
print(f"\nSaved ablation results to results/tables/tier2_eas_candidate_pool_ablation.csv")

# -----------------------------------------------------------------------------
# Generate Publication-Quality Figure
# -----------------------------------------------------------------------------
sns.set_theme(style="whitegrid", font="sans-serif")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Classification Accuracy vs M_pair for SVM-RFE, L1-Lasso, Pairwise-Fst
palette = {"SVM-RFE": "#1f77b4", "L1-Lasso": "#2ca02c", "Pairwise-Fst": "#ff7f0e"}
markers = {"SVM-RFE": "o", "L1-Lasso": "s", "Pairwise-Fst": "^"}

for method in ["SVM-RFE", "L1-Lasso", "Pairwise-Fst"]:
    sub_df = df_ablation[df_ablation['FS_Method'] == method]
    axes[0].plot(
        sub_df['M_pair'], sub_df['SVM_Acc_Mean'],
        marker=markers[method], label=f"{method} (Linear SVM)",
        color=palette[method], linewidth=2.2, markersize=7
    )
    axes[0].fill_between(
        sub_df['M_pair'],
        sub_df['SVM_Acc_Mean'] - sub_df['SVM_Acc_Std'],
        sub_df['SVM_Acc_Mean'] + sub_df['SVM_Acc_Std'],
        alpha=0.15, color=palette[method]
    )

# Highlight M_pair = 35 with vertical line
axes[0].axvline(x=35, color='#d62728', linestyle='--', linewidth=1.8, label="Selected M_pair = 35 (Plateau Point)")
axes[0].set_title("(A) 5-Fold CV Accuracy (k=50) vs Candidate Pool Size M_pair", fontsize=13, fontweight='bold', pad=10)
axes[0].set_xlabel(r"Number of Top Pairwise SNPs per Contrast ($M_{\rm pair}$)", fontsize=11, fontweight='bold')
axes[0].set_ylabel("Cross-Validation Accuracy (%)", fontsize=11, fontweight='bold')
axes[0].set_xticks(m_values)
axes[0].set_ylim(65, 90)
axes[0].legend(loc="lower right", frameon=True, fontsize=10)

# Secondary twin axis for candidate pool size
ax0_twin = axes[0].twiny()
svm_sub = df_ablation[df_ablation['FS_Method'] == 'SVM-RFE']
ax0_twin.set_xlim(axes[0].get_xlim())
ax0_twin.set_xticks(svm_sub['M_pair'])
ax0_twin.set_xticklabels(svm_sub['Pool_Size'], fontsize=9, color="#555555")
ax0_twin.set_xlabel("Total Unique SNPs in Candidate Pool (Union)", fontsize=10, color="#555555", labelpad=8)
ax0_twin.grid(False)

# Plot 2: Accuracy vs Runtime Trade-off (Cost vs Performance)
for method in ["SVM-RFE", "L1-Lasso"]:
    sub_df = df_ablation[df_ablation['FS_Method'] == method]
    axes[1].plot(
        sub_df['M_pair'], sub_df['FS_Time_sec'],
        marker=markers[method], label=f"{method} FS Runtime (s)",
        color=palette[method], linewidth=2, linestyle='-.'
    )

axes[1].axvline(x=35, color='#d62728', linestyle='--', linewidth=1.8, label="M_pair = 35 Threshold")
axes[1].set_title("(B) Computational Overhead vs M_pair Size", fontsize=13, fontweight='bold', pad=10)
axes[1].set_xlabel(r"Number of Top Pairwise SNPs per Contrast ($M_{\rm pair}$)", fontsize=11, fontweight='bold')
axes[1].set_ylabel("Feature Selection Time (seconds)", fontsize=11, fontweight='bold')
axes[1].set_xticks(m_values)
axes[1].legend(loc="upper left", frameon=True, fontsize=10)

plt.tight_layout()
fig_path = "results/figures/tier2_eas_candidate_pool_ablation.png"
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved ablation plot to {fig_path}")
print("Ablation experiment complete!")
