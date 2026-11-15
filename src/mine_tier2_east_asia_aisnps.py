#!/usr/bin/env python3
"""
mine_tier2_east_asia_aisnps.py

From-Scratch Mining and Machine Learning Benchmarking of Novel Ancestry-Informative Markers (AISNPs)
for Intra-Continental East Asian Differentiation (Tier 2 of Hierarchical BGA).

Populations:
  - KHV: Kinh in Ho Chi Minh City, Vietnam
  - CHS: Southern Han Chinese
  - CHB: Han Chinese in Beijing, China
  - JPT: Japanese in Tokyo, Japan
  - CDX: Chinese Dai in Xishuangbanna, China

Pipeline:
  1. Input: 60,749 unlinked (LD-pruned r2 < 0.1, MAF >= 0.05, HWE >= 1e-5) SNPs from 504 EAS individuals.
  2. Pairwise Divergence Mining: Weir-Cockerham / Wright's Fst & Rosenberg's In across all 10 population pairs.
  3. Candidate Pool Extraction: Union of top pairwise discriminators (~300-350 SNPs).
  4. Multivariate Feature Selection: Pairwise-Fst, L1-Lasso, SVM-RFE, Random Forest MDI across k in [20, 30, 40, 50, 75, 100].
  5. Rigorous 5-Fold Stratified Cross-Validation Benchmarking across multiple ML classifiers.
  6. Direct comparison with Continental Panel (Sun-Li 74 on EAS, baseline 45.44%) and Random markers.
  7. Export metrics, tables, and visualization plots.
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
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, recall_score, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE

# Ensure output directories exist
os.makedirs("results/tables", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

print("=" * 80)
print("TIER 2 INTRA-CONTINENTAL AISNP MINING PIPELINE (EAST ASIA)")
print("=" * 80)

# -----------------------------------------------------------------------------
# 1. Load Genotype Dosage Matrix and SNP Map
# -----------------------------------------------------------------------------
print("\n[Step 1/6] Loading LD-pruned genotype matrix and variant annotations...")
matrix_path = "data/processed/eas_tier2/eas_60k_matrix.npz"
bim_path = "data/processed/eas_tier2/eas_60k.bim"

t0 = time.time()
data = np.load(matrix_path, allow_pickle=True)
X = data['X']  # Shape: (504, 60749), additive dosage (0, 1, 2)
y = data['y']  # Shape: (504,), population labels
snp_cols = data['snp_cols']
iids = data['iids']
print(f"Loaded {X.shape[0]} individuals and {X.shape[1]} SNPs in {time.time() - t0:.2f}s.")

# Load BIM file for physical coordinates
bim = pd.read_csv(bim_path, sep=r'\s+', header=None, names=['CHR', 'SNP', 'CM', 'BP', 'A1', 'A2'])
# Confirm exact alignment
raw_ids = np.array([s.rsplit('_', 1)[0] for s in snp_cols])
assert (raw_ids == bim['SNP'].values).all(), "SNP order in matrix and BIM must match exactly!"

pops = np.unique(y)
pop_counts = {p: int(np.sum(y == p)) for p in pops}
print("Population distribution:", pop_counts)

# -----------------------------------------------------------------------------
# 2. Vectorized Population Differentiation Screening (10 Pairwise Comparisons)
# -----------------------------------------------------------------------------
print("\n[Step 2/6] Computing vectorized pairwise Fst, delta, and Rosenberg's In...")
t0 = time.time()

# Allele frequencies per population: p = mean(dosage) / 2
freqs = {}
for p in pops:
    idx = (y == p)
    freqs[p] = np.mean(X[idx, :], axis=0) / 2.0

# 10 population pairs
pairs = []
for i in range(len(pops)):
    for j in range(i + 1, len(pops)):
        pairs.append((pops[i], pops[j]))

pairwise_fst = {}
pairwise_delta = {}
pairwise_in = {}

for p1, p2 in pairs:
    pair_name = f"{p1}_vs_{p2}"
    f1 = freqs[p1]
    f2 = freqs[p2]
    p_bar = (f1 + f2) / 2.0
    
    # Wright's / Weir-Cockerham Fst approximation for 2 populations
    denom = 4.0 * p_bar * (1.0 - p_bar)
    valid = denom > 1e-5
    fst = np.zeros_like(f1)
    fst[valid] = ((f1[valid] - f2[valid]) ** 2) / denom[valid]
    pairwise_fst[pair_name] = fst
    
    # Absolute frequency delta
    pairwise_delta[pair_name] = np.abs(f1 - f2)
    
    # Rosenberg's Informativeness for Assignment (In)
    # In = sum_k sum_i (p_ki / K) * ln(p_ki / p_bar_i)
    # For 2 populations:
    eps = 1e-9
    term1 = 0.5 * (f1 * np.log((f1 + eps) / (p_bar + eps)) + (1.0 - f1) * np.log((1.0 - f1 + eps) / (1.0 - p_bar + eps)))
    term2 = 0.5 * (f2 * np.log((f2 + eps) / (p_bar + eps)) + (1.0 - f2) * np.log((1.0 - f2 + eps) / (1.0 - p_bar + eps)))
    pairwise_in[pair_name] = term1 + term2

# Global Fst across all 5 populations
global_p_bar = np.mean([freqs[p] for p in pops], axis=0)
global_var = np.mean([(freqs[p] - global_p_bar) ** 2 for p in pops], axis=0)
global_denom = global_p_bar * (1.0 - global_p_bar) + 1e-6
global_fst = global_var / global_denom

print(f"Computed all pairwise divergence metrics across 60,749 SNPs in {time.time() - t0:.2f}s.")

# Report top SNP for each pairwise contrast
print("\nTop discriminating SNP for each population pair:")
print(f"{'Contrast':<15} {'Top SNP':<15} {'Chr:Pos':<18} {'Fst':<8} {'Delta':<8} {'In':<8}")
print("-" * 75)
for p1, p2 in pairs:
    pair_name = f"{p1}_vs_{p2}"
    fst_arr = pairwise_fst[pair_name]
    best_idx = np.argmax(fst_arr)
    snp_name = bim.iloc[best_idx]['SNP']
    chr_pos = f"Chr{bim.iloc[best_idx]['CHR']}:{bim.iloc[best_idx]['BP']}"
    print(f"{pair_name:<15} {snp_name:<15} {chr_pos:<18} {fst_arr[best_idx]:<8.4f} {pairwise_delta[pair_name][best_idx]:<8.4f} {pairwise_in[pair_name][best_idx]:<8.4f}")

# -----------------------------------------------------------------------------
# 3. Construct Candidate AISNP Pool (Union of Top Pairwise Discriminators)
# -----------------------------------------------------------------------------
print("\n[Step 3/6] Assembling candidate AISNP pool from top pairwise discriminators...")
# Take top 35 SNPs from each of the 10 pairwise comparisons
top_per_pair = 35
candidate_indices = set()

for pair_name in pairwise_fst:
    fst_arr = pairwise_fst[pair_name]
    top_indices = np.argsort(-fst_arr)[:top_per_pair]
    candidate_indices.update(top_indices)

# Add top 50 global Fst SNPs
top_global_indices = np.argsort(-global_fst)[:50]
candidate_indices.update(top_global_indices)

candidate_indices = sorted(list(candidate_indices))
print(f"Formed candidate pool of {len(candidate_indices)} unique, non-redundant intra-EAS AISNPs.")

X_pool = X[:, candidate_indices]
pool_snp_cols = snp_cols[candidate_indices]
pool_bim = bim.iloc[candidate_indices].reset_index(drop=True)

# -----------------------------------------------------------------------------
# 4. Feature Selection Methods on the Candidate Pool
# -----------------------------------------------------------------------------
print("\n[Step 4/6] Comparing Feature Selection algorithms to downselect compact panels...")

# Method 1: Stratified Pairwise-Fst Selection
def select_pairwise_fst(k):
    """Picks top ceil(k / 10) from each pair to ensure balanced pairwise coverage."""
    per_pair = max(1, int(np.ceil(k / len(pairs))))
    selected_set = set()
    for pair_name in pairwise_fst:
        fst_arr = pairwise_fst[pair_name][candidate_indices]
        order = np.argsort(-fst_arr)
        added = 0
        for idx in order:
            if idx not in selected_set:
                selected_set.add(idx)
                added += 1
                if added >= per_pair or len(selected_set) >= k:
                    break
            if len(selected_set) >= k:
                break
        if len(selected_set) >= k:
            break
    # If still less than k, fill with highest global Fst from candidate pool
    if len(selected_set) < k:
        cand_global = global_fst[candidate_indices]
        remaining = [i for i in np.argsort(-cand_global) if i not in selected_set]
        selected_set.update(remaining[:k - len(selected_set)])
    return sorted(list(selected_set)[:k])

# Method 2: L1-Penalized Logistic Regression (Lasso / Sparse Multi-task)
print("  Fitting L1-penalized Multi-class Logistic Regression for sparse feature importance...")
l1_lr = LogisticRegression(solver='saga', l1_ratio=1.0, penalty='elasticnet', C=0.35, max_iter=1000, random_state=42)
l1_lr.fit(X_pool, y)
l1_importances = np.sum(np.abs(l1_lr.coef_), axis=0)

# Method 3: Linear SVM Recursive Feature Elimination (RFE) Ranking
print("  Running Linear SVM RFE ranking on candidate pool...")
svc_base = LinearSVC(C=0.1, random_state=42, max_iter=2000)
rfe = RFE(estimator=svc_base, n_features_to_select=20, step=10)
rfe.fit(X_pool, y)
rfe_ranking = rfe.ranking_  # 1 is best

# Method 4: Random Forest Feature Importance (MDI)
print("  Fitting Random Forest for Gini impurity feature ranking...")
rf_base = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, n_jobs=-1)
rf_base.fit(X_pool, y)
rf_importances = rf_base.feature_importances_

k_values = [20, 30, 40, 50, 75, 100]

selected_subsets = {
    "Pairwise_Fst": {k: select_pairwise_fst(k) for k in k_values},
    "L1_Lasso": {k: np.argsort(-l1_importances)[:k] for k in k_values},
    "SVM_RFE": {k: np.argsort(rfe_ranking)[:k] for k in k_values},
    "Random_Forest_MDI": {k: np.argsort(-rf_importances)[:k] for k in k_values}
}

# -----------------------------------------------------------------------------
# 5. Multi-Classifier 5-Fold Stratified Cross-Validation Benchmarking
# -----------------------------------------------------------------------------
print("\n[Step 5/6] Running 5-Fold Stratified Cross-Validation benchmark...")

classifiers = {
    "Logistic_Regression": lambda: LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    "Linear_SVM": lambda: LinearSVC(C=0.2, random_state=42, max_iter=2000),
    "Random_Forest": lambda: RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

benchmark_rows = []

# 5.1 Evaluate Continental Panel Baseline (Sun-Li 74 on EAS)
# Load genotype_matrix_sunli74_eas.csv
sunli_path = "data/processed/genotype_matrix_sunli74_eas.csv"
if os.path.exists(sunli_path):
    df_sunli = pd.read_csv(sunli_path)
    if 'super_population' in df_sunli.columns:
        df_sunli = df_sunli[df_sunli['super_population'] == 'EAS'].reset_index(drop=True)
    pop_col = 'population' if 'population' in df_sunli.columns else 'POP'
    meta_cols = ['sample_id', 'population', 'super_population', 'gender', 'FID', 'IID', 'POP']
    X_sunli = df_sunli[[c for c in df_sunli.columns if c not in meta_cols]].values
    y_sunli = df_sunli[pop_col].values
    
    for clf_name, clf_builder in classifiers.items():
        accs, f1s, b_accs = [], [], []
        recalls_by_pop = {p: [] for p in pops}
        for train_idx, test_idx in cv.split(X_sunli, y_sunli):
            clf = clf_builder()
            clf.fit(X_sunli[train_idx], y_sunli[train_idx])
            preds = clf.predict(X_sunli[test_idx])
            accs.append(accuracy_score(y_sunli[test_idx], preds))
            f1s.append(f1_score(y_sunli[test_idx], preds, average='macro'))
            b_accs.append(balanced_accuracy_score(y_sunli[test_idx], preds))
            rec_per_class = recall_score(y_sunli[test_idx], preds, labels=pops, average=None)
            for p_i, p in enumerate(pops):
                recalls_by_pop[p].append(rec_per_class[p_i])
        
        row = {
            "Method": "Baseline_Continental_SunLi74",
            "k_SNPs": X_sunli.shape[1],
            "Classifier": clf_name,
            "Accuracy_Mean": np.mean(accs) * 100,
            "Accuracy_Std": np.std(accs) * 100,
            "Macro_F1_Mean": np.mean(f1s) * 100,
            "Balanced_Acc_Mean": np.mean(b_accs) * 100,
        }
        for p in pops:
            row[f"Recall_{p}"] = np.mean(recalls_by_pop[p]) * 100
        benchmark_rows.append(row)

# 5.2 Evaluate Random 50 SNPs Baseline (repeated 5 random subsets from the 60k pool)
np.random.seed(42)
random_subsets = [np.random.choice(X.shape[1], 50, replace=False) for _ in range(5)]
for clf_name, clf_builder in classifiers.items():
    rand_accs, rand_f1s, rand_baccs = [], [], []
    rand_recalls = {p: [] for p in pops}
    for rand_idx in random_subsets:
        X_rand = X[:, rand_idx]
        for train_idx, test_idx in cv.split(X_rand, y):
            clf = clf_builder()
            clf.fit(X_rand[train_idx], y[train_idx])
            preds = clf.predict(X_rand[test_idx])
            rand_accs.append(accuracy_score(y[test_idx], preds))
            rand_f1s.append(f1_score(y[test_idx], preds, average='macro'))
            rand_baccs.append(balanced_accuracy_score(y[test_idx], preds))
            rec_per_class = recall_score(y[test_idx], preds, labels=pops, average=None)
            for p_i, p in enumerate(pops):
                rand_recalls[p].append(rec_per_class[p_i])
    row = {
        "Method": "Baseline_Random_GenomeWide",
        "k_SNPs": 50,
        "Classifier": clf_name,
        "Accuracy_Mean": np.mean(rand_accs) * 100,
        "Accuracy_Std": np.std(rand_accs) * 100,
        "Macro_F1_Mean": np.mean(rand_f1s) * 100,
        "Balanced_Acc_Mean": np.mean(rand_baccs) * 100,
    }
    for p in pops:
        row[f"Recall_{p}"] = np.mean(rand_recalls[p]) * 100
    benchmark_rows.append(row)

# 5.3 Evaluate Mined Panels
for method_name, subsets in selected_subsets.items():
    for k in k_values:
        sub_indices = subsets[k]
        X_sub = X_pool[:, sub_indices]
        
        for clf_name, clf_builder in classifiers.items():
            accs, f1s, b_accs = [], [], []
            recalls_by_pop = {p: [] for p in pops}
            for train_idx, test_idx in cv.split(X_sub, y):
                clf = clf_builder()
                clf.fit(X_sub[train_idx], y[train_idx])
                preds = clf.predict(X_sub[test_idx])
                accs.append(accuracy_score(y[test_idx], preds))
                f1s.append(f1_score(y[test_idx], preds, average='macro'))
                b_accs.append(balanced_accuracy_score(y[test_idx], preds))
                rec_per_class = recall_score(y[test_idx], preds, labels=pops, average=None)
                for p_i, p in enumerate(pops):
                    recalls_by_pop[p].append(rec_per_class[p_i])
            
            row = {
                "Method": method_name,
                "k_SNPs": k,
                "Classifier": clf_name,
                "Accuracy_Mean": np.mean(accs) * 100,
                "Accuracy_Std": np.std(accs) * 100,
                "Macro_F1_Mean": np.mean(f1s) * 100,
                "Balanced_Acc_Mean": np.mean(b_accs) * 100,
            }
            for p in pops:
                row[f"Recall_{p}"] = np.mean(recalls_by_pop[p]) * 100
            benchmark_rows.append(row)

df_benchmark = pd.DataFrame(benchmark_rows)
csv_benchmark_path = "results/tables/tier2_eas_mined_snps_benchmark.csv"
df_benchmark.to_csv(csv_benchmark_path, index=False)
print(f"Saved complete benchmark results to: {csv_benchmark_path}")

# Display top results
print("\nBenchmark Summary (Top 10 Configurations vs Baselines):")
top_configs = df_benchmark.sort_values(by="Accuracy_Mean", ascending=False).head(10)
print(top_configs[['Method', 'k_SNPs', 'Classifier', 'Accuracy_Mean', 'Accuracy_Std', 'Macro_F1_Mean', 'Recall_KHV', 'Recall_CHS', 'Recall_CHB', 'Recall_JPT', 'Recall_CDX']].to_string(index=False))

# -----------------------------------------------------------------------------
# 6. Extract and Annotate Optimal Tier-2 AISNP Panel (e.g. k=40 or k=50)
# -----------------------------------------------------------------------------
print("\n[Step 6/6] Extracting and annotating the optimal Tier-2 East Asia AISNP panel...")

# Find best method and k
best_row = df_benchmark[df_benchmark['k_SNPs'] <= 50].sort_values(by="Accuracy_Mean", ascending=False).iloc[0]
best_method = best_row['Method']
best_k = int(best_row['k_SNPs'])
print(f"Optimal compact panel: Method={best_method}, k={best_k} SNPs, Accuracy={best_row['Accuracy_Mean']:.2f}% (Macro-F1: {best_row['Macro_F1_Mean']:.2f}%)")

best_pool_indices = selected_subsets[best_method][best_k]
optimal_bim = pool_bim.iloc[best_pool_indices].copy()
optimal_X = X_pool[:, best_pool_indices]

# Annotate with frequencies and maximum differentiating pair
optimal_snps_info = []
for idx_in_sub, pool_idx in enumerate(best_pool_indices):
    global_idx = candidate_indices[pool_idx]
    row_bim = bim.iloc[global_idx]
    
    # Calculate frequencies in each pop
    pop_freqs = {p: freqs[p][global_idx] for p in pops}
    
    # Find which pairwise contrast this SNP differentiates most strongly
    max_fst_val = -1.0
    best_pair_name = ""
    for pair_name in pairwise_fst:
        val = pairwise_fst[pair_name][global_idx]
        if val > max_fst_val:
            max_fst_val = val
            best_pair_name = pair_name
            
    optimal_snps_info.append({
        "Rank": idx_in_sub + 1,
        "rsID": row_bim['SNP'],
        "Chromosome": row_bim['CHR'],
        "Position_BP": row_bim['BP'],
        "Allele1": row_bim['A1'],
        "Allele2": row_bim['A2'],
        "Global_Fst": global_fst[global_idx],
        "Max_Differentiating_Pair": best_pair_name,
        "Max_Pairwise_Fst": max_fst_val,
        "Freq_CDX": pop_freqs['CDX'],
        "Freq_CHB": pop_freqs['CHB'],
        "Freq_CHS": pop_freqs['CHS'],
        "Freq_JPT": pop_freqs['JPT'],
        "Freq_KHV": pop_freqs['KHV'],
    })

df_optimal_panel = pd.DataFrame(optimal_snps_info)
csv_panel_path = "results/tables/tier2_eas_optimal_panel_snps.csv"
df_optimal_panel.to_csv(csv_panel_path, index=False)
print(f"Saved optimal panel metadata to: {csv_panel_path}")
print("\nFirst 10 SNPs of the Optimal Tier-2 East Asia Panel:")
print(df_optimal_panel[['Rank', 'rsID', 'Chromosome', 'Position_BP', 'Max_Differentiating_Pair', 'Max_Pairwise_Fst', 'Freq_KHV', 'Freq_CHS', 'Freq_JPT']].head(10).to_string(index=False))

# -----------------------------------------------------------------------------
# 7. Generate Publication-Quality Visualizations
# -----------------------------------------------------------------------------
print("\nGenerating figures...")

# Figure 1: Accuracy vs k_SNPs across Feature Selection Methods
plt.figure(figsize=(10, 6), dpi=300)
palette = sns.color_palette("tab10")

# Group by Method and k_SNPs (averaging across classifiers or taking best classifier)
method_styles = {
    "Pairwise_Fst": ("-o", "#1f77b4"),
    "L1_Lasso": ("-s", "#2ca02c"),
    "SVM_RFE": ("-^", "#d62728"),
    "Random_Forest_MDI": ("-d", "#9467bd")
}

for method, (marker_style, col) in method_styles.items():
    sub = df_benchmark[(df_benchmark['Method'] == method) & (df_benchmark['Classifier'] == 'Linear_SVM')]
    if not sub.empty:
        plt.plot(sub['k_SNPs'], sub['Accuracy_Mean'], marker_style, label=f"{method} (Linear SVM)", color=col, linewidth=2, markersize=7)

# Add Continental Panel Sun-Li 74 Baseline
sunli_acc = df_benchmark[df_benchmark['Method'] == 'Baseline_Continental_SunLi74']['Accuracy_Mean'].mean()
plt.axhline(sunli_acc, color='#ff7f0e', linestyle='--', linewidth=2, label=f'Continental Baseline (Sun-Li 74): {sunli_acc:.1f}%')

# Add Random Baseline
rand_acc = df_benchmark[df_benchmark['Method'] == 'Baseline_Random_GenomeWide']['Accuracy_Mean'].mean()
plt.axhline(rand_acc, color='gray', linestyle=':', linewidth=1.5, label=f'Random 50 SNPs Baseline: {rand_acc:.1f}%')

plt.title("Intra-East Asian Differentiation (Tier 2): Accuracy vs Number of AISNPs", fontsize=13, fontweight='bold', pad=12)
plt.xlabel("Number of Mined AISNPs (k)", fontsize=11, fontweight='bold')
plt.ylabel("5-Fold CV Accuracy (%)", fontsize=11, fontweight='bold')
plt.ylim(35, 100)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=9, loc='lower right')
plt.tight_layout()
fig1_path = "results/figures/tier2_eas_accuracy_vs_k.png"
plt.savefig(fig1_path)
plt.close()
print(f"Saved figure 1: {fig1_path}")

# Figure 2: Confusion Matrix of the Optimal Panel
# Compute out-of-fold predictions
oof_preds = np.empty_like(y, dtype=object)
best_clf = LinearSVC(C=0.2, random_state=42, max_iter=2000)
for train_idx, test_idx in cv.split(optimal_X, y):
    best_clf.fit(optimal_X[train_idx], y[train_idx])
    oof_preds[test_idx] = best_clf.predict(optimal_X[test_idx])

cm = confusion_matrix(y, oof_preds, labels=pops)
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

plt.figure(figsize=(7, 6), dpi=300)
sns.heatmap(cm_norm, annot=True, fmt=".1f", cmap="Blues", cbar=True,
            xticklabels=pops, yticklabels=pops, annot_kws={"size": 11, "weight": "bold"})
plt.title(f"Confusion Matrix: Tier-2 East Asia AISNP Panel (k={best_k} SNPs)\nOverall Accuracy: {best_row['Accuracy_Mean']:.2f}%", fontsize=12, fontweight='bold', pad=12)
plt.xlabel("Predicted Population", fontsize=11, fontweight='bold')
plt.ylabel("True Population (1000 Genomes Phase 3)", fontsize=11, fontweight='bold')
plt.tight_layout()
fig2_path = "results/figures/tier2_eas_confusion_matrix.png"
plt.savefig(fig2_path)
plt.close()
print(f"Saved figure 2: {fig2_path}")

# Figure 3: PCA 2D Projection of the 504 Individuals using Optimal Panel
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(optimal_X)
exp_var = pca.explained_variance_ratio_ * 100

plt.figure(figsize=(8, 6), dpi=300)
pop_colors = {
    'KHV': '#e41a1c',  # Red
    'CHS': '#377eb8',  # Blue
    'CHB': '#4daf4a',  # Green
    'JPT': '#984ea3',  # Purple
    'CDX': '#ff7f00'   # Orange
}

for p in pops:
    idx = (y == p)
    plt.scatter(X_pca[idx, 0], X_pca[idx, 1], label=f"{p} (N={np.sum(idx)})", 
                color=pop_colors[p], alpha=0.8, edgecolors='k', linewidth=0.5, s=55)

plt.title(f"PCA Projection of East Asian Individuals (N=504)\nUsing Optimal {best_k}-AISNP Panel Mined from Scratch", fontsize=12, fontweight='bold', pad=12)
plt.xlabel(f"Principal Component 1 ({exp_var[0]:.2f}% variance)", fontsize=11, fontweight='bold')
plt.ylabel(f"Principal Component 2 ({exp_var[1]:.2f}% variance)", fontsize=11, fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.4)
plt.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=10, loc='best')
plt.tight_layout()
fig3_path = "results/figures/tier2_eas_pca_projection.png"
plt.savefig(fig3_path)
plt.close()
print(f"Saved figure 3: {fig3_path}")

# Figure 4: Heatmap of Allele Frequencies for Top 25 Mined SNPs
plt.figure(figsize=(10, 8), dpi=300)
top_plot_snps = df_optimal_panel.head(25)
freq_matrix = top_plot_snps[['Freq_CDX', 'Freq_KHV', 'Freq_CHS', 'Freq_CHB', 'Freq_JPT']].values
row_labels = [f"{r['rsID']} (Chr{r['Chromosome']})" for _, r in top_plot_snps.iterrows()]

sns.heatmap(freq_matrix, annot=True, fmt=".2f", cmap="YlGnBu", cbar=True,
            xticklabels=['CDX', 'KHV', 'CHS', 'CHB', 'JPT'], yticklabels=row_labels)
plt.title(f"Allele Frequencies of Top 25 Mined AISNPs Across 5 East Asian Populations", fontsize=12, fontweight='bold', pad=12)
plt.xlabel("Population", fontsize=11, fontweight='bold')
plt.ylabel("Discovered Ancestry Informative Marker", fontsize=11, fontweight='bold')
plt.tight_layout()
fig4_path = "results/figures/tier2_eas_top_snps_heatmap.png"
plt.savefig(fig4_path)
plt.close()
print(f"Saved figure 4: {fig4_path}")

print("\n" + "=" * 80)
print("MINING AND BENCHMARKING COMPLETE SUCCESSFULLY!")
print("=" * 80)
