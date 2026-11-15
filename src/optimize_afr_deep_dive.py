#!/usr/bin/env python3
"""
optimize_afr_deep_dive.py

Exhaustive Deep-Dive Investigation and Optimization for Africa (AFR) Tier-2 Differentiation:
  Addresses user requests:
    - Change M_pair (tested larger pools: 20, 35, 50)
    - Targeted Hard-Pair Re-weighting (boosting subtle pairs: ESN vs YRI, GWD vs MSL, ACB vs ASW, etc.)
    - Expand Mined k (50, 75, 90, 100, 110, 120, 130, 140, 150, 160, 180, 200)
    - Advanced & Tuned Classifiers:
        * Linear SVM (C=0.2, 0.5, 1.0)
        * Logistic Regression (C=1.0, 2.0)
        * RBF SVM (C=2.0)
        * LDA with Ledoit-Wolf Shrinkage
        * Tuned Multi-Layer Perceptron (MLP)
        * HistGradientBoosting

Outputs:
  - results/tables/tier2_afr_deep_dive_optimization.csv
  - results/figures/tier2_afr_deep_dive_optimization.png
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
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, recall_score, precision_score, confusion_matrix

os.makedirs("results/tables", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

print("=" * 80, flush=True)
print("TIER 2 AFRICA (AFR) DEEP-DIVE ADVANCED OPTIMIZATION", flush=True)
print("=" * 80, flush=True)

# 1. Load Data
t0 = time.time()
data = np.load('data/processed/afr_tier2/afr_unlinked_matrix.npz', allow_pickle=True)
X = data['X']
y = data['y']
pops = sorted(list(np.unique(y)))
n_samples, n_snps = X.shape
print(f"Loaded {n_samples} individuals, {n_snps} unlinked SNPs across {len(pops)} populations: {pops}", flush=True)

# 2. Pairwise & Global Fst
freqs = {p: np.mean(X[y == p, :], axis=0) / 2.0 for p in pops}
pairs = [(pops[i], pops[j]) for i in range(len(pops)) for j in range(i+1, len(pops))]

pairwise_fst = {}
for p1, p2 in pairs:
    f1, f2 = freqs[p1], freqs[p2]
    p_bar = (f1 + f2) / 2.0
    denom = 4.0 * p_bar * (1.0 - p_bar)
    valid = denom > 1e-5
    fst = np.zeros_like(f1)
    fst[valid] = ((f1[valid] - f2[valid]) ** 2) / denom[valid]
    pairwise_fst[f"{p1}_vs_{p2}"] = fst

global_p_bar = np.mean([freqs[p] for p in pops], axis=0)
global_var = np.mean([(freqs[p] - global_p_bar) ** 2 for p in pops], axis=0)
global_denom = global_p_bar * (1.0 - global_p_bar) + 1e-6
global_fst = global_var / global_denom

pair_ranked = {p: np.argsort(-fst) for p, fst in pairwise_fst.items()}
global_ranked = np.argsort(-global_fst)

hard_pairs = ["ESN_vs_YRI", "GWD_vs_MSL", "ACB_vs_ASW", "ACB_vs_YRI", "ACB_vs_ESN"]
print(f"Targeted 5 Hard Pairs: {hard_pairs}", flush=True)

# 3. Define Candidate Pool Strategies
pool_strategies = {}

# Strategy 1: Standard M=20
cand_1 = set()
for p_name, r in pair_ranked.items():
    cand_1.update(r[:20])
cand_1.update(global_ranked[:30])
pool_strategies["M_pair_20"] = sorted(list(cand_1))

# Strategy 2: Standard M=35
cand_2 = set()
for p_name, r in pair_ranked.items():
    cand_2.update(r[:35])
cand_2.update(global_ranked[:50])
pool_strategies["M_pair_35"] = sorted(list(cand_2))

# Strategy 3: Standard M=50
cand_3 = set()
for p_name, r in pair_ranked.items():
    cand_3.update(r[:50])
cand_3.update(global_ranked[:75])
pool_strategies["M_pair_50"] = sorted(list(cand_3))

# Strategy 4: HardPair_Boosted_M20_H60 (Base M=20, Hard M=60)
cand_4 = set()
for p_name, r in pair_ranked.items():
    limit = 60 if p_name in hard_pairs else 20
    cand_4.update(r[:limit])
cand_4.update(global_ranked[:35])
pool_strategies["HardPair_Boosted_M20_H60"] = sorted(list(cand_4))

# Strategy 5: HardPair_Boosted_M30_H90 (Base M=30, Hard M=90)
cand_5 = set()
for p_name, r in pair_ranked.items():
    limit = 90 if p_name in hard_pairs else 30
    cand_5.update(r[:limit])
cand_5.update(global_ranked[:50])
pool_strategies["HardPair_Boosted_M30_H90"] = sorted(list(cand_5))

for s_name, s_cand in pool_strategies.items():
    print(f"  Strategy '{s_name}': {len(s_cand)} candidate SNPs in pool.", flush=True)

# 4. Feature Selection Rankings per Strategy
print("\nFitting Feature Selection Rankings (SVM-RFE & L1-Lasso)...", flush=True)
fs_rankings_by_strategy = {}

for s_name, s_cand in pool_strategies.items():
    X_pool = X[:, s_cand]
    pool_sz = len(s_cand)
    t_fs0 = time.time()
    
    # 4.1 SVM-RFE
    svc_base = LinearSVC(C=0.1, random_state=42, max_iter=2000)
    step = max(10, pool_sz // 20)
    rfe = RFE(estimator=svc_base, n_features_to_select=30, step=step)
    rfe.fit(X_pool, y)
    rfe_rank = np.argsort(rfe.ranking_)
    
    # 4.2 Fast L1-Lasso via saga with tol=1e-2
    l1_lr = LogisticRegression(solver='saga', l1_ratio=1.0, C=0.35, max_iter=250, tol=1e-2, random_state=42)
    l1_lr.fit(X_pool, y)
    l1_rank = np.argsort(-np.sum(np.abs(l1_lr.coef_), axis=0))
    
    fs_rankings_by_strategy[s_name] = {
        "SVM-RFE": rfe_rank,
        "L1-Lasso": l1_rank
    }
    print(f"  Completed FS for {s_name} ({pool_sz} SNPs) in {time.time()-t_fs0:.1f}s.", flush=True)

# 5. Classifier Suite
classifiers = {
    "Linear_SVM_C0.2": lambda: LinearSVC(C=0.2, random_state=42, max_iter=1500),
    "Linear_SVM_C0.5": lambda: LinearSVC(C=0.5, random_state=42, max_iter=1500),
    "Linear_SVM_C1.0": lambda: LinearSVC(C=1.0, random_state=42, max_iter=1500),
    "Logistic_Regression_C1.0": lambda: LogisticRegression(solver='lbfgs', C=1.0, max_iter=300, random_state=42),
    "Logistic_Regression_C2.0": lambda: LogisticRegression(solver='lbfgs', C=2.0, max_iter=300, random_state=42),
    "RBF_SVM_C2.0": lambda: SVC(C=2.0, kernel='rbf', random_state=42),
    "LDA_Shrinkage": lambda: LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'),
    "HistGradientBoosting": lambda: HistGradientBoostingClassifier(max_iter=35, learning_rate=0.08, max_leaf_nodes=15, random_state=42),
    "MLP_NeuralNet": lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=100, early_stopping=True, alpha=1e-3, random_state=42)
}

# 6. Evaluation Grid
k_eval_grid = [50, 75, 90, 100, 110, 120, 130, 140, 150, 160, 180, 200]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

records = []
detailed_preds = {}

print("\nRunning Stratified 5-Fold Cross-Validation...", flush=True)
t_bench0 = time.time()

for s_name, s_cand in pool_strategies.items():
    X_pool = X[:, s_cand]
    t_s0 = time.time()
    for fs_name, ranking in fs_rankings_by_strategy[s_name].items():
        t_fs_eval = time.time()
        for k in k_eval_grid:
            if k > len(s_cand):
                continue
            sel_idx = ranking[:k]
            X_sub = X_pool[:, sel_idx]
            
            for clf_name, clf_builder in classifiers.items():
                # For MLP and HistGradientBoosting, test on milestone k for baseline and hardpair strategy
                if clf_name in ["MLP_NeuralNet", "HistGradientBoosting"] and (k not in [100, 140, 180] or s_name not in ["M_pair_20", "HardPair_Boosted_M20_H60"]):
                    continue
                    
                accs, f1s, baccs = [], [], []
                recalls_per_pop = {p: [] for p in pops}
                all_y_true, all_y_pred = [], []
                
                for tr, te in cv.split(X_sub, y):
                    clf = clf_builder()
                    clf.fit(X_sub[tr], y[tr])
                    preds = clf.predict(X_sub[te])
                    accs.append(accuracy_score(y[te], preds))
                    f1s.append(f1_score(y[te], preds, average='macro'))
                    baccs.append(balanced_accuracy_score(y[te], preds))
                    
                    all_y_true.extend(y[te])
                    all_y_pred.extend(preds)
                    
                    rec_arr = recall_score(y[te], preds, labels=pops, average=None)
                    for p_i, p in enumerate(pops):
                        recalls_per_pop[p].append(rec_arr[p_i])
                        
                mean_acc = np.mean(accs)
                mean_f1 = np.mean(f1s)
                mean_bacc = np.mean(baccs)
                
                rec = {
                    "Superpopulation": "AFR",
                    "Strategy": s_name,
                    "Feature_Selection": fs_name,
                    "k_SNPs": k,
                    "Classifier": clf_name,
                    "Accuracy": round(mean_acc, 5),
                    "Macro_F1": round(mean_f1, 5),
                    "Balanced_Accuracy": round(mean_bacc, 5),
                }
                for p in pops:
                    rec[f"Recall_{p}"] = round(np.mean(recalls_per_pop[p]), 4)
                    
                records.append(rec)
                
                # Store key predictions for confusion matrix
                config_key = f"{s_name}_{fs_name}_{clf_name}_k{k}"
                if k in [100, 140, 150, 160, 180, 200] and clf_name in ["Linear_SVM_C0.5", "Linear_SVM_C1.0", "LDA_Shrinkage", "Logistic_Regression_C1.0"]:
                    detailed_preds[config_key] = {
                        "y_true": all_y_true,
                        "y_pred": all_y_pred,
                        "k": k,
                        "strategy": s_name,
                        "clf": clf_name,
                        "acc": mean_acc
                    }
        print(f"    Evaluated {s_name} | {fs_name} in {time.time()-t_fs_eval:.1f}s", flush=True)
                    
    print(f"  Finished {s_name} in {time.time()-t_s0:.1f}s (Total Elapsed: {time.time()-t_bench0:.1f}s)", flush=True)

df_results = pd.DataFrame(records)
out_csv = "results/tables/tier2_afr_deep_dive_optimization.csv"
df_results.to_csv(out_csv, index=False)
print(f"\nSaved {len(df_results)} benchmark rows to {out_csv}", flush=True)

# 7. Summary & Findings
print("\n" + "="*80, flush=True)
print("AFRICA DEEP-DIVE KEY HIGHLIGHTS", flush=True)
print("="*80, flush=True)

top10 = df_results.sort_values(by="Accuracy", ascending=False).head(10)
print("\n--- TOP 10 HIGHEST ACCURACY CONFIGURATIONS FOR AFR ---", flush=True)
print(top10[["Strategy", "Feature_Selection", "k_SNPs", "Classifier", "Accuracy", "Macro_F1"]].to_string(index=False), flush=True)

# Best overall setup
best_row = top10.iloc[0]
best_strat = best_row["Strategy"]
best_fs = best_row["Feature_Selection"]
best_clf = best_row["Classifier"]
print(f"\nBest Overall Setup: Strategy={best_strat}, FS={best_fs}, Classifier={best_clf}", flush=True)

sub_best = df_results[(df_results["Strategy"] == best_strat) & 
                      (df_results["Feature_Selection"] == best_fs) & 
                      (df_results["Classifier"] == best_clf)].sort_values(by="k_SNPs")
print("\n--- Accuracy vs k for Best Setup ---", flush=True)
print(sub_best[["k_SNPs", "Accuracy", "Macro_F1", "Recall_ACB", "Recall_ASW", "Recall_ESN", "Recall_GWD", "Recall_LWK", "Recall_MSL", "Recall_YRI"]].to_string(index=False), flush=True)

# Comparison of strategies at k=100 and k=150
print("\n--- Strategy Comparison at k=100 (SVM-RFE, Linear_SVM_C0.5) ---", flush=True)
comp100 = df_results[(df_results["Feature_Selection"] == "SVM-RFE") & 
                     (df_results["Classifier"] == "Linear_SVM_C0.5") & 
                     (df_results["k_SNPs"] == 100)]
print(comp100[["Strategy", "Accuracy", "Macro_F1", "Recall_ESN", "Recall_YRI", "Recall_ACB", "Recall_ASW"]].to_string(index=False), flush=True)

print("\n--- Strategy Comparison at k=150 (SVM-RFE, Linear_SVM_C0.5) ---", flush=True)
comp150 = df_results[(df_results["Feature_Selection"] == "SVM-RFE") & 
                     (df_results["Classifier"] == "Linear_SVM_C0.5") & 
                     (df_results["k_SNPs"] == 150)]
print(comp150[["Strategy", "Accuracy", "Macro_F1", "Recall_ESN", "Recall_YRI", "Recall_ACB", "Recall_ASW"]].to_string(index=False), flush=True)

# 8. Multi-Panel Diagnostic Plot
fig, axes = plt.subplots(2, 2, figsize=(18, 14))

# Panel A: Strategy comparison
ax_a = axes[0, 0]
for s_name in pool_strategies:
    sub = df_results[(df_results["Strategy"] == s_name) & 
                     (df_results["Feature_Selection"] == "SVM-RFE") & 
                     (df_results["Classifier"] == "Linear_SVM_C0.5")].sort_values(by="k_SNPs")
    if not sub.empty:
        ax_a.plot(sub["k_SNPs"], sub["Accuracy"] * 100, marker='o', label=s_name, linewidth=2.2)
ax_a.axhline(90.0, color='gray', linestyle='--', alpha=0.7, label='90% Target')
ax_a.axhline(95.0, color='red', linestyle=':', alpha=0.7, label='95% High-Precision Target')
ax_a.set_title("Panel A: Candidate Pool Strategy Ablation (SVM-RFE, Linear SVM C=0.5)", fontsize=13, fontweight='bold')
ax_a.set_xlabel("Mined k (SNP Panel Size)", fontsize=11)
ax_a.set_ylabel("5-Fold CV Accuracy (%)", fontsize=11)
ax_a.set_xticks(k_eval_grid)
ax_a.legend(loc='lower right', frameon=True)
ax_a.grid(True, alpha=0.3)

# Panel B: Classifier comparison for the best strategy
ax_b = axes[0, 1]
key_clfs = ["Linear_SVM_C0.2", "Linear_SVM_C0.5", "Linear_SVM_C1.0", "Logistic_Regression_C1.0", "LDA_Shrinkage", "HistGradientBoosting"]
for c_name in key_clfs:
    sub = df_results[(df_results["Strategy"] == best_strat) & 
                     (df_results["Feature_Selection"] == "SVM-RFE") & 
                     (df_results["Classifier"] == c_name)].sort_values(by="k_SNPs")
    if not sub.empty:
        ax_b.plot(sub["k_SNPs"], sub["Accuracy"] * 100, marker='s', label=c_name, linewidth=2)
ax_b.axhline(90.0, color='gray', linestyle='--', alpha=0.7)
ax_b.set_title(f"Panel B: Classifier Comparison ({best_strat}, SVM-RFE)", fontsize=13, fontweight='bold')
ax_b.set_xlabel("Mined k (SNP Panel Size)", fontsize=11)
ax_b.set_ylabel("5-Fold CV Accuracy (%)", fontsize=11)
ax_b.set_xticks(k_eval_grid)
ax_b.legend(loc='lower right', frameon=True, fontsize=9)
ax_b.grid(True, alpha=0.3)

# Panel C: Per-population Recall Evolution (k=100 vs k=140 vs k=180)
ax_c = axes[1, 0]
rec_k_compare = sub_best[sub_best["k_SNPs"].isin([100, 140, 180])]
if not rec_k_compare.empty:
    bar_data = []
    for _, row in rec_k_compare.iterrows():
        for p in pops:
            bar_data.append({"k_SNPs": f"k={int(row['k_SNPs'])}", "Population": p, "Recall": row[f"Recall_{p}"] * 100})
    df_bar = pd.DataFrame(bar_data)
    sns.barplot(data=df_bar, x="Population", y="Recall", hue="k_SNPs", palette="viridis", ax=ax_c)
    ax_c.set_title("Panel C: Per-Population Recall Gain with Expanded Panel Size", fontsize=13, fontweight='bold')
    ax_c.set_ylabel("Recall (%)", fontsize=11)
    ax_c.set_ylim(60, 102)
    ax_c.grid(True, axis='y', alpha=0.3)
    ax_c.legend(title="Panel Size", loc="lower right")

# Panel D: Confusion Matrix Heatmap at Peak Performance
ax_d = axes[1, 1]
best_pred_key = max(detailed_preds.keys(), key=lambda k: detailed_preds[k]['acc'])
cm_info = detailed_preds[best_pred_key]
cm = confusion_matrix(cm_info['y_true'], cm_info['y_pred'], labels=pops)
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

sns.heatmap(cm_norm * 100, annot=True, fmt=".1f", cmap="Blues", xticklabels=pops, yticklabels=pops, ax=ax_d, cbar=True)
ax_d.set_title(f"Panel D: Confusion Matrix (%) at Peak Performance\n({cm_info['strategy']}, k={cm_info['k']}, {cm_info['clf']}, Acc={cm_info['acc']*100:.2f}%)", 
               fontsize=12, fontweight='bold')
ax_d.set_xlabel("Predicted Population", fontsize=11)
ax_d.set_ylabel("True Population", fontsize=11)

plt.tight_layout()
fig_path = "results/figures/tier2_afr_deep_dive_optimization.png"
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"\nSaved multi-panel diagnostic figure to {fig_path}", flush=True)

artifact_fig = "/home/geuse/.gemini/antigravity-cli/brain/0c267cb8-28cd-4502-ac64-e12cc79c9c4d/figures/tier2_afr_deep_dive_optimization.png"
os.system(f"cp {fig_path} {artifact_fig}")
print(f"Copied figure to artifact directory: {artifact_fig}", flush=True)

print("\nAFR Deep-Dive Optimization Completed Successfully!", flush=True)
