#!/usr/bin/env python3
"""
run_afr_systematic_boosting.py

Executes the complete systematic Hard-Pair Boosting Grid benchmark for Africa (AFR):
  - Base candidate allocation M_base in [20, 30, 40, 50]
  - Boosting multiplier lambda in [1, 2, 3, 4]
      -> M_hard = lambda * M_base
      -> lambda = 1: baseline uniform pool (no boost)
      -> lambda = 2, 3, 4: targeted boosting for 5 hardest pairs (Fst < 0.005)
  - 15 Panel sizes k:
      [20, 30, 40, 50, 60, 70, 75, 80, 90, 100, 110, 120, 130, 140, 150]
  - 2 Feature Selection Algorithms: SVM-RFE, L1-Lasso
  - 3 Classifiers: Linear_SVM (C=0.5), Logistic_Regression (C=2.0), Random_Forest (n=100)
  - Metrics recorded: Accuracy, Macro F1, Balanced Accuracy, and RECALL for ALL 7 SUBPOPULATIONS:
      Recall_ESN, Recall_YRI, Recall_GWD, Recall_MSL, Recall_LWK, Recall_ASW, Recall_ACB
  - Stratified 5-Fold Cross-Validation

Saves:
  - results/tables/tier2_afr_systematic_boosting_benchmark.csv
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, recall_score

warnings.filterwarnings('ignore')

os.makedirs("results/tables", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

# 1. Load Data
t0 = time.time()
matrix_path = "data/processed/afr_tier2/afr_unlinked_matrix.npz"
data = np.load(matrix_path, allow_pickle=True)
X = data['X']
y = data['y']
pops = sorted(list(np.unique(y)))
n_samples, n_snps = X.shape
print(f"Loaded AFR: {n_samples} samples, {n_snps} unlinked SNPs across {len(pops)} populations: {pops}")

# 2. Pairwise & Global Fst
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

pair_ranked = {p: np.argsort(-fst) for p, fst in pairwise_fst.items()}
global_ranked = np.argsort(-global_fst)

# Top 5 hard pairs mathematically determined by lowest pairwise Fst (< 0.005)
hard_pairs = ["ESN_vs_YRI", "ACB_vs_YRI", "GWD_vs_MSL", "ACB_vs_ESN", "ACB_vs_ASW"]
print(f"Targeted 5 Hard Pairs: {hard_pairs}")

# 3. Parameter Grid Definition
m_base_grid = [20, 30, 40, 50]
lambda_grid = [1, 2, 3, 4]

# 15 panel sizes k
k_grid = [20, 30, 40, 50, 60, 70, 75, 80, 90, 100, 110, 120, 130, 140, 150]

classifiers = {
    "Linear_SVM": lambda: LinearSVC(C=0.5, random_state=42, max_iter=1000),
    "Logistic_Regression": lambda: LogisticRegression(solver='lbfgs', C=1.0, max_iter=120, tol=1e-2, random_state=42)
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
records = []

total_configs = len(m_base_grid) * len(lambda_grid)
cfg_idx = 0

for m_base in m_base_grid:
    for lam in lambda_grid:
        cfg_idx += 1
        m_hard = m_base * lam
        t_cfg0 = time.time()
        
        # Build candidate pool for (m_base, m_hard)
        cand_set = set()
        for p_name, r in pair_ranked.items():
            limit = m_hard if p_name in hard_pairs else m_base
            cand_set.update(r[:limit])
        cand_set.update(global_ranked[:m_base])
        cand_list = sorted(list(cand_set))
        pool_size = len(cand_list)
        X_pool = X[:, cand_list]
        
        strat_label = f"Mbase{m_base}_L{lam}x_Mhard{m_hard}" if lam > 1 else f"Uniform_Mbase{m_base}"
        print(f"[{cfg_idx:2d}/{total_configs:2d}] {strat_label:25s} | Pool size: {pool_size} SNPs | ", end="", flush=True)
        
        # Feature Selection 1: SVM-RFE
        svc_base = LinearSVC(C=0.1, random_state=42, max_iter=1000)
        step = max(10, int(pool_size / 25))
        rfe = RFE(estimator=svc_base, n_features_to_select=min(k_grid), step=step)
        rfe.fit(X_pool, y)
        rfe_ranking = np.argsort(rfe.ranking_)
        
        # Feature Selection 2: L1-Lasso
        l1_lr = LogisticRegression(solver='saga', l1_ratio=1.0, penalty='elasticnet', C=0.35, max_iter=250, random_state=42, tol=1e-2)
        l1_lr.fit(X_pool, y)
        l1_ranking = np.argsort(-np.sum(np.abs(l1_lr.coef_), axis=0))
        
        fs_rankings = {
            "SVM-RFE": rfe_ranking,
            "L1-Lasso": l1_ranking
        }
        
        # Cross-validation across k and classifiers
        for fs_name, ranking in fs_rankings.items():
            for k in k_grid:
                if k > pool_size:
                    continue
                sel_idx = ranking[:k]
                X_sub = X_pool[:, sel_idx]
                
                for clf_name, clf_builder in classifiers.items():
                    accs, f1s, baccs = [], [], []
                    recalls_per_pop = {p: [] for p in pops}
                    
                    for tr, te in cv.split(X_sub, y):
                        clf = clf_builder()
                        clf.fit(X_sub[tr], y[tr])
                        preds = clf.predict(X_sub[te])
                        
                        accs.append(accuracy_score(y[te], preds))
                        f1s.append(f1_score(y[te], preds, average='macro'))
                        baccs.append(balanced_accuracy_score(y[te], preds))
                        
                        rec_arr = recall_score(y[te], preds, labels=pops, average=None)
                        for p_i, p in enumerate(pops):
                            recalls_per_pop[p].append(rec_arr[p_i])
                    
                    row = {
                        "M_base": m_base,
                        "Lambda_Multiplier": lam,
                        "M_hard": m_hard,
                        "Is_Boosted": (lam > 1),
                        "Strategy": strat_label,
                        "Pool_Size": pool_size,
                        "FS_Method": fs_name,
                        "k_Panel": k,
                        "Classifier": clf_name,
                        "Accuracy_Mean": np.mean(accs) * 100.0,
                        "Accuracy_Std": np.std(accs) * 100.0,
                        "Macro_F1_Mean": np.mean(f1s),
                        "Balanced_Acc_Mean": np.mean(baccs) * 100.0
                    }
                    for p in pops:
                        row[f"Recall_{p}_Mean"] = np.mean(recalls_per_pop[p]) * 100.0
                    records.append(row)
                    
        print(f"done in {time.time()-t_cfg0:.1f}s.")

df_res = pd.DataFrame(records)
out_csv = "results/tables/tier2_afr_systematic_boosting_benchmark.csv"
df_res.to_csv(out_csv, index=False)
print(f"\n[+] Successfully saved {len(df_res)} benchmark rows to {out_csv}")
print(f"Total time elapsed: {time.time()-t0:.1f}s")
