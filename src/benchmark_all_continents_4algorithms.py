#!/usr/bin/env python3
"""
benchmark_all_continents_4algorithms.py

Runs all 4 Feature Selection Algorithms:
  1. Pairwise_Fst
  2. L1_Lasso
  3. SVM_RFE
  4. Random_Forest_MDI
Across standardized k in [20, 30, 40, 50, 75, 100]
For EUR, SAS, AMR, and AFR.

Evaluates:
  - Linear_SVM, Logistic_Regression, Random_Forest
  - 5-Fold Stratified Cross-Validation
  - Metrics: Accuracy, Macro-F1, Balanced Accuracy, Per-Subpopulation Recall

Updates:
  - results/tables/tier2_eur_mined_snps_benchmark.csv
  - results/tables/tier2_sas_mined_snps_benchmark.csv
  - results/tables/tier2_amr_mined_snps_benchmark.csv
  - results/tables/tier2_afr_mined_snps_benchmark.csv
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, recall_score

target_continents = ["EUR", "SAS", "AMR", "AFR"]
k_eval_list = [20, 30, 40, 50, 75, 100]

classifiers = {
    "Logistic_Regression": lambda: LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    "Linear_SVM": lambda: LinearSVC(C=0.2, random_state=42, max_iter=2000),
    "Random_Forest": lambda: RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for sp in target_continents:
    sp_lower = sp.lower()
    t0 = time.time()
    print(f"\n=======================================================")
    print(f"STARTING 4-ALGORITHM MULTI-K BENCHMARK FOR {sp}")
    print(f"=======================================================")
    
    matrix_path = f"data/processed/{sp_lower}_tier2/{sp_lower}_unlinked_matrix.npz"
    if not os.path.exists(matrix_path):
        print(f"Error: {matrix_path} not found. Skipping.")
        continue
        
    data = np.load(matrix_path, allow_pickle=True)
    X = data['X']
    y = data['y']
    snp_cols = data['snp_cols']
    pops = np.unique(y)
    n_samples, n_snps = X.shape
    print(f"Loaded {n_samples} samples, {n_snps} unlinked SNPs across {len(pops)} populations: {list(pops)}")
    
    # 1. Vectorized Fst calculations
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
    
    pair_ranked_indices = {p: np.argsort(-fst) for p, fst in pairwise_fst.items()}
    global_ranked_indices = np.argsort(-global_fst)
    
    # Candidate pool extraction
    m_pair = 20 if len(pairs) > 15 else 35
    m_glob = 30 if len(pairs) > 15 else 50
    cand_set = set()
    for p_name, ranked in pair_ranked_indices.items():
        cand_set.update(ranked[:m_pair])
    cand_set.update(global_ranked_indices[:m_glob])
    cand_list = sorted(list(cand_set))
    pool_size = len(cand_list)
    X_pool = X[:, cand_list]
    print(f"Constructed Candidate Pool: M_pair={m_pair} -> {pool_size} SNPs (from {n_snps} unlinked)")
    
    # Feature Selection 1: Pairwise-Fst Stratified
    def select_pw_fst(k_target):
        per_pair = max(1, int(np.ceil(k_target / len(pairs))))
        sel = set()
        for p_name in pairwise_fst:
            f_arr = pairwise_fst[p_name][cand_list]
            ord_c = np.argsort(-f_arr)
            added = 0
            for idx in ord_c:
                if idx not in sel:
                    sel.add(idx)
                    added += 1
                    if added >= per_pair or len(sel) >= k_target:
                        break
                if len(sel) >= k_target:
                    break
            if len(sel) >= k_target:
                break
        if len(sel) < k_target:
            g_arr = global_fst[cand_list]
            rem = [i for i in np.argsort(-g_arr) if i not in sel]
            sel.update(rem[:k_target - len(sel)])
        return sorted(list(sel))[:k_target]
        
    # Feature Selection 2: L1-Lasso Logistic Regression
    print("  Fitting L1-Lasso Logistic Regression...")
    l1_lr = LogisticRegression(solver='saga', l1_ratio=1.0, penalty='elasticnet', C=0.35, max_iter=1000, random_state=42)
    l1_lr.fit(X_pool, y)
    l1_ranking = np.argsort(-np.sum(np.abs(l1_lr.coef_), axis=0))
    
    # Feature Selection 3: SVM-RFE
    print("  Fitting Linear SVM-RFE...")
    svc_base = LinearSVC(C=0.1, random_state=42, max_iter=2000)
    step = max(5, int(pool_size / 25))
    rfe = RFE(estimator=svc_base, n_features_to_select=min(k_eval_list), step=step)
    rfe.fit(X_pool, y)
    rfe_ranking = np.argsort(rfe.ranking_)
    
    # Feature Selection 4: Random Forest MDI
    print("  Fitting Random Forest MDI...")
    rf_feat = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1)
    rf_feat.fit(X_pool, y)
    rf_ranking = np.argsort(-rf_feat.feature_importances_)
    
    fs_selectors = {
        "Pairwise_Fst": lambda k: select_pw_fst(k),
        "L1_Lasso": lambda k: l1_ranking[:k],
        "SVM_RFE": lambda k: rfe_ranking[:k],
        "Random_Forest_MDI": lambda k: rf_ranking[:k]
    }
    
    benchmark_rows = []
    
    # Baseline 1: Random 50 SNPs
    np.random.seed(42)
    rand_indices = np.random.choice(n_snps, 50, replace=False)
    X_rand = X[:, rand_indices]
    for clf_name, clf_builder in classifiers.items():
        r_accs, r_f1s, r_baccs = [], [], []
        r_recalls = {p: [] for p in pops}
        for tr, te in cv.split(X_rand, y):
            clf = clf_builder()
            clf.fit(X_rand[tr], y[tr])
            preds = clf.predict(X_rand[te])
            r_accs.append(accuracy_score(y[te], preds))
            r_f1s.append(f1_score(y[te], preds, average='macro'))
            r_baccs.append(balanced_accuracy_score(y[te], preds))
            rec_arr = recall_score(y[te], preds, labels=pops, average=None)
            for p_i, p in enumerate(pops):
                r_recalls[p].append(rec_arr[p_i])
        row = {
            "Method": "Baseline_Random_GenomeWide",
            "k_SNPs": 50,
            "Classifier": clf_name,
            "Accuracy_Mean": np.mean(r_accs) * 100,
            "Accuracy_Std": np.std(r_accs) * 100,
            "Macro_F1_Mean": np.mean(r_f1s) * 100,
            "Balanced_Acc_Mean": np.mean(r_baccs) * 100
        }
        for p in pops:
            row[f"Recall_{p}"] = np.mean(r_recalls[p]) * 100
        benchmark_rows.append(row)
        
    # Run 4 Feature Selection Methods across k_eval_list
    for fs_name, selector in fs_selectors.items():
        print(f"  Benchmarking {fs_name} across k...")
        for k in k_eval_list:
            sel_idx = selector(k)
            X_sub = X_pool[:, sel_idx]
            for clf_name, clf_builder in classifiers.items():
                accs, f1s, baccs = [], [], []
                recalls = {p: [] for p in pops}
                for tr, te in cv.split(X_sub, y):
                    clf = clf_builder()
                    clf.fit(X_sub[tr], y[tr])
                    preds = clf.predict(X_sub[te])
                    accs.append(accuracy_score(y[te], preds))
                    f1s.append(f1_score(y[te], preds, average='macro'))
                    baccs.append(balanced_accuracy_score(y[te], preds))
                    rec_arr = recall_score(y[te], preds, labels=pops, average=None)
                    for p_i, p in enumerate(pops):
                        recalls[p].append(rec_arr[p_i])
                row = {
                    "Method": fs_name,
                    "k_SNPs": k,
                    "Classifier": clf_name,
                    "Accuracy_Mean": np.mean(accs) * 100,
                    "Accuracy_Std": np.std(accs) * 100,
                    "Macro_F1_Mean": np.mean(f1s) * 100,
                    "Balanced_Acc_Mean": np.mean(baccs) * 100
                }
                for p in pops:
                    row[f"Recall_{p}"] = np.mean(recalls[p]) * 100
                benchmark_rows.append(row)
                
    df_res = pd.DataFrame(benchmark_rows)
    out_csv = f"results/tables/tier2_{sp_lower}_mined_snps_benchmark.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  [✓] Successfully updated {out_csv} ({len(df_res)} rows) in {time.time()-t0:.1f}s.")

print("\nAll 4 continents benchmarked with full 4 feature selection methods!")
