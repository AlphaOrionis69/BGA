#!/usr/bin/env python3
"""
run_cartesian_product_ablation.py

Executes the complete Cartesian Product benchmark for all 5 Superpopulations:
  Dimensions:
    1. Superpopulation: [EAS, EUR, SAS, AMR, AFR]
    2. Candidate Pool M_pair:
         - EAS, EUR, SAS, AMR: [20, 30, 40, 50] (4 representative pool scales)
         - AFR: [10, 15, 20, 25] (4 representative pool scales)
    3. 4 Feature Selection Algorithms:
         - SVM-RFE
         - L1-Lasso
         - Pairwise-Fst
         - Random-Forest-MDI
    4. Mined k (Panel Size): [20, 30, 40, 50, 60, 70, 75, 80, 90, 100] (10 panel sizes)
    5. 4 Classification Algorithms:
         - Linear_SVM
         - Logistic_Regression
         - Random_Forest
         - RBF_SVM
    6. 5-Fold Stratified Cross-Validation

Saves:
  - results/tables/tier2_cartesian_ablation_{sp.lower()}.csv (per continent)
  - results/tables/tier2_cartesian_master_benchmark.csv (all 5 continents merged)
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
os.makedirs("results/figures", exist_ok=True)

superpopulations = ["EAS", "EUR", "SAS", "AMR", "AFR"]

# Target k values to evaluate
k_grid = [20, 30, 40, 50, 60, 70, 75, 80, 90, 100]

classifiers = {
    "Linear_SVM": lambda: LinearSVC(C=0.2, random_state=42, max_iter=1000, tol=1e-3),
    "Logistic_Regression": lambda: LogisticRegression(C=1.0, max_iter=200, tol=1e-3, random_state=42),
    "Random_Forest": lambda: RandomForestClassifier(n_estimators=35, max_depth=8, random_state=42, n_jobs=2),
    "RBF_SVM": lambda: SVC(kernel='rbf', C=1.0, random_state=42)
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

all_records = []

for sp in superpopulations:
    sp_lower = sp.lower()
    t_sp0 = time.time()
    print(f"\n{'='*75}")
    print(f"STARTING CARTESIAN PRODUCT ABLATION FOR {sp}")
    print(f"{'='*75}")
    
    # Load unlinked matrix
    if sp == "EAS":
        matrix_path = "data/processed/eas_tier2/eas_60k_matrix.npz"
    else:
        matrix_path = f"data/processed/{sp_lower}_tier2/{sp_lower}_unlinked_matrix.npz"
        
    if not os.path.exists(matrix_path):
        print(f"Error: {matrix_path} not found. Skipping.")
        continue
        
    data = np.load(matrix_path, allow_pickle=True)
    X = data['X']
    y = data['y']
    pops = np.unique(y)
    n_samples, n_snps = X.shape
    print(f"Loaded {n_samples} samples, {n_snps} unlinked SNPs across {len(pops)} populations: {list(pops)}")
    
    # 1. Compute Pairwise & Global Fst across all SNPs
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
    
    # 2. Define M_pair grid
    if sp == "AFR":
        m_grid = [10, 15, 20, 25]
        m_global_ratio = 1.5
    else:
        m_grid = [20, 30, 40, 50]
        m_global_ratio = 1.4
        
    sp_records = []
    
    for m in m_grid:
        t_m0 = time.time()
        # Build candidate pool for this M_pair
        cand_set = set()
        for p_name, ranked in pair_ranked_indices.items():
            cand_set.update(ranked[:m])
        m_glob = int(m * m_global_ratio)
        cand_set.update(global_ranked_indices[:m_glob])
        cand_list = sorted(list(cand_set))
        pool_size = len(cand_list)
        X_pool = X[:, cand_list]
        
        print(f"\n--- {sp} | M_pair = {m:2d} -> Candidate Pool: {pool_size} SNPs ---")
        
        # 3. Fit 4 Feature Selection Algorithms on X_pool
        # Method 1: Pairwise-Fst Stratified ranking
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
            # Add remaining by global Fst
            g_arr = global_fst[cand_list]
            for idx in np.argsort(-g_arr):
                if idx not in sel_set:
                    sel.append(idx)
                    sel_set.add(idx)
            return np.array(sel)
            
        pw_fst_ranking = get_pw_fst_ranking()
        
        # Method 2: L1-Lasso Logistic Regression
        l1_lr = LogisticRegression(solver='saga', l1_ratio=1.0, penalty='elasticnet', C=0.35, max_iter=1000, random_state=42)
        l1_lr.fit(X_pool, y)
        l1_ranking = np.argsort(-np.sum(np.abs(l1_lr.coef_), axis=0))
        
        # Method 3: SVM-RFE
        svc_base = LinearSVC(C=0.1, random_state=42, max_iter=1500)
        step = max(5, int(pool_size / 25))
        rfe = RFE(estimator=svc_base, n_features_to_select=min(k_grid), step=step)
        rfe.fit(X_pool, y)
        rfe_ranking = np.argsort(rfe.ranking_)
        
        # Method 4: Random Forest MDI
        rf_feat = RandomForestClassifier(n_estimators=80, max_depth=10, random_state=42, n_jobs=2)
        rf_feat.fit(X_pool, y)
        rf_ranking = np.argsort(-rf_feat.feature_importances_)
        
        fs_rankings = {
            "SVM-RFE": rfe_ranking,
            "L1-Lasso": l1_ranking,
            "Pairwise-Fst": pw_fst_ranking,
            "Random-Forest-MDI": rf_ranking
        }
        
        # 4. Evaluate Cartesian Product across k and 4 classifiers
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
                        
                    rec = {
                        "Superpopulation": sp,
                        "M_pair": m,
                        "Pool_Size": pool_size,
                        "FS_Method": fs_name,
                        "k_Panel": k,
                        "Classifier": clf_name,
                        "Accuracy_Mean": np.mean(accs) * 100,
                        "Accuracy_Std": np.std(accs) * 100,
                        "Macro_F1_Mean": np.mean(f1s) * 100,
                        "Balanced_Acc_Mean": np.mean(baccs) * 100
                    }
                    sp_records.append(rec)
                    all_records.append(rec)
                    
        print(f"  [✓] Completed M_pair = {m} ({len(k_grid)*4*4} evaluations) in {time.time()-t_m0:.1f}s.")
        
    df_sp = pd.DataFrame(sp_records)
    sp_csv = f"results/tables/tier2_cartesian_ablation_{sp_lower}.csv"
    df_sp.to_csv(sp_csv, index=False)
    print(f"[✓] Saved {sp} Cartesian benchmark to {sp_csv} ({len(df_sp)} records) in {time.time()-t_sp0:.1f}s.")

df_all = pd.DataFrame(all_records)
all_csv = "results/tables/tier2_cartesian_master_benchmark.csv"
df_all.to_csv(all_csv, index=False)
print(f"\n{'='*75}")
print(f"[✓] ALL 5 SUPERPOPULATIONS CARTESIAN BENCHMARK COMPLETE!")
print(f"[✓] Master table saved to {all_csv} ({len(df_all)} total evaluation entries).")
print(f"{'='*75}")
