#!/usr/bin/env python3
"""
benchmark_combined170_all_superpops.py

Benchmark the Continental Panel (Combined-170 AIMs from Kidd-55 + Seldin-128)
for Intra-Continental Subpopulation Classification across ALL 5 Superpopulations:
  1. EAS (5 populations: KHV, CHS, CHB, JPT, CDX - 504 samples)
  2. EUR (5 populations: CEU, FIN, GBR, IBS, TSI - 503 samples)
  3. SAS (5 populations: BEB, GIH, ITU, PJL, STU - 489 samples)
  4. AMR (4 populations: PUR, CLM, PEL, MXL - 347 samples)
  5. AFR (7 populations: YRI, LWK, GWD, MSL, ESN, ASW, ACB - 661 samples)

Evaluates 5-Fold Stratified Cross-Validation on:
  - Linear SVM
  - Logistic Regression
  - Random Forest

Saves: results/tables/tier2_continental_combined170_baseline.csv
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

os.makedirs("results/tables", exist_ok=True)

df_all = pd.read_csv("data/processed/master_genotype_matrix.csv")
meta_cols = ['sample_id', 'population', 'super_population', 'gender', 'FID', 'IID', 'POP']
snp_cols = [c for c in df_all.columns if c not in meta_cols]

superpops = ["EAS", "EUR", "SAS", "AMR", "AFR"]

classifiers = {
    "Linear_SVM": lambda: LinearSVC(C=0.2, random_state=42, max_iter=2000),
    "Logistic_Regression": lambda: LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    "Random_Forest": lambda: RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []

print("=" * 80)
print("BENCHMARKING COMBINED-170 CONTINENTAL PANEL ON INTRA-CONTINENTAL SUBPOPULATIONS")
print("=" * 80)

for sp in superpops:
    sub = df_all[df_all['super_population'] == sp].reset_index(drop=True)
    X = sub[snp_cols].values
    y = sub['population'].values
    pops = np.unique(y)
    
    print(f"\n--- Superpopulation: {sp} ({len(sub)} samples, {len(pops)} populations: {list(pops)}) ---")
    
    for clf_name, clf_builder in classifiers.items():
        accs, f1s, b_accs = [], [], []
        for train_idx, test_idx in cv.split(X, y):
            clf = clf_builder()
            clf.fit(X[train_idx], y[train_idx])
            preds = clf.predict(X[test_idx])
            accs.append(accuracy_score(y[test_idx], preds))
            f1s.append(f1_score(y[test_idx], preds, average='macro'))
            b_accs.append(balanced_accuracy_score(y[test_idx], preds))
        
        acc_mean = np.mean(accs) * 100
        acc_std = np.std(accs) * 100
        f1_mean = np.mean(f1s) * 100
        bacc_mean = np.mean(b_accs) * 100
        
        results.append({
            "Superpop": sp,
            "Panel": "Combined_170_Continental",
            "k_SNPs": len(snp_cols),
            "Classifier": clf_name,
            "Accuracy_Mean": acc_mean,
            "Accuracy_Std": acc_std,
            "Macro_F1_Mean": f1_mean,
            "Balanced_Acc_Mean": bacc_mean
        })
        print(f"  {clf_name:<20}: Accuracy = {acc_mean:.2f}% ± {acc_std:.2f}%, Macro-F1 = {f1_mean:.2f}%")

df_res = pd.DataFrame(results)
out_csv = "results/tables/tier2_continental_combined170_baseline.csv"
df_res.to_csv(out_csv, index=False)
print(f"\n[+] Saved Combined-170 baseline results across all 5 superpopulations to {out_csv}")
