"""
Comprehensive SNP Subset Selection & Benchmarking on Combined-170 Panel.
Algorithms compared:
1. Rosenberg's Informativeness for Assignment (I_n) [Domain-specific Filter]
2. Weir-Cockerham / Global F_ST [Population Genetics Filter]
3. L1-Regularized Logistic Regression (Lasso) [Embedded Regularization]
4. Recursive Feature Elimination (RFE) with Logistic Regression [Wrapper]
5. Minimum Redundancy Maximum Relevance (mRMR) [Mutual Info & Redundancy Filter]
6. Random Forest Gini Importance & TreeSHAP [Tree-based XAI]

Evaluates subsets across: [5, 10, 15, 20, 30, 40, 50, 75, 100, 168] SNPs
Metrics: Test Acc, Balanced Acc, Macro-F1, Micro-F1, MCC, 5-Fold CV Acc, CV Macro-F1, CV MCC, AMR Recall.
"""

import os
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    matthews_corrcoef, confusion_matrix
)
import shap

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "genotype_matrix_combined170.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
os.makedirs(TABLES_DIR, exist_ok=True)

# -------------------------------------------------------------------------
# 1. FEATURE SELECTION ALGORITHMS
# -------------------------------------------------------------------------

def rank_by_informativeness(X, y):
    """Rosenberg's I_n metric."""
    pops = y.unique()
    K = len(pops)
    scores = {}
    
    def h(p):
        res = 0.0
        for val in [p, 1.0 - p]:
            if 0 < val < 1:
                res += val * np.log(val)
        return res

    for col in X.columns:
        p_k = []
        for p in pops:
            sub = X.loc[y == p, col]
            freq = sub.sum() / (2.0 * len(sub))
            p_k.append(freq)
        p_k = np.array(p_k)
        p_bar = p_k.mean()
        in_val = -h(p_bar) + np.mean([h(pk) for pk in p_k])
        scores[col] = in_val
        
    sorted_snps = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
    return sorted_snps, scores

def rank_by_fst(X, y):
    """Global F_ST across super-populations using ANOVA estimator."""
    pops = y.unique()
    K = len(pops)
    N_total = len(y)
    scores = {}
    
    for col in X.columns:
        # dosage in [0, 1, 2] -> allele frequencies
        # F_st = (MSB - MSW) / (MSB + (n_c - 1)*MSW)
        group_means = [X.loc[y == p, col].mean() / 2.0 for p in pops]
        group_sizes = [len(X.loc[y == p, col]) for p in pops]
        overall_p = X[col].sum() / (2.0 * N_total)
        
        # Mean square between groups (MSB)
        ssb = sum(n * (p - overall_p)**2 for n, p in zip(group_sizes, group_means))
        msb = ssb / (K - 1)
        
        # Mean square within groups (MSW)
        ssw = 0.0
        for p, p_mean in zip(pops, group_means):
            sub = X.loc[y == p, col] / 2.0
            ssw += sum((sub - p_mean)**2)
        msw = ssw / (N_total - K) if (N_total - K) > 0 else 1e-6
        
        n_c = (N_total - sum(n**2 for n in group_sizes) / N_total) / (K - 1)
        denom = msb + (n_c - 1) * msw
        fst = (msb - msw) / denom if denom > 0 else 0.0
        scores[col] = max(0.0, fst)
        
    sorted_snps = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
    return sorted_snps, scores

def rank_by_lasso(X, y):
    """L1-Regularized Logistic Regression."""
    clf = LogisticRegression(
        penalty='l1',
        solver='saga',
        C=0.15,
        max_iter=1500,
        random_state=42
    )
    clf.fit(X, y)
    # Sum of absolute coefficients across all classes
    coef_mag = np.sum(np.abs(clf.coef_), axis=0)
    scores = dict(zip(X.columns, coef_mag))
    sorted_snps = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
    return sorted_snps, scores

def rank_by_rfe(X, y):
    """Recursive Feature Elimination with Logistic Regression."""
    estimator = LogisticRegression(max_iter=1000, random_state=42)
    selector = RFE(estimator, n_features_to_select=1, step=1)
    selector.fit(X, y)
    # selector.ranking_: 1 is best, 2 is second best, etc.
    # We invert score so that higher is better
    scores = {col: 1.0 / rank for col, rank in zip(X.columns, selector.ranking_)}
    sorted_snps = sorted(scores.keys(), key=lambda k: selector.ranking_[list(X.columns).index(k)])
    return sorted_snps, scores

def rank_by_mrmr(X, y, top_k=100):
    """
    Minimum Redundancy Maximum Relevance (mRMR).
    Relevance: Mutual information between SNP and y.
    Redundancy: Mean absolute Pearson correlation with already selected SNPs.
    """
    from sklearn.metrics import mutual_info_score
    
    # 1. Calculate relevance for all SNPs
    relevance = {}
    for col in X.columns:
        relevance[col] = mutual_info_score(X[col], y)
        
    # Correlation matrix for redundancy
    corr_matrix = X.corr().abs()
    
    # Greedily select top SNPs
    selected = []
    candidates = list(X.columns)
    
    # First SNP: highest relevance
    first = max(candidates, key=lambda c: relevance[c])
    selected.append(first)
    candidates.remove(first)
    
    while candidates and len(selected) < top_k:
        best_score = -float('inf')
        best_candidate = None
        for c in candidates:
            rel = relevance[c]
            red = corr_matrix.loc[c, selected].mean()
            score = rel - red
            if score > best_score:
                best_score = score
                best_candidate = c
        selected.append(best_candidate)
        candidates.remove(best_candidate)
        
    # Append any remaining candidates by relevance
    remaining = sorted(candidates, key=lambda c: relevance[c], reverse=True)
    selected.extend(remaining)
    
    scores = {snp: len(selected) - i for i, snp in enumerate(selected)}
    return selected, scores

def rank_by_shap(X, y):
    """TreeSHAP Feature Importance via Random Forest."""
    rf = RandomForestClassifier(n_estimators=250, random_state=42)
    rf.fit(X, y)
    
    # Compute TreeSHAP
    explainer = shap.TreeExplainer(rf)
    # Sample 500 samples for fast yet accurate SHAP estimation
    sample_idx = np.random.RandomState(42).choice(len(X), size=min(600, len(X)), replace=False)
    X_sample = X.iloc[sample_idx]
    
    shap_vals = explainer.shap_values(X_sample)
    
    # In recent shap versions, shap_vals is a 3D ndarray (N, n_features, n_classes)
    # or a list of ndarrays for each class
    if isinstance(shap_vals, list):
        mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
    elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
        mean_abs_shap = np.mean(np.abs(shap_vals), axis=(0, 2))
    else:
        mean_abs_shap = np.abs(shap_vals).mean(axis=0)
        
    scores = dict(zip(X.columns, mean_abs_shap))
    sorted_snps = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
    return sorted_snps, scores

def rank_by_rf_gini(X, y):
    """Random Forest Gini Impurity (MDI)."""
    rf = RandomForestClassifier(n_estimators=300, random_state=42)
    rf.fit(X, y)
    scores = dict(zip(X.columns, rf.feature_importances_))
    sorted_snps = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
    return sorted_snps, scores


# -------------------------------------------------------------------------
# 2. EVALUATION PIPELINE
# -------------------------------------------------------------------------

def evaluate_subset(X_subset, y):
    """
    Evaluates a given subset of SNPs with 80/20 Holdout and 5-Fold Stratified CV.
    Using Logistic Regression (the top-performing model on Combined-170).
    """
    classes = np.unique(y)
    
    # Holdout 80/20
    X_train, X_test, y_train, y_test = train_test_split(
        X_subset, y, test_size=0.2, random_state=42, stratify=y
    )
    
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, pred)
    bal_acc = balanced_accuracy_score(y_test, pred)
    macro_f1 = f1_score(y_test, pred, average="macro", zero_division=0)
    micro_f1 = f1_score(y_test, pred, average="micro", zero_division=0)
    mcc = matthews_corrcoef(y_test, pred)
    
    # AMR Recall
    cm = confusion_matrix(y_test, pred, labels=classes)
    amr_idx = list(classes).index("AMR")
    amr_total = cm[amr_idx].sum()
    amr_recall = cm[amr_idx, amr_idx] / amr_total if amr_total > 0 else 0.0
    
    # 5-Fold Cross-Validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_accs = []
    cv_macro_f1s = []
    cv_mccs = []
    
    for tr_idx, val_idx in skf.split(X_subset, y):
        m_cv = LogisticRegression(max_iter=1000, random_state=42)
        m_cv.fit(X_subset.iloc[tr_idx], y.iloc[tr_idx])
        p_cv = m_cv.predict(X_subset.iloc[val_idx])
        
        cv_accs.append(accuracy_score(y.iloc[val_idx], p_cv))
        cv_macro_f1s.append(f1_score(y.iloc[val_idx], p_cv, average="macro", zero_division=0))
        cv_mccs.append(matthews_corrcoef(y.iloc[val_idx], p_cv))
        
    return {
        "test_acc": acc * 100.0,
        "test_bal_acc": bal_acc * 100.0,
        "test_macro_f1": macro_f1 * 100.0,
        "test_micro_f1": micro_f1 * 100.0,
        "test_mcc": mcc,
        "amr_recall": amr_recall * 100.0,
        "cv_acc_mean": np.mean(cv_accs) * 100.0,
        "cv_acc_std": np.std(cv_accs) * 100.0,
        "cv_macro_f1": np.mean(cv_macro_f1s) * 100.0,
        "cv_mcc": np.mean(cv_mccs)
    }


# -------------------------------------------------------------------------
# 3. MAIN RUNNER
# -------------------------------------------------------------------------

def main():
    print("=" * 80)
    print("BẮT ĐẦU BENCHMARK THUẬT TOÁN CHỌN TẬP CON SNP TRÊN COMBINED-170")
    print("=" * 80)
    
    start_time = time.time()
    df = pd.read_csv(DATA_PATH)
    snp_cols = [c for c in df.columns if c.endswith("_add")]
    X = df[snp_cols]
    y = df["super_population"]
    print(f"[+] Dữ liệu: {len(df)} mẫu, {len(snp_cols)} SNPs, 5 Siêu quần thể")
    
    # 1. Chạy tất cả thuật toán xếp hạng đặc trưng
    selectors = {
        "Informativeness (I_n)": rank_by_informativeness,
        "Fixation Index (F_ST)": rank_by_fst,
        "Lasso L1-Regularization": rank_by_lasso,
        "RFE (Recursive Elimination)": rank_by_rfe,
        "mRMR (Min-Redundancy Max-Relevance)": rank_by_mrmr,
        "TreeSHAP (Explainable AI)": rank_by_shap,
        "Random Forest MDI": rank_by_rf_gini
    }
    
    rankings = {}
    print("\n[+] Đang xếp hạng các SNP theo từng thuật toán...")
    for name, func in selectors.items():
        t0 = time.time()
        sorted_snps, scores = func(X, y)
        rankings[name] = sorted_snps
        print(f"    - {name:<36}: Hoàn tất trong {time.time() - t0:.2f}s (Top 1: {sorted_snps[0].replace('_add','')})")
        
    # Lưu bảng xếp hạng SNP
    ranking_export = {name: [s.replace("_add", "") for s in snps] for name, snps in rankings.items()}
    with open(os.path.join(TABLES_DIR, "snp_rankings_by_algorithm.json"), "w", encoding="utf-8") as f:
        json.dump(ranking_export, f, indent=2)
    print(f"\n[+] Đã lưu danh sách xếp hạng vào: {os.path.join(TABLES_DIR, 'snp_rankings_by_algorithm.json')}")
    
    # 2. Benchmark từng thuật toán qua các kích thước tập con
    subset_sizes = [5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 168]
    all_benchmark_records = []
    
    print("\n[+] Đang tiến hành Benchmark hiệu năng trên từng tập con...")
    for name, ranked_snps in rankings.items():
        print(f"\n--- Đang đánh giá: {name} ---")
        for k in subset_sizes:
            if k > len(ranked_snps):
                continue
            cur_snps = ranked_snps[:k]
            res = evaluate_subset(X[cur_snps], y)
            
            record = {
                "Algorithm": name,
                "Subset_Size": k,
                "Test_Acc": res["test_acc"],
                "Test_Bal_Acc": res["test_bal_acc"],
                "Test_Macro_F1": res["test_macro_f1"],
                "Test_Micro_F1": res["test_micro_f1"],
                "Test_MCC": res["test_mcc"],
                "AMR_Recall": res["amr_recall"],
                "CV_Acc_Mean": res["cv_acc_mean"],
                "CV_Acc_Std": res["cv_acc_std"],
                "CV_Macro_F1": res["cv_macro_f1"],
                "CV_MCC": res["cv_mcc"],
                "Top_SNPs": ", ".join([s.replace("_add", "") for s in cur_snps[:5]]) + ("..." if k > 5 else "")
            }
            all_benchmark_records.append(record)
            print(f"    k={k:<3d} SNPs | Acc: {res['test_acc']:.2f}% | F1: {res['test_macro_f1']:.2f}% | MCC: {res['test_mcc']:.4f} | CV-Acc: {res['cv_acc_mean']:.2f}% | AMR: {res['amr_recall']:.2f}%")
            
    df_results = pd.DataFrame(all_benchmark_records)
    out_csv = os.path.join(TABLES_DIR, "snp_selection_algorithm_comparison.csv")
    df_results.to_csv(out_csv, index=False)
    print(f"\n[+] Hoàn tất! Đã lưu kết quả so sánh đầy đủ vào: {out_csv}")
    print(f"[+] Tổng thời gian thực thi: {time.time() - start_time:.2f}s")

if __name__ == "__main__":
    main()
