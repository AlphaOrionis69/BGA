import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.metrics import (
    accuracy_score, f1_score, matthews_corrcoef, recall_score
)

# 1. Load data
data = np.load('data/processed/eas_tier2/eas_60k_matrix.npz', allow_pickle=True)
X = data['X']
y = data['y']
snp_cols = data['snp_cols']
bim = pd.read_csv('data/processed/eas_tier2/eas_60k.bim', sep=r'\s+', header=None, names=['CHR', 'SNP', 'CM', 'BP', 'A1', 'A2'])

pops = np.unique(y) # ['CDX', 'CHB', 'CHS', 'JPT', 'KHV']

# Candidate pool from top pairwise Fst
pairs = []
for i in range(len(pops)):
    for j in range(i+1, len(pops)):
        pairs.append((pops[i], pops[j]))

freqs = {p: np.mean(X[y == p, :], axis=0) / 2.0 for p in pops}

pairwise_fst = {}
for p1, p2 in pairs:
    pair_name = f'{p1}_vs_{p2}'
    f1, f2 = freqs[p1], freqs[p2]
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

candidate_indices = set()
for pair_name in pairwise_fst:
    fst_arr = pairwise_fst[pair_name]
    candidate_indices.update(np.argsort(-fst_arr)[:35])
candidate_indices.update(np.argsort(-global_fst)[:50])
candidate_indices = sorted(list(candidate_indices))

X_pool = X[:, candidate_indices]
pool_snps = [bim.iloc[i]['SNP'] for i in candidate_indices]
df_pool = pd.DataFrame(X_pool, columns=pool_snps)

print(f"Candidate pool size: {X_pool.shape[1]} SNPs")

# 2. Implement the 4 Algorithms identically to Layer 1:

# 2.1 Rosenberg's In
def get_in_ranking():
    scores = {}
    def h(p):
        res = 0.0
        for val in [p, 1.0 - p]:
            if 0 < val < 1:
                res += val * np.log(val)
        return res
    for c in range(X_pool.shape[1]):
        p_k = []
        for p in pops:
            sub = X_pool[y == p, c]
            freq = sub.sum() / (2.0 * len(sub))
            p_k.append(freq)
        p_k = np.array(p_k)
        p_bar = p_k.mean()
        in_val = -h(p_bar) + np.mean([h(pk) for pk in p_k])
        scores[c] = in_val
    return sorted(scores.keys(), key=lambda k: scores[k], reverse=True)

# 2.2 mRMR
def get_mrmr_ranking(top_k=100):
    relevance = {}
    for c in range(X_pool.shape[1]):
        relevance[c] = mutual_info_classif(X_pool[:, c].reshape(-1, 1), y, discrete_features=True, random_state=42)[0]
    
    corr_matrix = np.abs(np.corrcoef(X_pool, rowvar=False))
    np.fill_diagonal(corr_matrix, 0)
    
    selected = []
    candidates = list(range(X_pool.shape[1]))
    first = max(candidates, key=lambda c: relevance[c])
    selected.append(first)
    candidates.remove(first)
    
    while candidates and len(selected) < top_k:
        best_score = -float('inf')
        best_candidate = None
        for c in candidates:
            rel = relevance[c]
            red = np.mean(corr_matrix[c, selected])
            score = rel - red
            if score > best_score:
                best_score = score
                best_candidate = c
        selected.append(best_candidate)
        candidates.remove(best_candidate)
    remaining = sorted(candidates, key=lambda c: relevance[c], reverse=True)
    selected.extend(remaining)
    return selected

# 2.3 Lasso L1
def get_lasso_ranking():
    clf = LogisticRegression(penalty='l1', solver='saga', C=0.35, max_iter=1500, random_state=42)
    clf.fit(X_pool, y)
    coef_mag = np.sum(np.abs(clf.coef_), axis=0)
    return np.argsort(-coef_mag)

# 2.4 RFE (Linear Model)
def get_rfe_ranking():
    estimator = LogisticRegression(max_iter=1000, random_state=42)
    selector = RFE(estimator, n_features_to_select=1, step=10)
    selector.fit(X_pool, y)
    return np.argsort(selector.ranking_)

print("Ranking features with 4 algorithms...")
in_rank = get_in_ranking()
print("  In ranking done.")
mrmr_rank = get_mrmr_ranking(100)
print("  mRMR ranking done.")
lasso_rank = get_lasso_ranking()
print("  Lasso ranking done.")
rfe_rank = get_rfe_ranking()
print("  RFE ranking done.")

methods = {
    "Informativeness (I_n)": in_rank,
    "mRMR": mrmr_rank,
    "Lasso L1": lasso_rank,
    "RFE": rfe_rank
}

k_list = [20, 30, 40, 50, 75, 100]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = []

for method_name, ranking in methods.items():
    for k in k_list:
        sub_idx = ranking[:k]
        X_sub = X_pool[:, sub_idx]
        
        # Test with Logistic Regression backbone (just like Layer 1)
        acc_cv = []
        f1_macro_cv = []
        f1_micro_cv = []
        mcc_cv = []
        recall_pops = {p: [] for p in pops}
        
        for train_idx, test_idx in cv.split(X_sub, y):
            clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
            clf.fit(X_sub[train_idx], y[train_idx])
            preds = clf.predict(X_sub[test_idx])
            
            acc_cv.append(accuracy_score(y[test_idx], preds))
            f1_macro_cv.append(f1_score(y[test_idx], preds, average='macro'))
            f1_micro_cv.append(f1_score(y[test_idx], preds, average='micro'))
            mcc_cv.append(matthews_corrcoef(y[test_idx], preds))
            
            rec = recall_score(y[test_idx], preds, labels=pops, average=None)
            for i, p in enumerate(pops):
                recall_pops[p].append(rec[i])
                
        row = {
            "Method": method_name,
            "k_SNPs": k,
            "Acc_Mean": np.mean(acc_cv) * 100,
            "Acc_Std": np.std(acc_cv) * 100,
            "Macro_F1": np.mean(f1_macro_cv) * 100,
            "Micro_F1": np.mean(f1_micro_cv) * 100,
            "MCC": np.mean(mcc_cv),
            "Recall_CDX": np.mean(recall_pops['CDX']) * 100,
            "Recall_CHB": np.mean(recall_pops['CHB']) * 100,
            "Recall_CHS": np.mean(recall_pops['CHS']) * 100,
            "Recall_JPT": np.mean(recall_pops['JPT']) * 100,
            "Recall_KHV": np.mean(recall_pops['KHV']) * 100,
        }
        results.append(row)

# Also compute Random Baseline (50 SNPs)
rand_acc, rand_f1_ma, rand_f1_mi, rand_mcc = [], [], [], []
rand_recs = {p: [] for p in pops}
np.random.seed(42)
for _ in range(5):
    rand_idx = np.random.choice(X.shape[1], 50, replace=False)
    X_rand = X[:, rand_idx]
    for train_idx, test_idx in cv.split(X_rand, y):
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        clf.fit(X_rand[train_idx], y[train_idx])
        preds = clf.predict(X_rand[test_idx])
        rand_acc.append(accuracy_score(y[test_idx], preds))
        rand_f1_ma.append(f1_score(y[test_idx], preds, average='macro'))
        rand_f1_mi.append(f1_score(y[test_idx], preds, average='micro'))
        rand_mcc.append(matthews_corrcoef(y[test_idx], preds))
        rec = recall_score(y[test_idx], preds, labels=pops, average=None)
        for i, p in enumerate(pops):
            rand_recs[p].append(rec[i])

rand_row = {
    "Method": "Random Genome-wide (Baseline)",
    "k_SNPs": 50,
    "Acc_Mean": np.mean(rand_acc) * 100,
    "Acc_Std": np.std(rand_acc) * 100,
    "Macro_F1": np.mean(rand_f1_ma) * 100,
    "Micro_F1": np.mean(rand_f1_mi) * 100,
    "MCC": np.mean(rand_mcc),
    "Recall_CDX": np.mean(rand_recs['CDX']) * 100,
    "Recall_CHB": np.mean(rand_recs['CHB']) * 100,
    "Recall_CHS": np.mean(rand_recs['CHS']) * 100,
    "Recall_JPT": np.mean(rand_recs['JPT']) * 100,
    "Recall_KHV": np.mean(rand_recs['KHV']) * 100,
}

df_res = pd.DataFrame(results)
df_res.to_csv("results/tables/tier2_eas_consistent_benchmark.csv", index=False)
print("\n--- RESULTS SUMMARY ---")
print(pd.DataFrame([rand_row] + results).to_string())
