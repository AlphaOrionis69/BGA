#!/usr/bin/env python3
"""
benchmark_continent_nested_cv.py

Fast, leak-free 5-Fold Stratified Nested Cross-Validation Benchmark for any 1000G Tier-2 superpopulation.
Inside EVERY training fold (X[tr], y[tr]):
  1. Pairwise Fst pre-filter to 12,000 SNPs -> Pool12k_Pairwise_Fst, Pool12k_L1_Lasso, Pool12k_SVM_RFE
  2. All_Unlinked baseline (all SNPs)

Evaluates k in [100, 250, 500, 1000, 2000, 5000, 10000] across:
  - LR_C0.1, LR_C1.0, LinearSVM_C0.05, LDA_Shrinkage (k <= 2000)

Outputs:
  - results/tables/{sp_lower}_nested_cv_benchmark.csv
"""

import os
import time
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, recall_score

os.makedirs("results/tables", exist_ok=True)


def stratified_pairwise_fst_order(X_tr, y_tr, pops, pairs, limit=12000):
    """Rank SNPs by stratified round-robin pairwise Fst on training fold only."""
    freqs = {p: np.mean(X_tr[y_tr == p], axis=0) / 2.0 for p in pops}
    pair_orders = []
    for p1, p2 in pairs:
        f1, f2 = freqs[p1], freqs[p2]
        p_bar = (f1 + f2) / 2.0
        denom = 4.0 * p_bar * (1.0 - p_bar)
        fst = np.zeros_like(f1)
        v = denom > 1e-5
        fst[v] = ((f1[v] - f2[v]) ** 2) / denom[v]
        pair_orders.append(np.argsort(-fst))

    seen = set()
    ordered = []
    n_snps = X_tr.shape[1]
    for rank_i in range(n_snps):
        for p_ord in pair_orders:
            idx = int(p_ord[rank_i])
            if idx not in seen:
                seen.add(idx)
                ordered.append(idx)
        if len(ordered) >= limit:
            break
    return np.array(ordered[:limit], dtype=np.int32)


def run_superpop(sp):
    t0 = time.time()
    sp_l = sp.lower()
    npz_path = f"data/processed/{sp_l}_tier2/{sp_l}_60k_matrix.npz" if sp == "EAS" else f"data/processed/{sp_l}_tier2/{sp_l}_unlinked_matrix.npz"
    d = np.load(npz_path, allow_pickle=True)
    X, y = d["X"], d["y"]
    pops = np.unique(y)
    pairs = [(pops[i], pops[j]) for i in range(len(pops)) for j in range(i + 1, len(pops))]
    print(f"\n=== {sp}: {X.shape[0]} samples, {X.shape[1]} SNPs, populations={list(pops)} ===", flush=True)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    k_grid = [100, 250, 500, 1000, 2000, 5000, 10000]

    fold_data = []
    for fold_i, (tr, te) in enumerate(cv.split(X, y), 1):
        tf0 = time.time()
        X_tr, y_tr = X[tr], y[tr]
        cand_idx = stratified_pairwise_fst_order(X_tr, y_tr, pops, pairs, limit=12000)
        X_pool_tr = X_tr[:, cand_idx]

        rank_pool_fst = cand_idx.copy()

        l1_pool = LogisticRegression(solver="saga", l1_ratio=1.0, C=0.35, max_iter=60, tol=1e-2, random_state=42)
        l1_pool.fit(X_pool_tr, y_tr)
        rank_pool_l1 = cand_idx[np.argsort(-np.sum(np.abs(l1_pool.coef_), axis=0))]

        rfe_pool = RFE(
            estimator=LinearSVC(C=0.05, random_state=42, max_iter=800),
            n_features_to_select=100,
            step=1000,
        )
        rfe_pool.fit(X_pool_tr, y_tr)
        rank_pool_rfe = cand_idx[np.argsort(rfe_pool.ranking_)]

        fold_data.append({
            "tr": tr,
            "te": te,
            "rankings": {
                "Pool12k_Pairwise_Fst": rank_pool_fst,
                "Pool12k_L1_Lasso": rank_pool_l1,
                "Pool12k_SVM_RFE": rank_pool_rfe,
            },
        })
        print(f"  [{sp} Fold {fold_i}/5] 12k-pool rankings done in {time.time() - tf0:.1f}s", flush=True)

    classifiers = {
        "LR_C0.1": lambda: LogisticRegression(C=0.1, max_iter=500, random_state=42),
        "LR_C1.0": lambda: LogisticRegression(C=1.0, max_iter=500, random_state=42),
        "LinearSVM_C0.05": lambda: LinearSVC(C=0.05, max_iter=1500, random_state=42),
        "LDA_Shrinkage": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    }

    records = []

    def eval_fold_subset(fs_name, k_val, get_cols_fn):
        for clf_name, clf_builder in classifiers.items():
            if clf_name == "LDA_Shrinkage" and k_val > 2000:
                continue
            accs, f1s, baccs = [], [], []
            recalls = {p: [] for p in pops}
            for fd in fold_data:
                tr, te = fd["tr"], fd["te"]
                cols = get_cols_fn(fd)
                clf = clf_builder()
                clf.fit(X[tr][:, cols], y[tr])
                preds = clf.predict(X[te][:, cols])
                accs.append(accuracy_score(y[te], preds))
                f1s.append(f1_score(y[te], preds, average="macro"))
                baccs.append(balanced_accuracy_score(y[te], preds))
                rec_arr = recall_score(y[te], preds, labels=pops, average=None)
                for pi, p in enumerate(pops):
                    recalls[p].append(rec_arr[pi])
            row = {
                "Superpopulation": sp,
                "FS_Method": fs_name,
                "k_SNPs": k_val,
                "Classifier": clf_name,
                "Accuracy_Mean": np.mean(accs) * 100.0,
                "Accuracy_Std": np.std(accs) * 100.0,
                "Macro_F1_Mean": np.mean(f1s) * 100.0,
                "Balanced_Acc_Mean": np.mean(baccs) * 100.0,
            }
            for p in pops:
                row[f"Recall_{p}"] = np.mean(recalls[p]) * 100.0
            records.append(row)

    for fs_name in ["Pool12k_Pairwise_Fst", "Pool12k_L1_Lasso", "Pool12k_SVM_RFE"]:
        for k in k_grid:
            eval_fold_subset(fs_name, k, lambda fd, fn=fs_name, kk=k: fd["rankings"][fn][:kk])
        print(f"  [{sp}] Evaluated {fs_name} (elapsed {time.time() - t0:.1f}s)", flush=True)

    all_cols = np.arange(X.shape[1])
    eval_fold_subset("All_Unlinked", X.shape[1], lambda fd: all_cols)

    df_out = pd.DataFrame(records).sort_values("Accuracy_Mean", ascending=False)
    out_csv = f"results/tables/{sp_l}_nested_cv_benchmark.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"[+] {sp} saved {len(df_out)} rows to {out_csv} in {time.time() - t0:.1f}s", flush=True)
    print(df_out.head(8)[["FS_Method", "k_SNPs", "Classifier", "Accuracy_Mean", "Macro_F1_Mean"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--superpops", nargs="+", required=True)
    args = parser.parse_args()
    for sp in args.superpops:
        run_superpop(sp.upper())
