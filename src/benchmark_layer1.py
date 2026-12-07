#!/usr/bin/env python3
"""
benchmark_layer1_nested_cv.py

5-Fold Stratified Nested Cross-Validation Benchmark for Layer 1
(5 Continental Superpopulations: AFR, AMR, EAS, EUR, SAS) on Combined-170 (168 SNPs).

Inside EVERY training fold (X[tr], y[tr]):
  1. Pairwise_Fst    : Stratified round-robin pairwise Fst across all 10 continent pairs
  2. L1_Lasso        : L1-penalized Multinomial Logistic Regression feature ranking
  3. SVM_RFE         : Recursive Feature Elimination with LinearSVC (step=5)
  4. All_Combined170 : Full 168-SNP baseline

Evaluates k in [5, 10, 15, 20, 30, 40, 50, 75, 100, 125, 150] across:
  - LR_C0.1, LR_C1.0, LinearSVM_C0.05, LDA_Shrinkage

Outputs:
  - results/tables/layer1_nested_cv_benchmark_{scope}.csv
  - results/tables/layer1_nested_cv_best_by_k_{scope}.csv
"""

import os
import time
import argparse
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, recall_score

warnings.filterwarnings("ignore")
os.makedirs("results/tables", exist_ok=True)

SUPERPOPS = ["AFR", "AMR", "EAS", "EUR", "SAS"]


def stratified_pairwise_fst_order(X_tr, y_tr, pops, pairs):
    """Rank all SNPs by stratified round-robin pairwise Fst on training fold only."""
    freqs = {p: np.mean(X_tr[y_tr == p], axis=0) / 2.0 for p in pops}
    pair_orders = []
    for p1, p2 in pairs:
        f1, f2 = freqs[p1], freqs[p2]
        p_bar = (f1 + f2) / 2.0
        denom = 4.0 * p_bar * (1.0 - p_bar)
        fst = np.zeros_like(f1, dtype=np.float64)
        v = denom > 1e-5
        fst[v] = ((f1[v] - f2[v]) ** 2) / denom[v]
        pair_orders.append(np.argsort(-fst, kind="stable"))

    n_snps = X_tr.shape[1]
    seen = set()
    ordered = []
    for rank_i in range(n_snps):
        for p_ord in pair_orders:
            idx = int(p_ord[rank_i])
            if idx not in seen:
                seen.add(idx)
                ordered.append(idx)
        if len(ordered) >= n_snps:
            break
    return np.array(ordered[:n_snps], dtype=np.int32)


def load_layer1_matrix(aligned_only=False):
    csv_path = (
        "data/processed/genotype_matrix_combined170.csv"
        if os.path.exists("data/processed/genotype_matrix_combined170.csv")
        else "data/processed/master_genotype_matrix.csv"
    )
    df = pd.read_csv(csv_path)
    df["sample_id"] = df["sample_id"].astype(str)

    if aligned_only:
        valid_iids = set()
        for sp in SUPERPOPS:
            sp_l = sp.lower()
            npz_path = (
                "data/processed/eas_tier2/eas_60k_matrix.npz"
                if sp == "EAS"
                else f"data/processed/{sp_l}_tier2/{sp_l}_unlinked_matrix.npz"
            )
            d = np.load(npz_path, allow_pickle=True)
            valid_iids.update(str(x) for x in d["iids"].tolist())
        df = df[df["sample_id"].isin(valid_iids)].copy()

    df = df.sort_values("sample_id").reset_index(drop=True)
    snp_cols = [c for c in df.columns if c.endswith("_add")]
    X = df[snp_cols].values.astype(np.float32)
    y = df["super_population"].astype(str).values
    return X, y, snp_cols


def run_layer1_benchmark(aligned_only=False, n_splits=5, random_state=42):
    t0 = time.time()
    X, y, snp_cols = load_layer1_matrix(aligned_only=aligned_only)
    n_snps = X.shape[1]
    pops = np.array(sorted(list(np.unique(y))))
    pairs = [(pops[i], pops[j]) for i in range(len(pops)) for j in range(i + 1, len(pops))]

    scope_tag = "aligned2490" if aligned_only else "full2504"
    print(
        f"\n=== Layer 1 Nested CV ({scope_tag}): {X.shape[0]} samples, {n_snps} SNPs, "
        f"superpopulations={list(pops)} ===",
        flush=True,
    )

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    k_grid = [k for k in [5, 10, 15, 20, 30, 40, 50, 75, 100, 125, 150] if k < n_snps]

    fold_data = []
    for fold_i, (tr, te) in enumerate(cv.split(X, y), 1):
        tf0 = time.time()
        X_tr, y_tr = X[tr], y[tr]

        # 1. Pairwise Fst ranking strictly on training fold
        rank_fst = stratified_pairwise_fst_order(X_tr, y_tr, pops, pairs)

        # 2. L1-Lasso ranking strictly on training fold
        l1 = LogisticRegression(
            solver="saga",
            l1_ratio=1.0,
            C=0.5,
            max_iter=500,
            tol=1e-3,
            random_state=random_state,
        )
        l1.fit(X_tr, y_tr)
        rank_l1 = np.argsort(-np.sum(np.abs(l1.coef_), axis=0), kind="stable").astype(np.int32)

        # 3. SVM-RFE ranking strictly on training fold
        rfe = RFE(
            estimator=LinearSVC(C=0.1, dual=True, random_state=random_state, max_iter=1500),
            n_features_to_select=5,
            step=5,
        )
        rfe.fit(X_tr, y_tr)
        rank_rfe = np.argsort(rfe.ranking_, kind="stable").astype(np.int32)

        fold_data.append({
            "tr": tr,
            "te": te,
            "rankings": {
                "Pairwise_Fst": rank_fst,
                "L1_Lasso": rank_l1,
                "SVM_RFE": rank_rfe,
            },
        })
        print(f"  [Layer 1 Fold {fold_i}/{n_splits}] 3 FS rankings done in {time.time() - tf0:.2f}s", flush=True)

    classifiers = {
        "LR_C0.1": lambda: LogisticRegression(C=0.1, max_iter=1000, random_state=random_state),
        "LR_C1.0": lambda: LogisticRegression(C=1.0, max_iter=1000, random_state=random_state),
        "LinearSVM_C0.05": lambda: LinearSVC(C=0.05, dual=True, max_iter=1500, random_state=random_state),
        "LDA_Shrinkage": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    }

    records = []

    def eval_fold_subset(fs_name, k_val, get_cols_fn):
        for clf_name, clf_builder in classifiers.items():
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
                "Level": "Layer1_Superpop",
                "FS_Method": fs_name,
                "k_SNPs": int(k_val),
                "Classifier": clf_name,
                "Accuracy_Mean": round(float(np.mean(accs) * 100.0), 2),
                "Accuracy_Std": round(float(np.std(accs) * 100.0), 2),
                "Macro_F1_Mean": round(float(np.mean(f1s) * 100.0), 2),
                "Macro_F1_Std": round(float(np.std(f1s) * 100.0), 2),
                "Balanced_Acc_Mean": round(float(np.mean(baccs) * 100.0), 2),
            }
            for p in pops:
                row[f"Recall_{p}"] = round(float(np.mean(recalls[p]) * 100.0), 2)
            records.append(row)

    for fs_name in ["Pairwise_Fst", "L1_Lasso", "SVM_RFE"]:
        for k in k_grid:
            eval_fold_subset(fs_name, k, lambda fd, fn=fs_name, kk=k: fd["rankings"][fn][:kk])
        print(f"  [Layer 1] Evaluated {fs_name} across {len(k_grid)} k-levels", flush=True)

    all_cols = np.arange(n_snps, dtype=np.int32)
    eval_fold_subset("All_Combined170", n_snps, lambda fd: all_cols)

    df_out = pd.DataFrame(records).sort_values(["Accuracy_Mean", "Macro_F1_Mean"], ascending=False)
    out_csv = f"results/tables/layer1_nested_cv_benchmark_{scope_tag}.csv"
    df_out.to_csv(out_csv, index=False)

    best_by_k = (
        df_out.sort_values(["k_SNPs", "Accuracy_Mean", "Macro_F1_Mean"], ascending=[True, False, False])
        .groupby("k_SNPs", as_index=False)
        .first()
    )
    best_csv = f"results/tables/layer1_nested_cv_best_by_k_{scope_tag}.csv"
    best_by_k.to_csv(best_csv, index=False)

    print(f"\n[+] Saved full results ({len(df_out)} rows) to {out_csv} in {time.time() - t0:.1f}s")
    print(f"[+] Saved best-by-k summary to {best_csv}\n")
    print("=== Best Layer 1 Config per k (Nested CV) ===")
    print(
        best_by_k[["k_SNPs", "FS_Method", "Classifier", "Accuracy_Mean", "Accuracy_Std", "Macro_F1_Mean"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="5-Fold Nested CV Benchmark for Layer 1 (Combined-170).")
    parser.add_argument(
        "--aligned-only",
        action="store_true",
        help="Restrict to the 2,490 samples aligned with Tier-2 continent archives (default: all 2,504 samples).",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="Number of StratifiedKFold splits (default: 5)")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()
    run_layer1_benchmark(aligned_only=args.aligned_only, n_splits=args.n_splits, random_state=args.random_state)