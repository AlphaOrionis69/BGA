#!/usr/bin/env python3
"""
benchmark_nested_treeshap_vs_linear.py

Leak-Free 5-Fold Stratified Nested Cross-Validation Benchmark comparing:
  - TreeSHAP-compatible tree families (CatBoost, LightGBM, XGBoost, HistGradientBoosting,
    RandomForest, ExtraTrees)
  - LinearSHAP-compatible linear/discriminant models (LR_C1.0, LR_C0.1, LDA_Shrinkage)

Aligned with the NEW hierarchical pipeline configuration:
  - Layer 1: 50 SNPs selected strictly inside each training fold via L1_Lasso (or SVM_RFE)
             on Combined-170 (N = 2,490 aligned samples).
  - Layer 2: Regional panels (total 9,500 SNPs: AFR=1500, AMR=1000, EAS=1000, EUR=3000, SAS=3000)
             selected strictly inside each training fold using the exact hyperparameters in
             results/panels_nested/plan_b_final/panel_manifest.json (via src/export.py).

Outputs:
  - results/tables/nested_treeshap_vs_linear_benchmark.csv
  - results/tables/nested_treeshap_vs_linear_summary.csv
  - results/figures/nested_treeshap_vs_linear_comparison.png
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import sys
import json
import time
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import RFE
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export import rank_snps_on_split, load_continent_matrix

warnings.filterwarnings("ignore")
os.makedirs("results/tables", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

SUPERPOPS = ["AFR", "AMR", "EAS", "EUR", "SAS"]


class SafeLabelEncodedXGB(BaseEstimator, ClassifierMixin):
    """Wrapper ensuring string class labels work cleanly with XGBoost and shap.TreeExplainer."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.le_ = LabelEncoder()
        self.model = xgb.XGBClassifier(**kwargs)

    def fit(self, X, y):
        y_enc = self.le_.fit_transform(y)
        self.classes_ = self.le_.classes_
        self.model.fit(X, y_enc)
        return self

    def predict(self, X):
        preds_enc = self.model.predict(X)
        return self.le_.inverse_transform(np.asarray(preds_enc, dtype=int))

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def get_candidate_models():
    """Return TreeSHAP-compatible tree classifiers + LinearSHAP-compatible linear models."""
    return {
        "CatBoost_d2": lambda: CatBoostClassifier(
            iterations=350, depth=2, learning_rate=0.08, l2_leaf_reg=5.0,
            rsm=0.35, random_seed=42, verbose=0, thread_count=4
        ),
        "CatBoost_d4": lambda: CatBoostClassifier(
            iterations=250, depth=4, learning_rate=0.08, l2_leaf_reg=5.0,
            rsm=0.35, random_seed=42, verbose=0, thread_count=4
        ),
        "LightGBM_d1": lambda: lgb.LGBMClassifier(
            n_estimators=350, max_depth=1, num_leaves=2, learning_rate=0.08,
            reg_lambda=5.0, reg_alpha=0.5, colsample_bytree=0.4, subsample=0.8,
            random_state=42, n_jobs=4, verbose=-1
        ),
        "LightGBM_d3": lambda: lgb.LGBMClassifier(
            n_estimators=250, max_depth=3, num_leaves=7, learning_rate=0.06,
            reg_lambda=5.0, reg_alpha=0.5, colsample_bytree=0.4, subsample=0.8,
            random_state=42, n_jobs=4, verbose=-1
        ),
        "XGBoost_d1": lambda: SafeLabelEncodedXGB(
            n_estimators=350, max_depth=1, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.4, reg_lambda=5.0, reg_alpha=0.5,
            random_state=42, eval_metric="mlogloss", n_jobs=4
        ),
        "XGBoost_d2": lambda: SafeLabelEncodedXGB(
            n_estimators=250, max_depth=2, learning_rate=0.06,
            subsample=0.8, colsample_bytree=0.4, reg_lambda=5.0, reg_alpha=0.5,
            random_state=42, eval_metric="mlogloss", n_jobs=4
        ),
        "HistGB_d1": lambda: HistGradientBoostingClassifier(
            max_iter=250, max_depth=1, learning_rate=0.08,
            l2_regularization=5.0, max_features=0.4, random_state=42
        ),
        "RandomForest_200": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=12, random_state=42, n_jobs=4
        ),
        "ExtraTrees_300": lambda: ExtraTreesClassifier(
            n_estimators=300, max_depth=None, random_state=42, n_jobs=4
        ),
        "LR_C1.0": lambda: LogisticRegression(
            C=1.0, max_iter=1000, random_state=42
        ),
        "LR_C0.1": lambda: LogisticRegression(
            C=0.1, max_iter=1000, random_state=42
        ),
        "LDA_Shrinkage": lambda: LinearDiscriminantAnalysis(
            solver="lsqr", shrinkage="auto"
        ),
    }


def verify_treeshap_support(X, y):
    """Verify shap.TreeExplainer compatibility across all tree model families."""
    print("\n--- Verifying shap.TreeExplainer Compatibility ---")
    builders = get_candidate_models()
    linear_names = {"LR_C1.0", "LR_C0.1", "LDA_Shrinkage"}
    for name, builder in builders.items():
        if name in linear_names:
            continue
        clf = builder()
        clf.fit(X, y)
        try:
            raw_model = clf.model if isinstance(clf, SafeLabelEncodedXGB) else clf
            exp = shap.TreeExplainer(raw_model)
            _ = exp.shap_values(X[:3])
            print(f"  {name:<18s}: TreeSHAP OK")
        except Exception as e:
            print(f"  {name:<18s}: TreeSHAP FAILED ({type(e).__name__}: {e})")


def load_aligned_layer1_matrix():
    csv_path = (
        "data/processed/genotype_matrix_combined170.csv"
        if os.path.exists("data/processed/genotype_matrix_combined170.csv")
        else "data/processed/master_genotype_matrix.csv"
    )
    df = pd.read_csv(csv_path)
    df["sample_id"] = df["sample_id"].astype(str)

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

    df_aligned = df[df["sample_id"].isin(valid_iids)].sort_values("sample_id").reset_index(drop=True)
    snp_cols = [c for c in df_aligned.columns if c.endswith("_add")]
    X1 = np.asarray(df_aligned[snp_cols], dtype=np.float32)
    y1 = np.asarray(df_aligned["super_population"], dtype=object)
    return X1, y1


def select_layer1_fold_cols(X_tr, y_tr, k_l1=50, method="L1_Lasso", random_state=42):
    """Select top-k Layer-1 SNPs strictly inside the training fold."""
    if method == "L1_Lasso":
        l1 = LogisticRegression(
            solver="saga", l1_ratio=1.0, C=0.5, max_iter=500, tol=1e-3, random_state=random_state
        )
        l1.fit(X_tr, y_tr)
        rank = np.argsort(-np.sum(np.abs(l1.coef_), axis=0), kind="stable")
        return rank[:k_l1]
    if method == "SVM_RFE":
        rfe = RFE(
            estimator=LinearSVC(C=0.1, dual=True, random_state=random_state, max_iter=1500),
            n_features_to_select=5,
            step=5,
        )
        rfe.fit(X_tr, y_tr)
        rank = np.argsort(rfe.ranking_, kind="stable")
        return rank[:k_l1]
    raise ValueError(f"Unsupported Layer-1 FS method: {method}")


def main():
    parser = argparse.ArgumentParser(
        description="Leak-free 5-Fold Nested CV Benchmark: TreeSHAP vs LinearSHAP on New Pipeline Panels."
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="results/panels_nested/plan_b_final/panel_manifest.json",
        help="Path to Tier-2 panel_manifest.json (default: results/panels_nested/plan_b_final/panel_manifest.json)",
    )
    parser.add_argument("--l1-k", type=int, default=50, help="Number of Layer-1 SNPs (default: 50)")
    parser.add_argument(
        "--l1-fs",
        type=str,
        default="L1_Lasso",
        choices=["L1_Lasso", "SVM_RFE"],
        help="Layer-1 feature selection algorithm inside each fold (default: L1_Lasso)",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="StratifiedKFold splits (default: 5)")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    t0 = time.time()
    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    print("=" * 84)
    print("LEAK-FREE 5-FOLD NESTED CV: TREESHAP vs LINEARSHAP (NEW PIPELINE CONFIG)")
    print(f"Manifest: {args.manifest} | Layer-1: {args.l1_fs} (k={args.l1_k})")
    print("=" * 84)

    X1, y1 = load_aligned_layer1_matrix()
    cv = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.random_state)

    # Pre-compute leak-free fold subsets for Layer 1
    l1_folds = []
    for tr, te in cv.split(X1, y1):
        cols = select_layer1_fold_cols(
            X1[tr], y1[tr], k_l1=args.l1_k, method=args.l1_fs, random_state=args.random_state
        )
        l1_folds.append((X1[tr][:, cols], y1[tr], X1[te][:, cols], y1[te]))

    verify_treeshap_support(l1_folds[0][0], l1_folds[0][1])

    fold_datasets = [(f"Layer1_{args.l1_k}", args.l1_k, l1_folds)]

    # Pre-compute leak-free fold subsets for each Layer-2 superpopulation using manifest settings
    for sp in SUPERPOPS:
        tf0 = time.time()
        cfg = manifest["continents"][sp]
        k_sp = int(cfg["k"])
        fs_method = cfg["fs_method"]
        pool_size = cfg["pool_size"]
        fst_params = cfg.get("fst_params", {})
        fs_params = cfg.get("fs_params", {})

        X_sp, y_sp, _, _ = load_continent_matrix(sp)
        y_sp = np.asarray(y_sp, dtype=object)
        pops = sorted(list(np.unique(y_sp)))
        pairs = [(pops[i], pops[j]) for i in range(len(pops)) for j in range(i + 1, len(pops))]

        sp_folds = []
        for tr, te in cv.split(X_sp, y_sp):
            ranked_cols = rank_snps_on_split(
                X_sp[tr], y_sp[tr], pops, pairs,
                fs_method=fs_method,
                target_k=k_sp,
                pool_size=pool_size,
                fst_params=fst_params,
                fs_params=fs_params,
                random_state=args.random_state,
            )[:k_sp]
            sp_folds.append((X_sp[tr][:, ranked_cols], y_sp[tr], X_sp[te][:, ranked_cols], y_sp[te]))

        fold_datasets.append((f"L2_{sp}_{k_sp}", k_sp, sp_folds))
        print(
            f"[+] Prepared leak-free 5-fold subsets for L2_{sp}_{k_sp} "
            f"({fs_method}, pool={pool_size}) in {time.time() - tf0:.1f}s",
            flush=True,
        )

    builders = get_candidate_models()
    linear_names = {"LR_C1.0", "LR_C0.1", "LDA_Shrinkage"}
    records = []

    for ds_name, k_val, folds in fold_datasets:
        n_samples = len(folds[0][1]) + len(folds[0][3])
        n_classes = len(np.unique(folds[0][1]))
        print(f"\n=== Evaluating {ds_name} (N={n_samples}, k={k_val} SNPs, Classes={n_classes}) ===", flush=True)

        for mname, builder in builders.items():
            accs, f1s, baccs = [], [], []
            for X_tr_f, y_tr_f, X_te_f, y_te_f in folds:
                clf = builder()
                clf.fit(X_tr_f, y_tr_f)
                preds = np.ravel(clf.predict(X_te_f))
                accs.append(accuracy_score(y_te_f, preds))
                f1s.append(f1_score(y_te_f, preds, average="macro"))
                baccs.append(balanced_accuracy_score(y_te_f, preds))

            acc_m = float(np.mean(accs) * 100.0)
            acc_s = float(np.std(accs) * 100.0)
            f1_m = float(np.mean(f1s) * 100.0)
            bacc_m = float(np.mean(baccs) * 100.0)
            family = "LinearSHAP" if mname in linear_names else "TreeSHAP"

            records.append({
                "Dataset": ds_name,
                "k_SNPs": int(k_val),
                "Model": mname,
                "XAI_Family": family,
                "Accuracy_Mean": round(acc_m, 2),
                "Accuracy_Std": round(acc_s, 2),
                "Macro_F1_Mean": round(f1_m, 2),
                "Balanced_Acc_Mean": round(bacc_m, 2),
            })
            print(
                f"  {mname:<18s} ({family:<10s}): Acc = {acc_m:6.2f}% ± {acc_s:4.2f}% | Macro-F1 = {f1_m:6.2f}%",
                flush=True,
            )

    df_res = pd.DataFrame(records)
    out_csv = "results/tables/nested_treeshap_vs_linear_benchmark.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\n[+] Saved full Nested CV TreeSHAP vs LinearSHAP table to {out_csv}")

    summary_rows = []
    print("\n" + "=" * 84)
    print("SUMMARY: BEST TREESHAP MODEL vs BEST LINEARSHAP MODEL (5-FOLD NESTED CV)")
    print("=" * 84)
    for ds_name, k_val, _ in fold_datasets:
        sub = df_res[df_res["Dataset"] == ds_name]
        best_tr = sub[sub["XAI_Family"] == "TreeSHAP"].sort_values(["Accuracy_Mean", "Macro_F1_Mean"], ascending=False).iloc[0]
        best_lin = sub[sub["XAI_Family"] == "LinearSHAP"].sort_values(["Accuracy_Mean", "Macro_F1_Mean"], ascending=False).iloc[0]
        gap = round(float(best_lin["Accuracy_Mean"] - best_tr["Accuracy_Mean"]), 2)
        summary_rows.append({
            "Dataset": ds_name,
            "k_SNPs": int(k_val),
            "Best_Tree_Model": best_tr["Model"],
            "Best_Tree_Acc": best_tr["Accuracy_Mean"],
            "Best_Tree_MacroF1": best_tr["Macro_F1_Mean"],
            "Best_Linear_Model": best_lin["Model"],
            "Best_Linear_Acc": best_lin["Accuracy_Mean"],
            "Best_Linear_MacroF1": best_lin["Macro_F1_Mean"],
            "Linear_Gain_Pct": gap,
        })
        print(
            f"  {ds_name:<14s}: Best Tree = {best_tr['Model']:<16s} ({best_tr['Accuracy_Mean']:5.2f}%) | "
            f"Best Linear = {best_lin['Model']:<13s} ({best_lin['Accuracy_Mean']:5.2f}%) | "
            f"Linear Gain = {gap:+.2f}%"
        )

    df_sum = pd.DataFrame(summary_rows)
    sum_csv = "results/tables/nested_treeshap_vs_linear_summary.csv"
    df_sum.to_csv(sum_csv, index=False)
    print(f"[+] Saved summary table to {sum_csv}")

    # Plot comparison
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(14, 6))
    plot_models = [
        "CatBoost_d2", "CatBoost_d4", "LightGBM_d1", "LightGBM_d3",
        "XGBoost_d1", "XGBoost_d2", "HistGB_d1", "RandomForest_200",
        "ExtraTrees_300", "LR_C1.0", "LDA_Shrinkage"
    ]
    sub_p = df_res[df_res["Model"].isin(plot_models)]
    sns.barplot(data=sub_p, x="Dataset", y="Accuracy_Mean", hue="Model", hue_order=plot_models, palette="tab20")
    plt.title("TreeSHAP vs LinearSHAP Models on New Pipeline Panels (5-Fold Nested CV)", fontsize=13, weight="bold")
    plt.ylabel("5-Fold Nested CV Accuracy (%)")
    plt.xlabel("")
    plt.ylim(60, 102)
    plt.legend(title="Model", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    out_fig = "results/figures/nested_treeshap_vs_linear_comparison.png"
    plt.savefig(out_fig, dpi=250)
    plt.close()
    print(f"[+] Saved comparison figure to {out_fig}")
    print(f"Total time elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
