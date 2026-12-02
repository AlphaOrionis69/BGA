#!/usr/bin/env python3
"""
benchmark_all_tree_models_treeshap.py

Exhaustive Tree-Based Algorithm Benchmark for TreeSHAP Integration across Layer 1 & Layer 2:
Evaluates ALL major TreeSHAP-compatible families on the exact feature-selected panels
(Layer 1: Top-50 RFE SNPs; Layer 2 Recommended_500: AFR=150, AMR=50, EAS=100, EUR=100, SAS=100):
  1. CatBoost (depth=2 and depth=4, oblivious symmetric trees)
  2. LightGBM (depth=1 stump and depth=3, leaf-wise boosting)
  3. XGBoost (depth=1 stump, depth=2 regularized, depth=4 baseline)
  4. HistGradientBoosting (depth=1 and depth=2)
  5. RandomForest (n=200)
  6. ExtraTrees (n=300)
  + Reference Linear baselines: Logistic_Regression (LinearSHAP) and Linear_SVM

Verifies shap.TreeExplainer compatibility on each tree family and saves:
  - results/tables/all_tree_models_treeshap_benchmark.csv
  - results/figures/all_tree_models_comparison.png
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import sys
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bga_pipeline_models import LabelEncodedXGB
from train_full_hierarchical_xai_pipeline import load_aligned_layer1_data, load_tier2_data_for_panels

warnings.filterwarnings("ignore")
os.makedirs("results/tables", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)


def get_candidate_models():
    """Return all TreeSHAP-compatible tree classifiers + linear references."""
    return {
        "CatBoost_d2": lambda: CatBoostClassifier(
            iterations=400, depth=2, learning_rate=0.08, l2_leaf_reg=5.0,
            random_seed=42, verbose=0, thread_count=4
        ),
        "CatBoost_d4": lambda: CatBoostClassifier(
            iterations=300, depth=4, learning_rate=0.08, l2_leaf_reg=5.0,
            random_seed=42, verbose=0, thread_count=4
        ),
        "LightGBM_d1": lambda: lgb.LGBMClassifier(
            n_estimators=400, max_depth=1, num_leaves=2, learning_rate=0.08,
            reg_lambda=5.0, reg_alpha=0.5, colsample_bytree=0.5, subsample=0.8,
            random_state=42, n_jobs=4, verbose=-1
        ),
        "LightGBM_d3": lambda: lgb.LGBMClassifier(
            n_estimators=250, max_depth=3, num_leaves=7, learning_rate=0.06,
            reg_lambda=5.0, reg_alpha=0.5, colsample_bytree=0.6, subsample=0.8,
            random_state=42, n_jobs=4, verbose=-1
        ),
        "XGBoost_d1": lambda: LabelEncodedXGB(
            n_estimators=400, max_depth=1, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, reg_alpha=0.5,
            random_state=42, eval_metric="mlogloss", n_jobs=4
        ),
        "XGBoost_d2": lambda: LabelEncodedXGB(
            n_estimators=300, max_depth=2, learning_rate=0.06,
            subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, reg_alpha=0.5,
            random_state=42, eval_metric="mlogloss", n_jobs=4
        ),
        "XGBoost_d4": lambda: LabelEncodedXGB(
            n_estimators=150, max_depth=4, learning_rate=0.08,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
            random_state=42, eval_metric="mlogloss", n_jobs=4
        ),
        "HistGB_d1": lambda: HistGradientBoostingClassifier(
            max_iter=300, max_depth=1, learning_rate=0.08, l2_regularization=5.0, random_state=42
        ),
        "RandomForest_200": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=12, random_state=42, n_jobs=4
        ),
        "ExtraTrees_300": lambda: ExtraTreesClassifier(
            n_estimators=300, max_depth=None, random_state=42, n_jobs=4
        ),
        "LogisticReg_Ref": lambda: LogisticRegression(
            C=1.0, max_iter=1000, random_state=42
        ),
        "LinearSVM_Ref": lambda: LinearSVC(
            C=0.2, random_state=42, max_iter=2000
        ),
    }


def verify_treeshap_support(X, y):
    """Verify shap.TreeExplainer runs cleanly on each tree model family."""
    print("\n--- Verifying shap.TreeExplainer Compatibility ---")
    builders = get_candidate_models()
    for name, builder in builders.items():
        if name.endswith("_Ref"):
            continue
        clf = builder()
        clf.fit(X, y)
        try:
            raw_model = clf.model if isinstance(clf, LabelEncodedXGB) else clf
            exp = shap.TreeExplainer(raw_model)
            sv = exp.shap_values(X[:3])
            print(f"  {name:<18s}: TreeSHAP OK")
        except Exception as e:
            print(f"  {name:<18s}: TreeSHAP FAILED ({type(e).__name__}: {e})")


def main():
    t0 = time.time()
    print("=" * 80)
    print("COMPREHENSIVE TREE MODEL BENCHMARK FOR TREESHAP (LAYER 1 & LAYER 2)")
    print("=" * 80)

    df_aligned, l1_snps, l1_cols = load_aligned_layer1_data()
    afr150 = pd.read_csv("results/tables/tier2_afr_boosted150_panel_snps.csv")["SNP"].tolist()
    sizes = {"AMR": 50, "EAS": 100, "SAS": 100, "EUR": 100, "AFR": 150}
    t2_data = load_tier2_data_for_panels(sizes, afr150)

    X1 = df_aligned[l1_cols].values.astype(np.float32)
    y1 = np.asarray(df_aligned["super_population"], dtype=str)

    # Quick TreeSHAP compatibility check on AMR (fastest multi-class subset)
    verify_treeshap_support(t2_data["AMR"]["X_full"], np.asarray(t2_data["AMR"]["y_full"], dtype=str))

    datasets = [("Layer1_50", X1, y1)]
    for sp in ["AFR", "AMR", "EAS", "EUR", "SAS"]:
        datasets.append((f"L2_{sp}_{sizes[sp]}", t2_data[sp]["X_full"], np.asarray(t2_data[sp]["y_full"], dtype=str)))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    builders = get_candidate_models()
    records = []

    for ds_name, X, y in datasets:
        print(f"\n=== Evaluating {ds_name} (N={len(y)}, SNPs={X.shape[1]}, Classes={len(np.unique(y))}) ===")
        for mname, builder in builders.items():
            accs, f1s, baccs = [], [], []
            for tr, te in cv.split(X, y):
                clf = builder()
                clf.fit(X[tr], y[tr])
                preds = np.ravel(clf.predict(X[te]))
                accs.append(accuracy_score(y[te], preds))
                f1s.append(f1_score(y[te], preds, average="macro"))
                baccs.append(balanced_accuracy_score(y[te], preds))

            acc_m = np.mean(accs) * 100.0
            f1_m = np.mean(f1s) * 100.0
            family = "Linear_Ref" if mname.endswith("_Ref") else "Tree"
            records.append({
                "Dataset": ds_name,
                "Model": mname,
                "Family": family,
                "Accuracy_Mean": acc_m,
                "Accuracy_Std": np.std(accs) * 100.0,
                "Macro_F1_Mean": f1_m,
                "Balanced_Acc_Mean": np.mean(baccs) * 100.0,
            })
            print(f"  {mname:<18s} ({family:<10s}): Acc = {acc_m:6.2f}% ± {np.std(accs)*100:4.2f}% | Macro-F1 = {f1_m:6.2f}%", flush=True)

    df_res = pd.DataFrame(records)
    out_csv = "results/tables/all_tree_models_treeshap_benchmark.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\n[+] Saved full tree benchmark to {out_csv}")

    # Summary of Best Tree vs Best Linear per dataset
    print("\n" + "=" * 80)
    print("SUMMARY: BEST TREE MODEL vs BEST LINEAR REFERENCE")
    print("=" * 80)
    for ds_name, _, _ in datasets:
        sub = df_res[df_res["Dataset"] == ds_name]
        best_tr = sub[sub["Family"] == "Tree"].sort_values("Accuracy_Mean", ascending=False).iloc[0]
        best_lin = sub[sub["Family"] == "Linear_Ref"].sort_values("Accuracy_Mean", ascending=False).iloc[0]
        gap = best_lin["Accuracy_Mean"] - best_tr["Accuracy_Mean"]
        print(f"  {ds_name:<12s}: Best Tree = {best_tr['Model']:<15s} ({best_tr['Accuracy_Mean']:.2f}%) | Best Linear = {best_lin['Model']:<15s} ({best_lin['Accuracy_Mean']:.2f}%) | Gap = {gap:+.2f}%")

    # Plot comparison
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(14, 6))
    tree_models = [m for m in builders.keys() if not m.endswith("_Ref")]
    plot_models = ["CatBoost_d2", "CatBoost_d4", "LightGBM_d1", "XGBoost_d1", "XGBoost_d2", "HistGB_d1", "RandomForest_200", "ExtraTrees_300", "LogisticReg_Ref"]
    sub_p = df_res[df_res["Model"].isin(plot_models)]
    sns.barplot(data=sub_p, x="Dataset", y="Accuracy_Mean", hue="Model", hue_order=plot_models, palette="tab10")
    plt.title("All TreeSHAP-Compatible Models vs Logistic Regression Reference (5-Fold CV)", fontsize=13, weight="bold")
    plt.ylabel("5-Fold Stratified CV Accuracy (%)")
    plt.xlabel("")
    plt.ylim(65, 102)
    plt.legend(title="Algorithm", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    out_fig = "results/figures/all_tree_models_comparison.png"
    plt.savefig(out_fig, dpi=250)
    plt.close()
    print(f"[+] Saved comparison figure to {out_fig}")
    print(f"Total time elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
