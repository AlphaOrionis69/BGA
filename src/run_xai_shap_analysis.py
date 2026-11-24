#!/usr/bin/env python3
"""
run_xai_shap_analysis.py

Explainable AI (XAI) using TreeSHAP for Biogeographical Ancestry (BGA) Inference.
Applies Lundberg's TreeSHAP (TreeExplainer) to a high-performance Tree Ensemble
(RandomForestClassifier / XGBoost) trained on 1000 Genomes Project Phase 3 data.

Key Analyses:
1. Model Training & Accuracy Verification (5 Continental Superpopulations: AFR, AMR, EAS, EUR, SAS).
2. Global Feature Attribution: TreeSHAP calculation across all 168 AISNPs.
3. Class-specific SNP Attribution: Identifying biological markers driving each ancestral class.
4. Forensic Single-Donor Waterfall Analysis: Case-study explanations for representative individuals
   (e.g., explaining why a Kinh individual is EAS, why a Yoruba is AFR, why a British is EUR).
5. High-resolution figures and CSV summary reports for forensic court admissibility (Daubert/Frye standard).
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, balanced_accuracy_score
import shap

os.makedirs("results/tables", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

def main():
    print("=" * 80)
    print("BIOGEOGRAPHICAL ANCESTRY (BGA) - EXPLAINABLE AI (XAI) WITH TREESHAP")
    print("=" * 80)

    # 1. Load Data
    data_path = "data/processed/genotype_matrix_combined170.csv"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        sys.exit(1)

    df = pd.read_csv(data_path)
    print(f"Loaded dataset: {df.shape[0]} individuals, {df.shape[1]} columns.")

    meta_cols = ["sample_id", "population", "super_population", "gender"]
    feature_cols = [c for c in df.columns if c not in meta_cols]
    clean_feature_names = [c.replace("_add", "") for c in feature_cols]
    df.rename(columns={orig: clean for orig, clean in zip(feature_cols, clean_feature_names)}, inplace=True)
    feature_cols = clean_feature_names

    X = df[feature_cols].values
    y = df["super_population"].values
    classes = np.unique(y)
    print(f"Target classes ({len(classes)}): {classes}")
    print(f"Feature count: {len(feature_cols)} AISNPs")

    # 2. Train/Test Split (Stratified 80/20)
    X_train, X_test, y_train, y_test, meta_train, meta_test = train_test_split(
        X, y, df[meta_cols], test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train set: {X_train.shape[0]} samples, Test set: {X_test.shape[0]} samples.")

    # 3. Train Model: Random Forest (Ideal for exact TreeSHAP)
    print("\nTraining RandomForestClassifier (100 estimators, max_depth=10)...")
    clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc * 100:.2f}% | Balanced Accuracy: {bal_acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=clf.classes_))

    # 4. Compute TreeSHAP Values
    print("\nInitializing shap.TreeExplainer...")
    explainer = shap.TreeExplainer(clf)
    
    print("Computing SHAP values for test samples...")
    # TreeExplainer returns shap_values: list of arrays [n_samples, n_features] for each class
    # or an Explanation object
    shap_explanation = explainer(X_test)
    # Check shape
    # For multiclass, shap_explanation.values shape is (n_samples, n_features, n_classes)
    if len(shap_explanation.values.shape) == 3:
        shap_vals = shap_explanation.values
    else:
        # fallback
        shap_vals = explainer.shap_values(X_test)
        if isinstance(shap_vals, list):
            shap_vals = np.stack(shap_vals, axis=-1)

    print(f"TreeSHAP values computed successfully! Shape: {shap_vals.shape}")

    # 5. Global Feature Importance (Mean Absolute SHAP Value across all classes and samples)
    # Mean |SHAP| per feature across all classes
    mean_abs_shap_per_class = np.mean(np.abs(shap_vals), axis=0) # [n_features, n_classes]
    overall_mean_abs_shap = np.mean(mean_abs_shap_per_class, axis=1) # [n_features]

    global_importance_df = pd.DataFrame({
        "SNP": feature_cols,
        "Overall_Mean_Abs_SHAP": overall_mean_abs_shap
    })
    for idx, c in enumerate(clf.classes_):
        global_importance_df[f"SHAP_{c}"] = mean_abs_shap_per_class[:, idx]

    global_importance_df = global_importance_df.sort_values(by="Overall_Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
    global_importance_df["Rank"] = np.arange(1, len(global_importance_df) + 1)
    
    csv_path = "results/tables/xai_shap_global_importance.csv"
    global_importance_df.to_csv(csv_path, index=False)
    print(f"\nSaved Global SHAP Feature Importance to {csv_path}")
    print("\nTop 15 Most Informative AISNPs Globally:")
    print(global_importance_df[["Rank", "SNP", "Overall_Mean_Abs_SHAP", "SHAP_AFR", "SHAP_EUR", "SHAP_EAS", "SHAP_SAS", "SHAP_AMR"]].head(15).to_string(index=False))

    # 6. Global Feature Importance Bar Plot
    top20 = global_importance_df.head(20).copy()
    plt.figure(figsize=(12, 7))
    sns.set_theme(style="whitegrid")
    
    # Stacked bar plot for top 20 SNPs by class contribution
    top20_plot = top20.set_index("SNP")[[f"SHAP_{c}" for c in clf.classes_]]
    top20_plot.columns = clf.classes_
    palette = {"AFR": "#d95f02", "AMR": "#7570b3", "EAS": "#1b9e77", "EUR": "#e7298a", "SAS": "#e6ab02"}
    
    top20_plot.plot(kind="barh", stacked=True, figsize=(12, 8), color=[palette.get(c, "#333") for c in top20_plot.columns])
    plt.title("TreeSHAP Global Ancestry Informative Power (Top 20 AISNPs by Superpopulation)", fontsize=14, weight="bold", pad=15)
    plt.xlabel("Mean Absolute SHAP Value (Impact on Model Log-Odds / Probabilities)", fontsize=12)
    plt.ylabel("Genetic Marker (AISNP rsID)", fontsize=12)
    plt.gca().invert_yaxis()
    plt.legend(title="Superpopulation", title_fontsize='11', loc="lower right", frameon=True)
    plt.tight_layout()
    bar_fig_path = "results/figures/xai_shap_global_importance_top20.png"
    plt.savefig(bar_fig_path, dpi=300)
    plt.close()
    print(f"Saved Global SHAP plot: {bar_fig_path}")

    # 7. Class-specific Beeswarm Summary Plots
    for c_idx, c_name in enumerate(clf.classes_):
        plt.figure(figsize=(10, 6))
        # Create an explanation object for the single class
        exp_class = shap.Explanation(
            values=shap_vals[:, :, c_idx],
            base_values=shap_explanation.base_values[:, c_idx] if hasattr(shap_explanation, "base_values") and len(shap_explanation.base_values.shape) > 1 else np.mean(shap_vals[:, :, c_idx]),
            data=X_test,
            feature_names=feature_cols
        )
        shap.plots.beeswarm(exp_class, max_display=12, show=False)
        plt.title(f"TreeSHAP Beeswarm Summary Plot: Evidence Driving {c_name} Ancestry", fontsize=13, weight="bold")
        plt.tight_layout()
        beeswarm_path = f"results/figures/xai_shap_beeswarm_{c_name}.png"
        plt.savefig(beeswarm_path, dpi=300)
        plt.close()
        print(f"Saved Beeswarm plot for {c_name}: {beeswarm_path}")

    # 8. Single-Donor Forensic Casework Waterfall Analysis
    # Pick representative test individuals from different populations
    representative_samples = []
    pops_to_target = ["KHV", "YRI", "GBR", "GIH", "PEL"]
    for p in pops_to_target:
        matched = meta_test[meta_test["population"] == p]
        if len(matched) > 0:
            sample_row = matched.iloc[0]
            loc_idx = meta_test.index.get_loc(sample_row.name)
            representative_samples.append((p, sample_row["super_population"], sample_row["sample_id"], loc_idx))

    case_study_records = []
    print("\n" + "=" * 80)
    print("SINGLE-DONOR FORENSIC WATERFALL EXPLANATIONS (CASES)")
    print("=" * 80)

    for pop, superpop, sid, test_idx in representative_samples:
        pred_label = y_pred[test_idx]
        pred_probs = clf.predict_proba(X_test[test_idx:test_idx+1])[0]
        c_idx = list(clf.classes_).index(pred_label)

        print(f"\n[Case Donor {sid}] Ground Truth: {superpop} ({pop}) | Predicted: {pred_label} (Confidence: {pred_probs[c_idx]*100:.2f}%)")
        
        # Individual explanation for the predicted class
        single_exp = shap.Explanation(
            values=shap_vals[test_idx, :, c_idx],
            base_values=shap_explanation.base_values[test_idx, c_idx] if hasattr(shap_explanation, "base_values") and len(shap_explanation.base_values.shape) > 1 else 0.2,
            data=X_test[test_idx],
            feature_names=feature_cols
        )

        # Plot Waterfall
        plt.figure(figsize=(9, 6))
        shap.plots.waterfall(single_exp, max_display=10, show=False)
        plt.title(f"Forensic Case Report: Donor {sid} ({pop} -> {pred_label}, Conf: {pred_probs[c_idx]*100:.1f}%)", fontsize=12, weight="bold")
        plt.tight_layout()
        wf_path = f"results/figures/xai_shap_waterfall_{sid}_{pop}_{pred_label}.png"
        plt.savefig(wf_path, dpi=300)
        plt.close()
        print(f"  -> Generated Waterfall figure: {wf_path}")

        # Top 5 positive and negative contributing SNPs for this case
        sample_shap = shap_vals[test_idx, :, c_idx]
        sorted_snp_indices = np.argsort(sample_shap)[::-1]
        top_pos_snps = [f"{feature_cols[i]} (genotype={int(X_test[test_idx, i])}, +{sample_shap[i]:.3f})" for i in sorted_snp_indices[:5] if sample_shap[i] > 0]
        top_neg_snps = [f"{feature_cols[i]} (genotype={int(X_test[test_idx, i])}, {sample_shap[i]:.3f})" for i in sorted_snp_indices[::-1][:3] if sample_shap[i] < 0]

        print(f"  -> Top Diagnostic Biomarkers Favoring {pred_label}: {', '.join(top_pos_snps[:3])}")
        
        case_study_records.append({
            "Sample_ID": sid,
            "Population": pop,
            "Ground_Truth_Superpop": superpop,
            "Predicted_Superpop": pred_label,
            "Confidence": round(pred_probs[c_idx], 4),
            "Top_Positive_Markers": "; ".join(top_pos_snps),
            "Top_Negative_Markers": "; ".join(top_neg_snps),
            "Waterfall_Plot_Path": wf_path
        })

    case_df = pd.DataFrame(case_study_records)
    case_df.to_csv("results/tables/xai_shap_case_studies.csv", index=False)
    print("\nSaved Case Study Summary table to results/tables/xai_shap_case_studies.csv")
    print("=" * 80)
    print("XAI TreeSHAP Analysis Complete!")

if __name__ == "__main__":
    main()
