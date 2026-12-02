#!/usr/bin/env python3
"""
predict_and_explain_sample.py

Standalone Inference + Dual-Layer SHAP Explainer for the Full Hierarchical BGA Pipeline.
Loads the persisted bundle from models/bga_full_pipeline.joblib, runs:
  1. Layer 1: Continental Superpopulation classification (Top-50 RFE SNPs) + SHAP Waterfall
  2. Layer 2: Intra-continental Subpopulation classification (Regional SVM-RFE SNPs) + SHAP Waterfall

Usage:
    .venv/bin/python src/predict_and_explain_sample.py --sample-id HG02136
    .venv/bin/python src/predict_and_explain_sample.py --sample-id NA19225
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import sys
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

# Ensure shared model wrapper is importable when unpickling models/bga_full_pipeline.joblib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bga_pipeline_models import LabelEncodedXGB  # noqa: F401


def extract_shap_single(explainer, x_row):
    """Compute SHAP values and base values with consistent (1, n_features, n_classes) shape."""
    exp = explainer(x_row)
    vals = exp.values
    bases = exp.base_values
    if vals.ndim == 2:
        vals = vals[:, :, np.newaxis]
    if np.ndim(bases) == 1:
        bases = np.tile(bases[:, np.newaxis], (1, vals.shape[2]))
    return vals, bases


def load_sample_genotypes(sample_id, bundle):
    """Fetch aligned Layer-1 and Layer-2 genotype vectors for a given 1000 Genomes sample_id."""
    df_master = pd.read_csv("data/processed/master_genotype_matrix.csv")
    row_m = df_master[df_master["sample_id"] == sample_id]
    if len(row_m) == 0:
        raise ValueError(f"Sample ID '{sample_id}' not found in data/processed/master_genotype_matrix.csv")

    true_super = row_m.iloc[0]["super_population"]
    true_sub = row_m.iloc[0]["population"]
    x1 = row_m[bundle["layer1"]["cols"]].values.astype(np.float32)

    # Load Layer-2 genotype row from the sample's true superpopulation archive
    # (for real unknown samples outside 1000G, all 500 Tier-2 SNPs come from one unified VCF/CSV)
    sp_lower = true_super.lower()
    npz_path = (
        "data/processed/eas_tier2/eas_60k_matrix.npz"
        if true_super == "EAS"
        else f"data/processed/{sp_lower}_tier2/{sp_lower}_unlinked_matrix.npz"
    )
    d = np.load(npz_path, allow_pickle=True)
    matches = np.where(d["iids"] == sample_id)[0]
    if len(matches) == 0:
        raise ValueError(f"Sample ID '{sample_id}' not found in {npz_path} (likely filtered during PLINK QC).")

    clean_col_map = {col.split("_")[0]: idx for idx, col in enumerate(d["snp_cols"])}
    return x1, d["X"][matches[0]], clean_col_map, true_super, true_sub


def predict_and_explain(sample_id, bundle_path="models/bga_full_pipeline.joblib", out_dir="results/figures"):
    os.makedirs(out_dir, exist_ok=True)
    bundle = joblib.load(bundle_path)

    x1, x2_raw_row, clean_col_map, true_super, true_sub = load_sample_genotypes(sample_id, bundle)

    # --- LAYER 1 ---
    l1 = bundle["layer1"]
    clf1 = l1["model"]
    pred_super = clf1.predict(x1)[0]
    probs1 = clf1.predict_proba(x1)[0]
    c1_idx = list(clf1.classes_).index(pred_super)
    conf1 = probs1[c1_idx] * 100.0

    sv1, base1 = extract_shap_single(l1["explainer"], x1)
    exp1_obj = shap.Explanation(
        values=sv1[0, :, c1_idx],
        base_values=base1[0, c1_idx],
        data=x1[0],
        feature_names=l1["snps"],
    )
    wf1_path = os.path.join(out_dir, f"inference_{sample_id}_layer1_waterfall.png")
    plt.figure(figsize=(9, 5.5))
    shap.plots.waterfall(exp1_obj, max_display=10, show=False)
    plt.title(f"Layer 1 ({l1['explainer_type']}): {sample_id} -> {pred_super} ({conf1:.1f}%)", fontsize=11, weight="bold")
    plt.tight_layout()
    plt.savefig(wf1_path, dpi=250)
    plt.close()

    print("=" * 72)
    print(f"SAMPLE INFERENCE REPORT: {sample_id} (Ground Truth: {true_super} / {true_sub})")
    print("=" * 72)
    print(f"[Layer 1] Model: {l1['model_name']} | Explainer: {l1['explainer_type']} | SNPs: {len(l1['snps'])}")
    print(f"  -> Prediction: {pred_super} (Confidence: {conf1:.2f}%)")
    top1 = np.argsort(-np.abs(sv1[0, :, c1_idx]))[:5]
    print("  -> Top Layer-1 SHAP Contributors:")
    for j in top1:
        print(f"     * {l1['snps'][j]:<12} (dosage={int(x1[0, j])}) : SHAP={sv1[0, j, c1_idx]:+.4f}")
    print(f"  -> Waterfall saved: {wf1_path}")

    # --- LAYER 2 ---
    if pred_super != true_super:
        print(f"\n[Layer 2] Misrouted at Layer 1 ({pred_super} != {true_super}); cannot slice {pred_super} SNPs from {true_super} archive.")
        return

    l2 = bundle["layer2"][pred_super]
    col_indices = [clean_col_map[s] for s in l2["snps"]]
    x2 = x2_raw_row[col_indices].astype(np.float32).reshape(1, -1)

    clf2 = l2["model"]
    pred_sub = clf2.predict(x2)[0]
    probs2 = clf2.predict_proba(x2)[0]
    c2_idx = list(clf2.classes_).index(pred_sub)
    conf2 = probs2[c2_idx] * 100.0

    sv2, base2 = extract_shap_single(l2["explainer"], x2)
    exp2_obj = shap.Explanation(
        values=sv2[0, :, c2_idx],
        base_values=base2[0, c2_idx],
        data=x2[0],
        feature_names=l2["snps"],
    )
    wf2_path = os.path.join(out_dir, f"inference_{sample_id}_layer2_waterfall.png")
    plt.figure(figsize=(9, 5.5))
    shap.plots.waterfall(exp2_obj, max_display=10, show=False)
    plt.title(f"Layer 2 {pred_super} ({l2['explainer_type']}): {sample_id} -> {pred_sub} ({conf2:.1f}%)", fontsize=11, weight="bold")
    plt.tight_layout()
    plt.savefig(wf2_path, dpi=250)
    plt.close()

    print(f"\n[Layer 2 - {pred_super}] Model: {l2['model_name']} | Explainer: {l2['explainer_type']} | SNPs: {len(l2['snps'])}")
    print(f"  -> Prediction: {pred_sub} (Confidence: {conf2:.2f}%)")
    top2 = np.argsort(-np.abs(sv2[0, :, c2_idx]))[:5]
    print("  -> Top Layer-2 SHAP Contributors:")
    for j in top2:
        print(f"     * {l2['snps'][j]:<12} (dosage={int(x2[0, j])}) : SHAP={sv2[0, j, c2_idx]:+.4f}")
    print(f"  -> Waterfall saved: {wf2_path}")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="Run 2-layer BGA prediction + Dual-Layer SHAP explanation for a sample.")
    parser.add_argument("--sample-id", type=str, default="HG02136", help="1000 Genomes sample_id (e.g., HG02136, NA19225)")
    parser.add_argument("--bundle", type=str, default="models/bga_full_pipeline.joblib", help="Path to saved pipeline bundle")
    args = parser.parse_args()
    predict_and_explain(args.sample_id, bundle_path=args.bundle)


if __name__ == "__main__":
    main()
