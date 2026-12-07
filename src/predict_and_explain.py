#!/usr/bin/env python3
"""
predict_and_explain_sample.py

Standalone Inference + Dual-Layer SHAP Explainer for the Hierarchical BGA Pipeline.
Loads a persisted bundle (e.g. models/bga_nested_plan_b_final_pipeline.joblib), runs:
  1. Layer 1: Continental Superpopulation classification (Top-50 RFE SNPs) + SHAP Waterfall
  2. Layer 2: Intra-continental Subpopulation classification (Regional Tier-2 SNPs) + SHAP Waterfall

Note: Running on a 1000 Genomes sample with a 100%-trained production bundle is an in-sample
demonstration/XAI inspection. Report leak-free accuracy from Nested CV benchmarks instead.

Usage:
    .venv/bin/python src/predict_and_explain_sample.py \
        --sample-id HG02136 \
        --bundle models/bga_nested_plan_b_final_pipeline.joblib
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

# Optional legacy import for unpickling older XGBoost bundles if present
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from bga_pipeline_models import LabelEncodedXGB  # noqa: F401
except ImportError:
    pass


def extract_shap_single(explainer, x_row):
    """Compute SHAP values and base values with consistent (n_samples, n_features, n_classes) shape."""
    exp = explainer(x_row)
    vals = np.asarray(exp.values)
    bases = np.asarray(exp.base_values)
    if vals.ndim == 2:
        vals = vals[:, :, np.newaxis]
    n_samples, _, n_classes = vals.shape
    if bases.ndim == 0:
        bases = np.full((n_samples, n_classes), float(bases), dtype=np.float64)
    elif bases.ndim == 1:
        if n_samples == 1 and len(bases) == n_classes:
            bases = bases[np.newaxis, :]
        elif len(bases) == n_samples:
            bases = np.tile(bases[:, np.newaxis], (1, n_classes))
        else:
            bases = np.broadcast_to(bases, (n_samples, n_classes)).copy()
    return vals, bases


def load_layer1_sample(sample_id, bundle):
    """Fetch Layer-1 genotype vector and ground-truth labels for a 1000 Genomes sample_id."""
    sample_id = str(sample_id)
    df_master = pd.read_csv("data/processed/master_genotype_matrix.csv")
    df_master["sample_id"] = df_master["sample_id"].astype(str)
    row_m = df_master[df_master["sample_id"] == sample_id]
    if len(row_m) == 0:
        raise ValueError(f"Sample ID '{sample_id}' not found in data/processed/master_genotype_matrix.csv")

    true_super = str(row_m.iloc[0]["super_population"])
    true_sub = str(row_m.iloc[0]["population"])

    missing_cols = [c for c in bundle["layer1"]["cols"] if c not in df_master.columns]
    if missing_cols:
        raise KeyError(f"Missing Layer-1 SNP columns in master_genotype_matrix.csv: {missing_cols[:5]}")

    x1 = row_m[bundle["layer1"]["cols"]].values.astype(np.float32)
    return x1, true_super, true_sub


def load_layer2_sample(sample_id, superpop, snps):
    """Fetch aligned Layer-2 genotype vector for sample_id from the superpopulation archive."""
    sample_id = str(sample_id)
    sp_lower = superpop.lower()
    npz_path = (
        "data/processed/eas_tier2/eas_60k_matrix.npz"
        if superpop == "EAS"
        else f"data/processed/{sp_lower}_tier2/{sp_lower}_unlinked_matrix.npz"
    )
    d = np.load(npz_path, allow_pickle=True)
    iids = np.array([str(x) for x in d["iids"].tolist()])
    matches = np.where(iids == sample_id)[0]
    if len(matches) == 0:
        raise ValueError(f"Sample ID '{sample_id}' not found in {npz_path} (likely filtered during PLINK QC).")

    clean_col_map = {str(col).split("_")[0]: idx for idx, col in enumerate(d["snp_cols"])}
    missing_snps = [s for s in snps if s not in clean_col_map]
    if missing_snps:
        raise KeyError(f"{len(missing_snps)} Layer-2 SNPs missing from {npz_path}: {missing_snps[:5]}")

    col_indices = [clean_col_map[s] for s in snps]
    x2 = d["X"][matches[0], col_indices].astype(np.float32).reshape(1, -1)
    return x2


def format_top_probs(classes, probs, top_n=3):
    order = np.argsort(-probs)[:top_n]
    return ", ".join(f"{classes[i]}={probs[i] * 100.0:.2f}%" for i in order)


def predict_and_explain(
    sample_id,
    bundle_path="models/bga_nested_plan_b_final_pipeline.joblib",
    out_dir="results/figures/inference",
    top_k=5,
):
    os.makedirs(out_dir, exist_ok=True)
    bundle = joblib.load(bundle_path)
    sample_id = str(sample_id)

    x1, true_super, true_sub = load_layer1_sample(sample_id, bundle)

    # --- LAYER 1 ---
    l1 = bundle["layer1"]
    clf1 = l1["model"]
    pred_super = str(clf1.predict(x1)[0])
    probs1 = clf1.predict_proba(x1)[0]
    classes1 = [str(c) for c in clf1.classes_]
    c1_idx = classes1.index(pred_super)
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

    l1_status = "CORRECT" if pred_super == true_super else "MISROUTED"
    print("=" * 76)
    print(f"SAMPLE INFERENCE REPORT: {sample_id} (Ground Truth: {true_super} / {true_sub})")
    print(f"Bundle: {bundle_path}")
    print("=" * 76)
    print(f"[Layer 1] Model: {l1['model_name']} | Explainer: {l1['explainer_type']} | SNPs: {len(l1['snps'])}")
    print(f"  -> Prediction: {pred_super} ({conf1:.2f}%) [{l1_status}]")
    print(f"  -> Top Probs : {format_top_probs(classes1, probs1, top_n=len(classes1))}")
    top1 = np.argsort(-np.abs(sv1[0, :, c1_idx]))[:top_k]
    print(f"  -> Top-{top_k} Layer-1 SHAP Contributors:")
    for j in top1:
        print(f"     * {l1['snps'][j]:<12} (dosage={x1[0, j]:g}) : SHAP={sv1[0, j, c1_idx]:+.4f}")
    print(f"  -> Waterfall saved: {wf1_path}")

    # --- LAYER 2 ---
    if pred_super != true_super:
        print(
            f"\n[Layer 2] Misrouted at Layer 1 ({pred_super} != {true_super}); "
            f"cannot slice {pred_super} Tier-2 SNPs from {true_super} archive."
        )
        print("=" * 76)
        return

    l2 = bundle["layer2"][pred_super]
    x2 = load_layer2_sample(sample_id, pred_super, l2["snps"])

    clf2 = l2["model"]
    pred_sub = str(clf2.predict(x2)[0])
    probs2 = clf2.predict_proba(x2)[0]
    classes2 = [str(c) for c in clf2.classes_]
    c2_idx = classes2.index(pred_sub)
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
    plt.title(
        f"Layer 2 {pred_super} ({l2['model_name']} + {l2['explainer_type']}): {sample_id} -> {pred_sub} ({conf2:.1f}%)",
        fontsize=11,
        weight="bold",
    )
    plt.tight_layout()
    plt.savefig(wf2_path, dpi=250)
    plt.close()

    l2_status = "CORRECT" if pred_sub == true_sub else "INCORRECT"
    print(f"\n[Layer 2 - {pred_super}] Model: {l2['model_name']} | Explainer: {l2['explainer_type']} | SNPs: {len(l2['snps'])}")
    print(f"  -> Prediction: {pred_sub} ({conf2:.2f}%) [{l2_status}]")
    print(f"  -> Top Probs : {format_top_probs(classes2, probs2, top_n=min(4, len(classes2)))}")
    top2 = np.argsort(-np.abs(sv2[0, :, c2_idx]))[:top_k]
    print(f"  -> Top-{top_k} Layer-2 SHAP Contributors:")
    for j in top2:
        print(f"     * {l2['snps'][j]:<12} (dosage={x2[0, j]:g}) : SHAP={sv2[0, j, c2_idx]:+.4f}")
    print(f"  -> Waterfall saved: {wf2_path}")
    print("=" * 76)


def main():
    parser = argparse.ArgumentParser(description="Run 2-layer BGA prediction + Dual-Layer SHAP explanation for a sample.")
    parser.add_argument("--sample-id", type=str, default="HG02136", help="1000 Genomes sample_id (e.g., HG02136, NA19225)")
    parser.add_argument(
        "--bundle",
        type=str,
        default="models/bga_nested_plan_b_final_pipeline.joblib",
        help="Path to saved pipeline bundle",
    )
    parser.add_argument("--out-dir", type=str, default="results/figures/inference", help="Output folder for waterfall PNGs")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top SHAP SNP contributors to print (default: 5)")
    args = parser.parse_args()
    predict_and_explain(args.sample_id, bundle_path=args.bundle, out_dir=args.out_dir, top_k=args.top_k)


if __name__ == "__main__":
    main()