#!/usr/bin/env python3
"""
train_nested_xai_pipeline.py

Trains the 2-Layer Hierarchical BGA + Dual-Layer LinearSHAP Pipeline using the
fixed Tier-2 panels exported by export_nested_optimal_panels.py (Plan A or Plan B).

Features:
  - Layer 1: Top-50 RFE SNPs (from results/tables/snp_rankings_by_algorithm.json) + LR_C1.0 + LinearSHAP
  - Layer 2: Fixed k-SNP panel per continent from panel_manifest.json + configurable linear model
             (LR_C1.0, LR_C0.1, or LDA_Shrinkage — all natively compatible with LinearSHAP & predict_proba)
  - Generates 80/20 holdout Dual-Layer Beeswarm & Waterfall plots + End-to-End 26-class evaluation
  - Persists final 100%-trained production bundle to models/bga_nested_{mode}_pipeline.joblib
    (directly usable with src/predict_and_explain_sample.py --bundle ...).

Example usage:
  .venv/bin/python src/train_nested_xai_pipeline.py --manifest results/panels_nested/plan_a/panel_manifest.json
  .venv/bin/python src/train_nested_xai_pipeline.py --manifest results/panels_nested/plan_b/panel_manifest.json \\
      --clf-map AFR:LDA_Shrinkage,AMR:LR_C1.0,EAS:LDA_Shrinkage,EUR:LDA_Shrinkage,SAS:LR_C1.0
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import json
import time
import argparse
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

warnings.filterwarnings("ignore")

SUPERPOPS = ["AFR", "AMR", "EAS", "EUR", "SAS"]
LAYER1_K = 50
DEFAULT_CLF_MAP = {sp: "LR_C1.0" for sp in SUPERPOPS}


def parse_clf_map(raw_str):
    out = dict(DEFAULT_CLF_MAP)
    if not raw_str:
        return out
    for item in raw_str.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split(":", 1)
        out[k.strip().upper()] = v.strip()
    return out


def build_classifier(clf_name):
    if clf_name == "LR_C1.0":
        return LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    if clf_name == "LR_C0.1":
        return LogisticRegression(C=0.1, max_iter=1000, random_state=42)
    if clf_name == "LDA_Shrinkage":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    raise ValueError(f"Unsupported XAI-compatible classifier: {clf_name}. Choose LR_C1.0, LR_C0.1, or LDA_Shrinkage.")


def compute_shap_explanation(explainer, X_eval):
    exp = explainer(X_eval)
    vals = exp.values
    bases = exp.base_values
    if vals.ndim == 2:
        vals = vals[:, :, np.newaxis]
    if np.ndim(bases) == 1:
        bases = np.tile(bases[:, np.newaxis], (1, vals.shape[2]))
    return vals, bases


def load_aligned_layer1_data():
    df_master = pd.read_csv("data/processed/master_genotype_matrix.csv")
    with open("results/tables/snp_rankings_by_algorithm.json") as f:
        rankings = json.load(f)

    l1_snps = rankings["RFE (Recursive Elimination)"][:LAYER1_K]
    l1_cols = [f"{snp}_add" for snp in l1_snps]

    valid_iids = set()
    for sp in SUPERPOPS:
        sp_lower = sp.lower()
        p = (
            "data/processed/eas_tier2/eas_60k_matrix.npz"
            if sp == "EAS"
            else f"data/processed/{sp_lower}_tier2/{sp_lower}_unlinked_matrix.npz"
        )
        d = np.load(p, allow_pickle=True)
        valid_iids.update(d["iids"].tolist())

    df_aligned = df_master[df_master["sample_id"].isin(valid_iids)].copy()
    df_aligned = df_aligned.sort_values("sample_id").reset_index(drop=True)
    return df_aligned, l1_snps, l1_cols


def load_tier2_from_manifest(manifest):
    tier2_datasets = {}
    for sp in SUPERPOPS:
        sp_lower = sp.lower()
        info = manifest["continents"][sp]
        panel_df = pd.read_csv(info["panel_csv"])
        selected_snps = panel_df["SNP"].tolist()

        npz_path = (
            "data/processed/eas_tier2/eas_60k_matrix.npz"
            if sp == "EAS"
            else f"data/processed/{sp_lower}_tier2/{sp_lower}_unlinked_matrix.npz"
        )
        d = np.load(npz_path, allow_pickle=True)
        clean_col_map = {str(col).split("_")[0]: idx for idx, col in enumerate(d["snp_cols"])}
        col_indices = [clean_col_map[s] for s in selected_snps if s in clean_col_map]
        kept_snps = [s for s in selected_snps if s in clean_col_map]

        X_sub = d["X"][:, col_indices].astype(np.float32)
        y_sub = d["y"]
        iids = d["iids"]

        tier2_datasets[sp] = {
            "X_full": X_sub,
            "y_full": y_sub,
            "iids": iids,
            "iid_to_row": {str(iid): r for r, iid in enumerate(iids)},
            "snps": kept_snps,
            "pops": sorted(list(np.unique(y_sub))),
        }
    return tier2_datasets


def main():
    parser = argparse.ArgumentParser(description="Train 2-Layer BGA + LinearSHAP XAI pipeline from exported panels.")
    parser.add_argument("--manifest", type=str, required=True, help="Path to panel_manifest.json from export_nested_optimal_panels.py")
    parser.add_argument("--clf-map", type=str, default="", help="Comma-separated SP:Classifier (LR_C1.0, LR_C0.1, LDA_Shrinkage)")
    parser.add_argument("--tag", type=str, default="", help="Optional output tag (defaults to manifest mode, e.g. plan_a)")
    args = parser.parse_args()

    t0 = time.time()
    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    tag = args.tag or manifest.get("mode", "nested")
    clf_map = parse_clf_map(args.clf_map)

    os.makedirs("models", exist_ok=True)
    os.makedirs("results/tables", exist_ok=True)
    fig_dir = os.path.join("results", "figures", f"nested_{tag}")
    os.makedirs(fig_dir, exist_ok=True)

    print("=" * 80)
    print(f"TRAINING NESTED HIERARCHICAL BGA + DUAL-LAYER LINEARSHAP ({tag.upper()})")
    print("=" * 80)

    df_aligned, l1_snps, l1_cols = load_aligned_layer1_data()
    tier2_data = load_tier2_from_manifest(manifest)

    X1 = df_aligned[l1_cols].values.astype(np.float32)
    y_super = df_aligned["super_population"].values
    y_sub = df_aligned["population"].values
    sample_ids = df_aligned["sample_id"].values

    # 80/20 Holdout Split for XAI Plots & Sanity Verification
    tr_idx, te_idx = train_test_split(
        np.arange(len(df_aligned)), test_size=0.2, random_state=42, stratify=y_sub
    )
    train_iids_set = set(sample_ids[tr_idx])

    clf1 = build_classifier("LR_C1.0")
    clf1.fit(X1[tr_idx], y_super[tr_idx])
    exp1 = shap.LinearExplainer(clf1, X1[tr_idx])
    sv1_te, base1_te = compute_shap_explanation(exp1, X1[te_idx])

    l1_pred_te = clf1.predict(X1[te_idx])
    l1_acc = accuracy_score(y_super[te_idx], l1_pred_te) * 100.0
    print(f"[Layer 1 Holdout] 5-Continent Acc = {l1_acc:.2f}% (50 RFE SNPs)")

    for c_idx, c_name in enumerate(clf1.classes_):
        plt.figure(figsize=(10, 6))
        exp_obj = shap.Explanation(
            values=sv1_te[:, :, c_idx],
            base_values=base1_te[:, c_idx],
            data=X1[te_idx],
            feature_names=l1_snps,
        )
        shap.plots.beeswarm(exp_obj, max_display=12, show=False)
        plt.title(f"Layer 1 (LinearSHAP): Evidence Driving {c_name}", fontsize=12, weight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, f"layer1_beeswarm_{c_name}.png"), dpi=250)
        plt.close()

    # Fit Layer 2 on 80% holdout train split
    l2_models, l2_explainers = {}, {}
    target_beeswarm_pop = {"AFR": "ESN", "EAS": "KHV", "EUR": "GBR", "AMR": "PEL", "SAS": "GIH"}

    for sp in SUPERPOPS:
        t2 = tier2_data[sp]
        sp_tr = [i for i, iid in enumerate(t2["iids"]) if str(iid) in train_iids_set]
        sp_te = [i for i, iid in enumerate(t2["iids"]) if str(iid) not in train_iids_set]
        clf2 = build_classifier(clf_map[sp])
        clf2.fit(t2["X_full"][sp_tr], t2["y_full"][sp_tr])
        exp2 = shap.LinearExplainer(clf2, t2["X_full"][sp_tr])
        l2_models[sp] = clf2
        l2_explainers[sp] = exp2

        l2_acc = accuracy_score(t2["y_full"][sp_te], clf2.predict(t2["X_full"][sp_te])) * 100.0
        print(f"  [Layer 2 Holdout - {sp}] {clf_map[sp]} ({len(t2['snps'])} SNPs) -> Acc = {l2_acc:.2f}%")

        sv2_te, base2_te = compute_shap_explanation(exp2, t2["X_full"][sp_te])
        t_pop = target_beeswarm_pop[sp]
        c_idx = list(clf2.classes_).index(t_pop)
        plt.figure(figsize=(10, 6))
        exp_obj = shap.Explanation(
            values=sv2_te[:, :, c_idx],
            base_values=base2_te[:, c_idx],
            data=t2["X_full"][sp_te],
            feature_names=t2["snps"],
        )
        shap.plots.beeswarm(exp_obj, max_display=12, show=False)
        plt.title(f"Layer 2 {sp} ({clf_map[sp]} + LinearSHAP): Driving {t_pop}", fontsize=12, weight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, f"layer2_beeswarm_{sp}_{t_pop}.png"), dpi=250)
        plt.close()

    # Dual-Layer Case Study Waterfalls on 6 representative donors
    target_donors = ["KHV", "ESN", "YRI", "GBR", "PEL", "GIH"]
    case_records = []
    te_pos_map = {orig_i: pos for pos, orig_i in enumerate(te_idx)}

    for target_pop in target_donors:
        matches = [orig_i for orig_i in te_idx if y_sub[orig_i] == target_pop]
        if not matches:
            continue
        orig_i = matches[0]
        te_pos = te_pos_map[orig_i]
        sid = str(sample_ids[orig_i])
        true_sp = y_super[orig_i]

        pred_sp = clf1.predict(X1[orig_i : orig_i + 1])[0]
        probs1 = clf1.predict_proba(X1[orig_i : orig_i + 1])[0]
        c1_idx = list(clf1.classes_).index(pred_sp)
        conf1 = probs1[c1_idx] * 100.0

        exp_l1 = shap.Explanation(
            values=sv1_te[te_pos, :, c1_idx],
            base_values=base1_te[te_pos, c1_idx],
            data=X1[orig_i],
            feature_names=l1_snps,
        )
        wf1_path = os.path.join(fig_dir, f"waterfall_{sid}_{target_pop}_layer1.png")
        plt.figure(figsize=(9, 5.5))
        shap.plots.waterfall(exp_l1, max_display=10, show=False)
        plt.title(f"Layer 1 (LinearSHAP): Donor {sid} [{target_pop}] -> {pred_sp} ({conf1:.1f}%)", fontsize=11, weight="bold")
        plt.tight_layout()
        plt.savefig(wf1_path, dpi=250)
        plt.close()

        t2 = tier2_data[pred_sp]
        row2 = t2["iid_to_row"][sid]
        x2 = t2["X_full"][row2 : row2 + 1]
        clf2 = l2_models[pred_sp]
        pred_sub = clf2.predict(x2)[0]
        probs2 = clf2.predict_proba(x2)[0]
        c2_idx = list(clf2.classes_).index(pred_sub)
        conf2 = probs2[c2_idx] * 100.0

        sv2_one, base2_one = compute_shap_explanation(l2_explainers[pred_sp], x2)
        exp_l2 = shap.Explanation(
            values=sv2_one[0, :, c2_idx],
            base_values=base2_one[0, c2_idx],
            data=x2[0],
            feature_names=t2["snps"],
        )
        wf2_path = os.path.join(fig_dir, f"waterfall_{sid}_{target_pop}_layer2.png")
        plt.figure(figsize=(9, 5.5))
        shap.plots.waterfall(exp_l2, max_display=10, show=False)
        plt.title(f"Layer 2 {pred_sp} ({clf_map[pred_sp]}): Donor {sid} -> {pred_sub} ({conf2:.1f}%)", fontsize=11, weight="bold")
        plt.tight_layout()
        plt.savefig(wf2_path, dpi=250)
        plt.close()

        top1_snps = [f"{l1_snps[j]}({sv1_te[te_pos, j, c1_idx]:+.3f})" for j in np.argsort(-sv1_te[te_pos, :, c1_idx])[:3]]
        top2_snps = [f"{t2['snps'][j]}({sv2_one[0, j, c2_idx]:+.3f})" for j in np.argsort(-sv2_one[0, :, c2_idx])[:3]]
        case_records.append({
            "Sample_ID": sid,
            "True_Superpop": true_sp,
            "True_Subpop": target_pop,
            "Pred_Superpop": pred_sp,
            "L1_Conf_Pct": round(conf1, 2),
            "L1_Top3_Markers": "; ".join(top1_snps),
            "Pred_Subpop": pred_sub,
            "L2_Conf_Pct": round(conf2, 2),
            "L2_Top3_Markers": "; ".join(top2_snps),
            "WF_Layer1": wf1_path,
            "WF_Layer2": wf2_path,
        })

    case_csv = f"results/tables/nested_{tag}_xai_case_studies.csv"
    pd.DataFrame(case_records).to_csv(case_csv, index=False)
    print(f"\n[+] Saved XAI case studies to {case_csv} and figures to {fig_dir}/")

    # Fit Final 100% Production Models + LinearSHAP Explainers & Persist Bundle
    prod_clf1 = build_classifier("LR_C1.0")
    prod_clf1.fit(X1, y_super)
    prod_exp1 = shap.LinearExplainer(prod_clf1, X1)

    prod_l2 = {}
    for sp in SUPERPOPS:
        t2 = tier2_data[sp]
        c2 = build_classifier(clf_map[sp])
        c2.fit(t2["X_full"], t2["y_full"])
        e2 = shap.LinearExplainer(c2, t2["X_full"])
        prod_l2[sp] = {
            "model": c2,
            "model_name": clf_map[sp],
            "explainer": e2,
            "explainer_type": "LinearSHAP",
            "snps": t2["snps"],
            "pops": t2["pops"],
        }

    bundle = {
        "layer1": {
            "model": prod_clf1,
            "model_name": "LR_C1.0",
            "explainer": prod_exp1,
            "explainer_type": "LinearSHAP",
            "snps": l1_snps,
            "cols": l1_cols,
        },
        "layer2": prod_l2,
        "panel_config": {sp: len(tier2_data[sp]["snps"]) for sp in SUPERPOPS},
        "source_manifest": args.manifest,
    }

    bundle_path = f"models/bga_nested_{tag}_pipeline.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    print(f"[+] Saved production bundle to {bundle_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
