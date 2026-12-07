#!/usr/bin/env python3
"""
train_nested_xai_pipeline.py

Trains the 2-Layer Hierarchical BGA + Dual-Layer LinearSHAP Pipeline using the
fixed Tier-2 panels exported by src/export.py (Plan A or Plan B).

Features:
  - Layer 1: Top-50 RFE SNPs (from results/tables/snp_rankings_by_algorithm.json) + LR_C1.0 + LinearSHAP
  - Layer 2: Fixed k-SNP panel per continent from panel_manifest.json + configurable linear model
             (LR_C1.0, LR_C0.1, LR_C0.05, or LDA_Shrinkage — all natively compatible with LinearSHAP & predict_proba)
  - Exact full-background LinearSHAP (no 100-sample subsampling) via Independent(X_bg, max_samples=len(X_bg))
  - Generates 80/20 holdout Dual-Layer Beeswarm & Waterfall plots + End-to-End 26-class verification
  - Persists final 100%-trained production bundle to models/bga_nested_{tag}_pipeline.joblib
    (directly usable with src/predict_and_explain_sample.py --bundle ...).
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
DEFAULT_CLF_MAP = {
    "AFR": "LDA_Shrinkage",
    "AMR": "LR_C1.0",
    "EAS": "LDA_Shrinkage",
    "EUR": "LDA_Shrinkage",
    "SAS": "LDA_Shrinkage",
}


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
    if clf_name == "LR_C0.05":
        return LogisticRegression(C=0.05, max_iter=1000, random_state=42)
    if clf_name == "LDA_Shrinkage":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    raise ValueError(
        f"Unsupported XAI-compatible classifier: {clf_name}. "
        f"Choose LR_C1.0, LR_C0.1, LR_C0.05, or LDA_Shrinkage."
    )


def build_linear_explainer(model, X_bg):
    """Build LinearExplainer using 100% of background samples (no 100-sample subsampling)."""
    masker = shap.maskers.Independent(X_bg, max_samples=len(X_bg))
    return shap.LinearExplainer(model, masker)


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
    df_master["sample_id"] = df_master["sample_id"].astype(str)
    with open("results/tables/snp_rankings_by_algorithm.json", "r", encoding="utf-8") as f:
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
        valid_iids.update(str(x) for x in d["iids"].tolist())

    df_aligned = df_master[df_master["sample_id"].isin(valid_iids)].copy()
    df_aligned = df_aligned.sort_values("sample_id").reset_index(drop=True)
    return df_aligned, l1_snps, l1_cols


def load_tier2_from_manifest(manifest):
    missing_sps = [sp for sp in SUPERPOPS if sp not in manifest.get("continents", {})]
    if missing_sps:
        raise KeyError(
            f"Manifest is missing superpopulations: {missing_sps}. "
            f"Export all 5 continents before running train_nested_xai_pipeline.py."
        )

    tier2_datasets = {}
    for sp in SUPERPOPS:
        sp_lower = sp.lower()
        info = manifest["continents"][sp]
        panel_df = pd.read_csv(info["panel_csv"])
        selected_snps = [str(s) for s in panel_df["SNP"].tolist()]

        npz_path = (
            "data/processed/eas_tier2/eas_60k_matrix.npz"
            if sp == "EAS"
            else f"data/processed/{sp_lower}_tier2/{sp_lower}_unlinked_matrix.npz"
        )
        d = np.load(npz_path, allow_pickle=True)
        clean_col_map = {str(col).split("_")[0]: idx for idx, col in enumerate(d["snp_cols"])}
        col_indices = [clean_col_map[s] for s in selected_snps if s in clean_col_map]
        kept_snps = [s for s in selected_snps if s in clean_col_map]
        if len(kept_snps) != len(selected_snps):
            print(
                f"  [!] [{sp}] {len(selected_snps) - len(kept_snps)} panel SNPs not found in {npz_path}",
                flush=True,
            )

        X_sub = d["X"][:, col_indices].astype(np.float32)
        y_sub = d["y"].astype(str)
        iids = np.array([str(x) for x in d["iids"].tolist()])

        tier2_datasets[sp] = {
            "X_full": X_sub,
            "y_full": y_sub,
            "iids": iids,
            "iid_to_row": {iid: r for r, iid in enumerate(iids)},
            "snps": kept_snps,
            "pops": sorted(list(np.unique(y_sub))),
        }
    return tier2_datasets


def main():
    parser = argparse.ArgumentParser(description="Train 2-Layer BGA + LinearSHAP XAI pipeline from exported panels.")
    parser.add_argument("--manifest", type=str, required=True, help="Path to panel_manifest.json from src/export.py")
    parser.add_argument(
        "--clf-map",
        type=str,
        default="",
        help="Comma-separated SP:Classifier (LR_C1.0, LR_C0.1, LR_C0.05, LDA_Shrinkage)",
    )
    parser.add_argument("--tag", type=str, default="", help="Optional output tag (defaults to manifest mode, e.g. plan_b)")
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
    print("Note: 80/20 holdout below is for XAI plots & pipeline verification only.")
    print("      Report leak-free generalization metrics from Nested CV benchmark CSVs.")
    print("=" * 80)

    df_aligned, l1_snps, l1_cols = load_aligned_layer1_data()
    tier2_data = load_tier2_from_manifest(manifest)

    X1 = df_aligned[l1_cols].values.astype(np.float32)
    y_super = df_aligned["super_population"].astype(str).values
    y_sub = df_aligned["population"].astype(str).values
    sample_ids = df_aligned["sample_id"].astype(str).values

    # 80/20 Holdout Split for XAI Plots & Sanity Verification
    tr_idx, te_idx = train_test_split(
        np.arange(len(df_aligned)), test_size=0.2, random_state=42, stratify=y_sub
    )
    train_iids_set = set(sample_ids[tr_idx].tolist())

    clf1 = build_classifier("LR_C1.0")
    clf1.fit(X1[tr_idx], y_super[tr_idx])
    exp1 = build_linear_explainer(clf1, X1[tr_idx])
    sv1_te, base1_te = compute_shap_explanation(exp1, X1[te_idx])

    l1_pred_te = clf1.predict(X1[te_idx])
    l1_acc = accuracy_score(y_super[te_idx], l1_pred_te) * 100.0
    l1_f1 = f1_score(y_super[te_idx], l1_pred_te, average="macro") * 100.0
    l1_bacc = balanced_accuracy_score(y_super[te_idx], l1_pred_te) * 100.0
    print(f"[Layer 1 Holdout] 5-Continent Acc = {l1_acc:.2f}% | Macro F1 = {l1_f1:.2f}% (50 RFE SNPs)")

    holdout_rows = [{
        "Stage": "Layer1_Superpop",
        "Classifier": "LR_C1.0",
        "k_SNPs": len(l1_snps),
        "N_Test": int(len(te_idx)),
        "Accuracy_Pct": round(l1_acc, 2),
        "Macro_F1_Pct": round(l1_f1, 2),
        "Balanced_Acc_Pct": round(l1_bacc, 2),
    }]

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
        sp_tr = [i for i, iid in enumerate(t2["iids"]) if iid in train_iids_set]
        sp_te = [i for i, iid in enumerate(t2["iids"]) if iid not in train_iids_set]
        clf2 = build_classifier(clf_map[sp])
        clf2.fit(t2["X_full"][sp_tr], t2["y_full"][sp_tr])
        exp2 = build_linear_explainer(clf2, t2["X_full"][sp_tr])
        l2_models[sp] = clf2
        l2_explainers[sp] = exp2

        l2_preds = clf2.predict(t2["X_full"][sp_te])
        l2_acc = accuracy_score(t2["y_full"][sp_te], l2_preds) * 100.0
        l2_f1 = f1_score(t2["y_full"][sp_te], l2_preds, average="macro") * 100.0
        l2_bacc = balanced_accuracy_score(t2["y_full"][sp_te], l2_preds) * 100.0
        print(
            f"  [Layer 2 Holdout - {sp}] {clf_map[sp]} ({len(t2['snps'])} SNPs) "
            f"-> Acc = {l2_acc:.2f}% | Macro F1 = {l2_f1:.2f}%"
        )

        holdout_rows.append({
            "Stage": f"Layer2_{sp}",
            "Classifier": clf_map[sp],
            "k_SNPs": len(t2["snps"]),
            "N_Test": int(len(sp_te)),
            "Accuracy_Pct": round(l2_acc, 2),
            "Macro_F1_Pct": round(l2_f1, 2),
            "Balanced_Acc_Pct": round(l2_bacc, 2),
        })

        sv2_te, base2_te = compute_shap_explanation(exp2, t2["X_full"][sp_te])
        t_pop = target_beeswarm_pop[sp]
        if t_pop not in clf2.classes_:
            t_pop = str(clf2.classes_[0])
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

    # End-to-End 26-Class Holdout Evaluation
    e2e_true = []
    e2e_pred = []
    l1_misroutes = 0
    for pos, orig_i in enumerate(te_idx):
        sid = sample_ids[orig_i]
        true_sub = y_sub[orig_i]
        pred_sp = l1_pred_te[pos]
        t2 = tier2_data[pred_sp]
        e2e_true.append(true_sub)
        if sid in t2["iid_to_row"]:
            r2 = t2["iid_to_row"][sid]
            pred_sub = str(l2_models[pred_sp].predict(t2["X_full"][r2 : r2 + 1])[0])
            e2e_pred.append(pred_sub)
        else:
            l1_misroutes += 1
            e2e_pred.append(f"MISROUTED_{pred_sp}")

    all_26_labels = sorted(list(np.unique(y_sub)))
    e2e_acc = accuracy_score(e2e_true, e2e_pred) * 100.0
    e2e_f1 = f1_score(e2e_true, e2e_pred, labels=all_26_labels, average="macro", zero_division=0) * 100.0
    e2e_bacc = balanced_accuracy_score(e2e_true, e2e_pred) * 100.0
    print(
        f"[End-to-End 26-Class Holdout] Acc = {e2e_acc:.2f}% | Macro F1 = {e2e_f1:.2f}% | "
        f"Balanced Acc = {e2e_bacc:.2f}% (L1 misroutes: {l1_misroutes}/{len(te_idx)})"
    )
    holdout_rows.append({
        "Stage": "EndToEnd_26Class",
        "Classifier": "Hierarchical_L1_L2",
        "k_SNPs": int(len(l1_snps) + sum(len(tier2_data[sp]["snps"]) for sp in SUPERPOPS)),
        "N_Test": int(len(te_idx)),
        "Accuracy_Pct": round(e2e_acc, 2),
        "Macro_F1_Pct": round(e2e_f1, 2),
        "Balanced_Acc_Pct": round(e2e_bacc, 2),
    })

    summary_csv = f"results/tables/nested_{tag}_holdout_summary.csv"
    pd.DataFrame(holdout_rows).to_csv(summary_csv, index=False)
    print(f"[+] Saved holdout summary to {summary_csv}")

    # Dual-Layer Case Study Waterfalls on 6 representative donors
    target_donors = ["KHV", "ESN", "YRI", "GBR", "PEL", "GIH"]
    case_records = []
    te_pos_map = {orig_i: pos for pos, orig_i in enumerate(te_idx)}

    for target_pop in target_donors:
        matches = [orig_i for orig_i in te_idx if y_sub[orig_i] == target_pop]
        if not matches:
            continue
        routed_matches = [
            orig_i for orig_i in matches
            if sample_ids[orig_i] in tier2_data[l1_pred_te[te_pos_map[orig_i]]]["iid_to_row"]
        ]
        orig_i = routed_matches[0] if routed_matches else matches[0]
        te_pos = te_pos_map[orig_i]
        sid = sample_ids[orig_i]
        true_sp = y_super[orig_i]

        pred_sp = l1_pred_te[te_pos]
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

        top1_snps = [
            f"{l1_snps[j]}({sv1_te[te_pos, j, c1_idx]:+.3f})"
            for j in np.argsort(-sv1_te[te_pos, :, c1_idx])[:3]
        ]

        t2 = tier2_data[pred_sp]
        if sid in t2["iid_to_row"]:
            row2 = t2["iid_to_row"][sid]
            x2 = t2["X_full"][row2 : row2 + 1]
            clf2 = l2_models[pred_sp]
            pred_sub = str(clf2.predict(x2)[0])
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

            top2_snps = [
                f"{t2['snps'][j]}({sv2_one[0, j, c2_idx]:+.3f})"
                for j in np.argsort(-sv2_one[0, :, c2_idx])[:3]
            ]
        else:
            print(f"  [!] Donor {sid} [{target_pop}] misrouted at Layer 1 ({true_sp} -> {pred_sp}); skipping Layer 2 waterfall.")
            pred_sub = f"MISROUTED_{pred_sp}"
            conf2 = 0.0
            top2_snps = []
            wf2_path = ""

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

    # Fit Final 100% Production Models + Full-Background LinearSHAP Explainers & Persist Bundle
    prod_clf1 = build_classifier("LR_C1.0")
    prod_clf1.fit(X1, y_super)
    prod_exp1 = build_linear_explainer(prod_clf1, X1)

    prod_l2 = {}
    for sp in SUPERPOPS:
        t2 = tier2_data[sp]
        c2 = build_classifier(clf_map[sp])
        c2.fit(t2["X_full"], t2["y_full"])
        e2 = build_linear_explainer(c2, t2["X_full"])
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
        "clf_map": clf_map,
        "source_manifest": args.manifest,
        "panel_manifest": manifest,
    }

    bundle_path = f"models/bga_nested_{tag}_pipeline.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    print(f"[+] Saved production bundle to {bundle_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()