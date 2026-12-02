#!/usr/bin/env python3
"""
train_full_hierarchical_xai_pipeline.py

Full 2-Layer Hierarchical Biogeographical Ancestry (BGA) + Dual-Layer XAI Pipeline:
  - Layer 1: Continental Superpopulation Classification (5 classes: AFR, AMR, EAS, EUR, SAS)
             using feature-selected Top-50 SNPs (RFE from Combined-170), NOT raw 168 SNPs.
  - Layer 2: Intra-Continental Subpopulation Classification (26 classes total)
             compares two 500-SNP Tier-2 configurations:
               * Config A (Recommended_500): AMR=50, EAS=100, SAS=100, EUR=100, AFR=150 (Hard-Pair Boosted)
               * Config B (Uniform_Master500): 100 SNPs per continent (AMR=100, EAS=100, SAS=100, EUR=100, AFR=100)
  - Model + Explainer Selection per Layer/Region:
      Tests Tree-based (XGBoost, Random Forest) vs Linear (Logistic Regression, Linear SVM).
      Uses TreeSHAP (shap.TreeExplainer) where Tree accuracy is competitive (within 2.0% of best Linear),
      otherwise switches to LinearSHAP (shap.LinearExplainer) on Logistic Regression to preserve accuracy.
  - End-to-End 26-Class 5-Fold Stratified Cross-Validation & Holdout Dual-Layer Waterfall/Beeswarm XAI.
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import xgboost as xgb

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, recall_score

from bga_pipeline_models import LabelEncodedXGB

warnings.filterwarnings("ignore")

SUPERPOPS = ["AFR", "AMR", "EAS", "EUR", "SAS"]
LAYER1_K = 50
TREE_GAP_THRESHOLD = 2.0  # Max acceptable accuracy drop (%) to prefer Tree + TreeSHAP over Linear + LinearSHAP

os.makedirs("results/tables", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)
os.makedirs("models", exist_ok=True)


def get_model_builders():
    """Return consistent factory callables for Tree and Linear classifiers."""
    return {
        "XGBoost": lambda: LabelEncodedXGB(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            random_state=42,
            eval_metric="mlogloss",
            n_jobs=4,
        ),
        "Random_Forest": lambda: RandomForestClassifier(
            n_estimators=150, max_depth=12, random_state=42, n_jobs=4
        ),
        "Logistic_Regression": lambda: LogisticRegression(
            C=1.0, max_iter=1000, random_state=42
        ),
        "Linear_SVM": lambda: LinearSVC(
            C=0.2, random_state=42, max_iter=2000
        ),
    }


def load_aligned_layer1_data():
    """Load Layer-1 master matrix restricted to Top-50 RFE-selected SNPs and aligned 2,490 samples."""
    df_master = pd.read_csv("data/processed/master_genotype_matrix.csv")
    with open("results/tables/snp_rankings_by_algorithm.json") as f:
        rankings = json.load(f)

    l1_snps = rankings["RFE (Recursive Elimination)"][:LAYER1_K]
    l1_cols = [f"{snp}_add" for snp in l1_snps]

    # Collect valid sample IDs present across all 5 Tier-2 datasets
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


def extract_afr_boosted150_snps():
    """Extract and export the 150-SNP AFR Hard-Pair Boosted (M_base=30, lambda=2, SVM-RFE) panel."""
    data = np.load("data/processed/afr_tier2/afr_unlinked_matrix.npz", allow_pickle=True)
    X, y, snp_cols = data["X"], data["y"], data["snp_cols"]
    pops = sorted(list(np.unique(y)))
    bim = pd.read_csv(
        "data/processed/afr_tier2/afr_clean.bim",
        sep=r"\s+",
        header=None,
        names=["CHR", "SNP", "CM", "BP", "A1", "A2"],
    )

    freqs = {p: np.mean(X[y == p, :], axis=0) / 2.0 for p in pops}
    pairs = [(pops[i], pops[j]) for i in range(len(pops)) for j in range(i + 1, len(pops))]

    pairwise_fst = {}
    for p1, p2 in pairs:
        f1, f2 = freqs[p1], freqs[p2]
        p_bar = (f1 + f2) / 2.0
        denom = 4.0 * p_bar * (1.0 - p_bar)
        valid = denom > 1e-5
        fst = np.zeros_like(f1)
        fst[valid] = ((f1[valid] - f2[valid]) ** 2) / denom[valid]
        pairwise_fst[f"{p1}_vs_{p2}"] = fst

    global_p_bar = np.mean([freqs[p] for p in pops], axis=0)
    global_var = np.mean([(freqs[p] - global_p_bar) ** 2 for p in pops], axis=0)
    global_fst = global_var / (global_p_bar * (1.0 - global_p_bar) + 1e-6)

    pair_ranked = {p: np.argsort(-fst) for p, fst in pairwise_fst.items()}
    global_ranked = np.argsort(-global_fst)
    hard_pairs = {"ESN_vs_YRI", "ACB_vs_YRI", "GWD_vs_MSL", "ACB_vs_ESN", "ACB_vs_ASW"}

    m_base, lam = 30, 2
    cand_set = set()
    for p_name, r in pair_ranked.items():
        cand_set.update(r[: (m_base * lam if p_name in hard_pairs else m_base)])
    cand_set.update(global_ranked[:m_base])
    cand_list = sorted(list(cand_set))

    svc_base = LinearSVC(C=0.1, random_state=42, max_iter=1000)
    rfe = RFE(estimator=svc_base, n_features_to_select=20, step=max(10, len(cand_list) // 25))
    rfe.fit(X[:, cand_list], y)
    rfe_ranking = np.argsort(rfe.ranking_)
    top150_global_idx = [cand_list[i] for i in rfe_ranking[:150]]

    df_out = pd.DataFrame({
        "Rank": np.arange(1, 151),
        "SNP": bim.iloc[top150_global_idx]["SNP"].values,
        "CHR": bim.iloc[top150_global_idx]["CHR"].values,
        "BP": bim.iloc[top150_global_idx]["BP"].values,
        "A1": bim.iloc[top150_global_idx]["A1"].values,
        "A2": bim.iloc[top150_global_idx]["A2"].values,
        "Global_Fst": np.round(global_fst[top150_global_idx], 5),
    })
    out_csv = "results/tables/tier2_afr_boosted150_panel_snps.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"[+] Exported AFR Boosted-150 panel ({len(df_out)} SNPs) to {out_csv}")
    return df_out["SNP"].tolist()


def load_tier2_data_for_panels(panel_sizes, afr_boosted_snps):
    """
    Load Tier-2 genotype submatrices aligned by sample_id for each superpopulation.
    panel_sizes: dict mapping superpopulation -> k SNPs.
    """
    tier2_datasets = {}
    for sp in SUPERPOPS:
        sp_lower = sp.lower()
        npz_path = (
            "data/processed/eas_tier2/eas_60k_matrix.npz"
            if sp == "EAS"
            else f"data/processed/{sp_lower}_tier2/{sp_lower}_unlinked_matrix.npz"
        )
        d = np.load(npz_path, allow_pickle=True)
        X_raw, y_raw, snp_cols, iids = d["X"], d["y"], d["snp_cols"], d["iids"]

        k = panel_sizes[sp]
        if sp == "AFR" and k == 150:
            target_snps = afr_boosted_snps[:150]
        else:
            df_opt = pd.read_csv(f"results/tables/tier2_{sp_lower}_optimal_panel_snps.csv")
            target_snps = df_opt["SNP"].tolist()[:k]

        clean_col_map = {col.split("_")[0]: idx for idx, col in enumerate(snp_cols)}
        col_indices = [clean_col_map[s] for s in target_snps]

        X_sel = X_raw[:, col_indices].astype(np.float32)
        iid_to_row = {iid: idx for idx, iid in enumerate(iids)}

        tier2_datasets[sp] = {
            "X_full": X_sel,
            "y_full": y_raw,
            "iids": iids,
            "iid_to_row": iid_to_row,
            "snps": target_snps,
            "pops": sorted(list(np.unique(y_raw))),
        }
    return tier2_datasets


def benchmark_cv_models(X, y, layer_label, cv):
    """Evaluate all 4 classifiers under 5-fold CV and decide TreeSHAP vs LinearSHAP."""
    builders = get_model_builders()
    rows = []
    for clf_name, builder in builders.items():
        accs, f1s, baccs = [], [], []
        for tr, te in cv.split(X, y):
            clf = builder()
            clf.fit(X[tr], y[tr])
            preds = clf.predict(X[te])
            accs.append(accuracy_score(y[te], preds))
            f1s.append(f1_score(y[te], preds, average="macro"))
            baccs.append(balanced_accuracy_score(y[te], preds))
        rows.append({
            "Layer": layer_label,
            "n_Samples": len(y),
            "n_SNPs": X.shape[1],
            "Classifier": clf_name,
            "Model_Family": "Tree" if clf_name in ("XGBoost", "Random_Forest") else "Linear",
            "Accuracy_Mean": np.mean(accs) * 100.0,
            "Accuracy_Std": np.std(accs) * 100.0,
            "Macro_F1_Mean": np.mean(f1s) * 100.0,
            "Balanced_Acc_Mean": np.mean(baccs) * 100.0,
        })

    df_sub = pd.DataFrame(rows)
    best_tree = df_sub[df_sub["Model_Family"] == "Tree"].sort_values("Accuracy_Mean", ascending=False).iloc[0]
    best_lin = df_sub[df_sub["Model_Family"] == "Linear"].sort_values("Accuracy_Mean", ascending=False).iloc[0]
    gap = best_lin["Accuracy_Mean"] - best_tree["Accuracy_Mean"]

    if gap <= TREE_GAP_THRESHOLD:
        chosen_clf = best_tree["Classifier"]
        chosen_explainer = "TreeSHAP (TreeExplainer)"
    else:
        # Use Logistic Regression for LinearSHAP so calibrated probabilities & log-odds align cleanly
        chosen_clf = "Logistic_Regression"
        chosen_explainer = "LinearSHAP (LinearExplainer)"

    df_sub["Selected_For_Adaptive"] = df_sub["Classifier"] == chosen_clf
    df_sub["Assigned_Explainer"] = np.where(df_sub["Selected_For_Adaptive"], chosen_explainer, "")
    return df_sub, chosen_clf, best_tree["Classifier"], chosen_explainer, gap


def run_end_to_end_cv(df_aligned, l1_cols, tier2_data, l1_clf_name, l2_clf_map, cv, config_name, mode_name):
    """
    Evaluate sequential Layer 1 -> Layer 2 end-to-end 26-class prediction across 5 stratified folds.
    Any sample misclassified by Layer 1 is counted as an error at Layer 2 (disjoint label sets).
    """
    X1 = df_aligned[l1_cols].values.astype(np.float32)
    y_super = df_aligned["super_population"].values
    y_sub = df_aligned["population"].values
    sample_ids = df_aligned["sample_id"].values
    all_pops = sorted(list(np.unique(y_sub)))
    builders = get_model_builders()

    l1_accs, e2e_accs, e2e_f1s, e2e_baccs = [], [], [], []
    all_true_sub, all_pred_sub = [], []

    for tr_idx, te_idx in cv.split(X1, y_sub):
        # 1. Fit Layer 1
        clf1 = builders[l1_clf_name]()
        clf1.fit(X1[tr_idx], y_super[tr_idx])
        pred_super_te = clf1.predict(X1[te_idx])
        l1_accs.append(accuracy_score(y_super[te_idx], pred_super_te))

        # 2. Fit all 5 Layer 2 regional specialists strictly on train-fold samples
        train_iids_set = set(sample_ids[tr_idx])
        l2_models = {}
        for sp in SUPERPOPS:
            t2 = tier2_data[sp]
            sp_tr_rows = [i for i, iid in enumerate(t2["iids"]) if iid in train_iids_set]
            clf2 = builders[l2_clf_map[sp]]()
            clf2.fit(t2["X_full"][sp_tr_rows], t2["y_full"][sp_tr_rows])
            l2_models[sp] = clf2

        # 3. Route test-fold samples sequentially
        fold_preds_sub = []
        for idx in te_idx:
            sid = sample_ids[idx]
            true_sp = y_super[idx]
            pred_sp = pred_super_te[len(fold_preds_sub)]

            if pred_sp != true_sp:
                # Layer-1 routing error: assign fallback subpopulation from wrong continent -> guaranteed 26-class miss
                fold_preds_sub.append(f"MISROUTED_{pred_sp}")
            else:
                t2 = tier2_data[pred_sp]
                row_i = t2["iid_to_row"][sid]
                x2 = t2["X_full"][row_i : row_i + 1]
                fold_preds_sub.append(l2_models[pred_sp].predict(x2)[0])

        fold_preds_sub = np.array(fold_preds_sub)
        e2e_accs.append(accuracy_score(y_sub[te_idx], fold_preds_sub))
        e2e_f1s.append(f1_score(y_sub[te_idx], fold_preds_sub, labels=all_pops, average="macro", zero_division=0))
        e2e_baccs.append(balanced_accuracy_score(y_sub[te_idx], fold_preds_sub))
        all_true_sub.extend(y_sub[te_idx])
        all_pred_sub.extend(fold_preds_sub)

    per_pop_recall = recall_score(all_true_sub, all_pred_sub, labels=all_pops, average=None, zero_division=0)
    summary = {
        "Config": config_name,
        "Pipeline_Mode": mode_name,
        "Total_L1_SNPs": len(l1_cols),
        "Total_L2_SNPs": sum(len(tier2_data[sp]["snps"]) for sp in SUPERPOPS),
        "Layer1_Routing_Acc": np.mean(l1_accs) * 100.0,
        "End2End_26Class_Acc": np.mean(e2e_accs) * 100.0,
        "End2End_26Class_Std": np.std(e2e_accs) * 100.0,
        "End2End_Macro_F1": np.mean(e2e_f1s) * 100.0,
        "End2End_Balanced_Acc": np.mean(e2e_baccs) * 100.0,
    }
    recall_rows = [
        {"Config": config_name, "Pipeline_Mode": mode_name, "Subpopulation": p, "Recall_Pct": r * 100.0}
        for p, r in zip(all_pops, per_pop_recall)
    ]
    return summary, recall_rows


def create_explainer(model, X_background):
    """Instantiate exact TreeExplainer or LinearExplainer matching the trained classifier."""
    if isinstance(model, LabelEncodedXGB):
        return shap.TreeExplainer(model.model), "TreeSHAP"
    if isinstance(model, RandomForestClassifier):
        return shap.TreeExplainer(model), "TreeSHAP"
    return shap.LinearExplainer(model, X_background), "LinearSHAP"


def compute_shap_explanation(explainer, X_eval, X_bg=None):
    """Return consistent (n_samples, n_features, n_classes) SHAP array and base_values."""
    exp = explainer(X_eval)
    vals = exp.values
    bases = exp.base_values
    if vals.ndim == 2:
        vals = vals[:, :, np.newaxis]
    if np.ndim(bases) == 1:
        bases = np.tile(bases[:, np.newaxis], (1, vals.shape[2]))
    return vals, bases


def build_and_save_xai_artifacts(df_aligned, l1_snps, l1_cols, tier2_data, l1_clf_name, l2_clf_map):
    """
    1. Fit on 80/20 stratified holdout split to generate clean out-of-sample Beeswarm & Dual-Layer Waterfalls.
    2. Fit final full-data pipeline + explainers and persist to models/bga_full_pipeline.joblib.
    """
    builders = get_model_builders()
    X1 = df_aligned[l1_cols].values.astype(np.float32)
    y_super = df_aligned["super_population"].values
    y_sub = df_aligned["population"].values
    sample_ids = df_aligned["sample_id"].values

    tr_idx, te_idx = train_test_split(
        np.arange(len(df_aligned)), test_size=0.2, random_state=42, stratify=y_sub
    )
    train_iids_set = set(sample_ids[tr_idx])

    # Fit Layer 1 on 80% train
    clf1 = builders[l1_clf_name]()
    clf1.fit(X1[tr_idx], y_super[tr_idx])
    exp1, exp1_type = create_explainer(clf1, X1[tr_idx])
    sv1_te, base1_te = compute_shap_explanation(exp1, X1[te_idx])

    # Save Layer 1 Beeswarm plots (showing 1 representative continent + AFR + EAS)
    for c_idx, c_name in enumerate(clf1.classes_):
        plt.figure(figsize=(10, 6))
        exp_obj = shap.Explanation(
            values=sv1_te[:, :, c_idx],
            base_values=base1_te[:, c_idx],
            data=X1[te_idx],
            feature_names=l1_snps,
        )
        shap.plots.beeswarm(exp_obj, max_display=12, show=False)
        plt.title(f"Layer 1 ({exp1_type} - {l1_clf_name}): Evidence Driving {c_name}", fontsize=12, weight="bold")
        plt.tight_layout()
        plt.savefig(f"results/figures/pipeline_layer1_beeswarm_{c_name}.png", dpi=250)
        plt.close()

    # Fit all 5 Layer 2 models & explainers on 80% train
    l2_models, l2_explainers, l2_exp_types = {}, {}, {}
    target_beeswarm_pop = {"AFR": "ESN", "EAS": "KHV", "EUR": "GBR", "AMR": "PEL", "SAS": "GIH"}

    for sp in SUPERPOPS:
        t2 = tier2_data[sp]
        sp_tr = [i for i, iid in enumerate(t2["iids"]) if iid in train_iids_set]
        sp_te = [i for i, iid in enumerate(t2["iids"]) if iid not in train_iids_set]
        clf2 = builders[l2_clf_map[sp]]()
        clf2.fit(t2["X_full"][sp_tr], t2["y_full"][sp_tr])
        exp2, exp2_type = create_explainer(clf2, t2["X_full"][sp_tr])
        l2_models[sp] = clf2
        l2_explainers[sp] = exp2
        l2_exp_types[sp] = exp2_type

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
        plt.title(f"Layer 2 {sp} ({exp2_type} - {l2_clf_map[sp]}): Driving {t_pop}", fontsize=12, weight="bold")
        plt.tight_layout()
        plt.savefig(f"results/figures/pipeline_layer2_beeswarm_{sp}_{t_pop}.png", dpi=250)
        plt.close()

    # Dual-Layer Case Study Waterfalls on 6 representative test donors (incl. ESN & YRI in AFR)
    target_donors = ["KHV", "ESN", "YRI", "GBR", "PEL", "GIH"]
    case_records = []
    te_pos_map = {orig_i: pos for pos, orig_i in enumerate(te_idx)}

    for target_pop in target_donors:
        matches = [orig_i for orig_i in te_idx if y_sub[orig_i] == target_pop]
        if not matches:
            continue
        orig_i = matches[0]
        te_pos = te_pos_map[orig_i]
        sid = sample_ids[orig_i]
        true_sp = y_super[orig_i]

        # Layer 1 prediction & Waterfall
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
        plt.figure(figsize=(9, 5.5))
        shap.plots.waterfall(exp_l1, max_display=10, show=False)
        plt.title(f"Layer 1 ({exp1_type}): Donor {sid} [{target_pop}] -> {pred_sp} ({conf1:.1f}%)", fontsize=11, weight="bold")
        plt.tight_layout()
        wf1_path = f"results/figures/pipeline_waterfall_{sid}_{target_pop}_layer1.png"
        plt.savefig(wf1_path, dpi=250)
        plt.close()

        # Layer 2 prediction & Waterfall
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
        plt.figure(figsize=(9, 5.5))
        shap.plots.waterfall(exp_l2, max_display=10, show=False)
        plt.title(f"Layer 2 {pred_sp} ({l2_exp_types[pred_sp]}): Donor {sid} -> {pred_sub} ({conf2:.1f}%)", fontsize=11, weight="bold")
        plt.tight_layout()
        wf2_path = f"results/figures/pipeline_waterfall_{sid}_{target_pop}_layer2.png"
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
            "L1_Explainer": exp1_type,
            "L1_Top3_Markers": "; ".join(top1_snps),
            "Pred_Subpop": pred_sub,
            "L2_Conf_Pct": round(conf2, 2),
            "L2_Explainer": l2_exp_types[pred_sp],
            "L2_Top3_Markers": "; ".join(top2_snps),
            "WF_Layer1": wf1_path,
            "WF_Layer2": wf2_path,
        })

    pd.DataFrame(case_records).to_csv("results/tables/full_pipeline_xai_case_studies.csv", index=False)

    # Fit final 100% production pipeline + explainers and save to joblib
    prod_clf1 = builders[l1_clf_name]()
    prod_clf1.fit(X1, y_super)
    prod_exp1, prod_exp1_type = create_explainer(prod_clf1, X1)

    prod_l2 = {}
    for sp in SUPERPOPS:
        t2 = tier2_data[sp]
        c2 = builders[l2_clf_map[sp]]()
        c2.fit(t2["X_full"], t2["y_full"])
        e2, e2_type = create_explainer(c2, t2["X_full"])
        prod_l2[sp] = {
            "model": c2,
            "model_name": l2_clf_map[sp],
            "explainer": e2,
            "explainer_type": e2_type,
            "snps": t2["snps"],
            "pops": t2["pops"],
        }

    bundle = {
        "layer1": {
            "model": prod_clf1,
            "model_name": l1_clf_name,
            "explainer": prod_exp1,
            "explainer_type": prod_exp1_type,
            "snps": l1_snps,
            "cols": l1_cols,
        },
        "layer2": prod_l2,
        "panel_config": {sp: len(tier2_data[sp]["snps"]) for sp in SUPERPOPS},
    }
    joblib.dump(bundle, "models/bga_full_pipeline.joblib", compress=3)
    print("[+] Saved production 2-layer pipeline bundle to models/bga_full_pipeline.joblib")


def plot_summary_comparison(df_models, df_e2e):
    """Create 2-panel summary visualization of Tree vs Linear and Config A vs Config B."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel 1: Recommended_500 Tree (XGBoost) vs Linear (Logistic_Regression) across Layer 1 & Layer 2
    sub_m = df_models[
        (df_models["Config"] == "Recommended_500")
        & (df_models["Classifier"].isin(["XGBoost", "Random_Forest", "Logistic_Regression", "Linear_SVM"]))
    ].copy()
    order = ["Layer1_50SNPs", "Layer2_AMR_50", "Layer2_EAS_100", "Layer2_SAS_100", "Layer2_EUR_100", "Layer2_AFR_150"]
    sns.barplot(data=sub_m, x="Layer", y="Accuracy_Mean", hue="Classifier", order=order, ax=axes[0], palette="Set2")
    axes[0].set_title("Tree vs Linear Accuracy per Layer (Recommended 500)", fontsize=11, weight="bold")
    axes[0].set_ylabel("5-Fold CV Accuracy (%)")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].set_ylim(55, 102)
    axes[0].legend(title="Classifier", loc="lower left", fontsize=8)

    # Panel 2: End-to-End 26-Class Accuracy (Config A vs Config B, All-Tree vs Adaptive vs All-Linear)
    sns.barplot(data=df_e2e, x="Config", y="End2End_26Class_Acc", hue="Pipeline_Mode", ax=axes[1], palette="Paired")
    axes[1].set_title("End-to-End 26-Class Accuracy (Layer 1 -> Layer 2)", fontsize=11, weight="bold")
    axes[1].set_ylabel("End-to-End 26-Class 5-Fold CV Accuracy (%)")
    axes[1].set_xlabel("Tier-2 Panel Configuration (Total = 500 SNPs each)")
    axes[1].set_ylim(60, 112)
    axes[1].legend(title="Pipeline Mode", loc="upper right", fontsize=8)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.2f%%", fontsize=8, padding=2)

    plt.tight_layout()
    out_fig = "results/figures/full_pipeline_comparison.png"
    plt.savefig(out_fig, dpi=250)
    plt.close()
    print(f"[+] Saved summary comparison plot to {out_fig}")


def main():
    t0 = time.time()
    print("=" * 80)
    print("FULL 2-LAYER HIERARCHICAL BGA + DUAL-LAYER XAI PIPELINE")
    print("=" * 80)

    df_aligned, l1_snps, l1_cols = load_aligned_layer1_data()
    print(f"Loaded {len(df_aligned)} aligned samples | Layer-1 selected SNPs: {len(l1_snps)} (RFE)")

    afr_boosted_snps = extract_afr_boosted150_snps()

    configs = {
        "Recommended_500": {"AMR": 50, "EAS": 100, "SAS": 100, "EUR": 100, "AFR": 150},
        "Uniform_Master500": {"AMR": 100, "EAS": 100, "SAS": 100, "EUR": 100, "AFR": 100},
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X1 = df_aligned[l1_cols].values.astype(np.float32)
    y_super = df_aligned["super_population"].values

    # 1. Benchmark Layer 1 (Top 50 RFE SNPs)
    print("\n--- Benchmarking Layer 1 (5 Continents, 50 SNPs) ---")
    df_l1, l1_adaptive_clf, l1_tree_clf, l1_exp_name, l1_gap = benchmark_cv_models(X1, y_super, "Layer1_50SNPs", cv)
    print(df_l1[["Classifier", "Accuracy_Mean", "Macro_F1_Mean"]].to_string(index=False))
    print(f"-> Layer 1 Gap (Linear - Best Tree) = {l1_gap:+.2f}% | Adaptive Choice: {l1_adaptive_clf} + {l1_exp_name}")

    all_model_rows = []
    e2e_summaries = []
    all_recall_rows = []
    config_selections = {}

    for cfg_name, sizes in configs.items():
        print(f"\n==================== {cfg_name}: {sizes} ====================")
        tier2_data = load_tier2_data_for_panels(sizes, afr_boosted_snps)

        l1_copy = df_l1.copy()
        l1_copy["Config"] = cfg_name
        all_model_rows.append(l1_copy)

        adaptive_l2_map, tree_l2_map = {}, {}
        for sp in SUPERPOPS:
            t2 = tier2_data[sp]
            df_sp, adap_clf, tree_clf, exp_name, gap = benchmark_cv_models(
                t2["X_full"], t2["y_full"], f"Layer2_{sp}_{sizes[sp]}", cv
            )
            df_sp["Config"] = cfg_name
            all_model_rows.append(df_sp)
            adaptive_l2_map[sp] = adap_clf
            tree_l2_map[sp] = tree_clf
            best_lin = df_sp[df_sp["Model_Family"] == "Linear"]["Accuracy_Mean"].max()
            best_tr = df_sp[df_sp["Model_Family"] == "Tree"]["Accuracy_Mean"].max()
            print(f"  {sp} ({sizes[sp]:3d} SNPs): Best Linear={best_lin:.2f}% | Best Tree={best_tr:.2f}% ({tree_clf}) | Gap={gap:+.2f}% -> {adap_clf} [{exp_name}]")

        config_selections[cfg_name] = (tier2_data, adaptive_l2_map, tree_l2_map)

        # End-to-End Evaluation: All-Tree vs Adaptive (TreeSHAP L1 + LinearSHAP L2) vs All-Linear (LinearSHAP everywhere)
        all_linear_l2_map = {sp: "Logistic_Regression" for sp in SUPERPOPS}
        for mode_label, c1, c2_map in [
            ("All_Tree (TreeSHAP everywhere)", l1_tree_clf, tree_l2_map),
            ("Adaptive_Hybrid (TreeSHAP L1 + LinearSHAP L2)", l1_adaptive_clf, adaptive_l2_map),
            ("All_Linear (LinearSHAP everywhere)", "Logistic_Regression", all_linear_l2_map),
        ]:
            summ, rec_rows = run_end_to_end_cv(
                df_aligned, l1_cols, tier2_data, c1, c2_map, cv, cfg_name, mode_label
            )
            e2e_summaries.append(summ)
            all_recall_rows.extend(rec_rows)
            print(f"  [E2E {mode_label}] L1 Routing={summ['Layer1_Routing_Acc']:.2f}% | 26-Class Acc={summ['End2End_26Class_Acc']:.2f}% | Macro F1={summ['End2End_Macro_F1']:.2f}%")

    df_models_all = pd.concat(all_model_rows, ignore_index=True)
    df_e2e = pd.DataFrame(e2e_summaries)
    df_recalls = pd.DataFrame(all_recall_rows)

    df_models_all.to_csv("results/tables/full_pipeline_model_comparison.csv", index=False)
    df_e2e.to_csv("results/tables/full_pipeline_end2end_comparison.csv", index=False)
    df_recalls.to_csv("results/tables/full_pipeline_per_population_recall.csv", index=False)

    plot_summary_comparison(df_models_all, df_e2e)

    # Pick overall winning End-to-End configuration & mode (All_Linear + LinearSHAP everywhere) for production bundle + XAI
    best_cfg_row = df_e2e.sort_values("End2End_26Class_Acc", ascending=False).iloc[0]
    best_cfg_name = best_cfg_row["Config"]
    print(f"\n[+] Winning End-to-End Configuration: {best_cfg_name} | {best_cfg_row['Pipeline_Mode']} ({best_cfg_row['End2End_26Class_Acc']:.2f}% 26-Class Acc)")

    best_tier2_data, _, _ = config_selections[best_cfg_name]
    best_l2_linear_map = {sp: "Logistic_Regression" for sp in SUPERPOPS}
    build_and_save_xai_artifacts(df_aligned, l1_snps, l1_cols, best_tier2_data, "Logistic_Regression", best_l2_linear_map)

    print(f"\n[+] Pipeline training & Dual-Layer XAI completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
