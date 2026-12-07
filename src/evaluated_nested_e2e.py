#!/usr/bin/env python3
"""
evaluate_nested_e2e_26class.py

Strictly leak-free 5-Fold Stratified Outer Cross-Validation for the full
2-Layer Hierarchical BGA Pipeline (5 Superpopulations -> 26 Sub-populations).

Inside EVERY outer fold (80% train / 20% test, stratified by all 26 populations):
  - Layer 1:
      * --l1-mode nested_rfe (default): selects top-50 SNPs strictly on X1[tr_idx] via LinearSVC-RFE,
        then fits LR_C1.0 on X1[tr_idx]. (100% leak-free end-to-end)
      * --l1-mode fixed: uses the fixed top-50 SNPs from results/tables/snp_rankings_by_algorithm.json,
        and fits LR_C1.0 strictly on X1[tr_idx].
  - Layer 2 (for each continent independently):
      * Runs the exact per-continent feature selection from --config (Pairwise_Fst, L1_Lasso, or SVM_RFE)
        STRICTLY on that continent's samples inside the outer 80% training split.
      * Fits that continent's classifier (--clf-map) strictly on the selected SNPs of the 80% split.
  - End-to-End Evaluation:
      * Routes each unseen 20% outer test donor through Layer 1 -> predicted continent's Layer 2 model.
      * Computes leak-free 5-fold mean ± std Accuracy, Macro F1, Balanced Accuracy, plus per-population
        26-class out-of-fold metrics.

Example usage:
  .venv/bin/python src/evaluate_nested_e2e_26class.py \
      --config configs/final_5continents.json \
      --clf-map AFR:LDA_Shrinkage,AMR:LR_C1.0,EAS:LDA_Shrinkage,EUR:LDA_Shrinkage,SAS:LDA_Shrinkage \
      --tag final_9500
"""

import os
import copy
import json
import time
import argparse
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
)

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

FS_ALIASES = {
    "all_unlinked": "All_Unlinked",
    "pairwise_fst": "Pairwise_Fst",
    "pool12k_pairwise_fst": "Pairwise_Fst",
    "l1_lasso": "L1_Lasso",
    "pool12k_l1_lasso": "L1_Lasso",
    "svm_rfe": "SVM_RFE",
    "pool12k_svm_rfe": "SVM_RFE",
}

DEFAULT_FST_PARAMS = {
    "denom_eps": 1e-5,
    "weight_power": 1.0,
    "top_m": 500,
    "max_weight_ratio": 4.0,
}

DEFAULT_FS_PARAMS = {
    "All_Unlinked": {},
    "Pairwise_Fst": {},
    "L1_Lasso": {
        "solver": "saga",
        "l1_ratio": 1.0,
        "C": 0.8,
        "max_iter": 150,
        "tol": 5e-3,
        "coef_agg": "l1_sum",
    },
    "SVM_RFE": {
        "C": 0.05,
        "max_iter": 1200,
        "dual": True,
        "drop_frac": 0.25,
        "min_step": 100,
        "n_features_to_select": 100,
        "coef_agg": "l2_sq",
    },
}


def normalize_fs_method(name):
    key = str(name).strip().lower()
    if key in FS_ALIASES:
        return FS_ALIASES[key]
    raise ValueError(f"Unsupported FS method: '{name}'")


def parse_pool_size(val):
    if val is None:
        return None
    if isinstance(val, (int, np.integer)):
        return None if int(val) <= 0 else int(val)
    s = str(val).strip().lower()
    if s in ("", "0", "none", "null", "all", "full"):
        return None
    if s.endswith("k"):
        n = int(float(s[:-1]) * 1000)
        return None if n <= 0 else n
    n = int(s)
    return None if n <= 0 else n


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


def build_classifier(clf_name, random_state=42):
    if clf_name == "LR_C1.0":
        return LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)
    if clf_name == "LR_C0.1":
        return LogisticRegression(C=0.1, max_iter=1000, random_state=random_state)
    if clf_name == "LR_C0.05":
        return LogisticRegression(C=0.05, max_iter=1000, random_state=random_state)
    if clf_name == "LinearSVM_C0.05":
        return LinearSVC(C=0.05, max_iter=1500, dual=True, random_state=random_state)
    if clf_name == "LinearSVM_C0.01":
        return LinearSVC(C=0.01, max_iter=1500, dual=True, random_state=random_state)
    if clf_name == "LDA_Shrinkage":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    raise ValueError(f"Unsupported classifier: {clf_name}")


def weighted_pairwise_fst_order(
    X_tr,
    y_tr,
    pops,
    pairs,
    limit=12000,
    denom_eps=1e-5,
    weight_power=1.0,
    top_m=500,
    max_weight_ratio=4.0,
):
    freqs = {p: np.mean(X_tr[y_tr == p], axis=0) / 2.0 for p in pops}
    n_snps = X_tr.shape[1]
    eff_limit = n_snps if (limit is None or limit <= 0) else min(int(limit), n_snps)
    m_eval = min(int(top_m), n_snps)

    pair_orders = []
    pair_top_fst = []
    for p1, p2 in pairs:
        f1, f2 = freqs[p1], freqs[p2]
        p_bar = (f1 + f2) / 2.0
        denom = 4.0 * p_bar * (1.0 - p_bar)
        fst = np.zeros_like(f1, dtype=np.float64)
        v = denom > denom_eps
        fst[v] = ((f1[v] - f2[v]) ** 2) / denom[v]
        order = np.argsort(-fst)
        pair_orders.append(order)
        pair_top_fst.append(float(np.mean(fst[order[:m_eval]])))

    n_pairs = len(pairs)
    if weight_power <= 0.0 or n_pairs <= 1:
        weights = np.ones(n_pairs, dtype=np.float64)
    else:
        raw = (1.0 / (np.array(pair_top_fst, dtype=np.float64) + 1e-6)) ** float(weight_power)
        raw = raw / np.min(raw)
        if max_weight_ratio is not None and float(max_weight_ratio) > 0.0:
            raw = np.minimum(raw, float(max_weight_ratio))
        weights = raw

    picked = np.zeros(n_pairs, dtype=np.float64)
    ptrs = np.zeros(n_pairs, dtype=np.int32)
    seen = np.zeros(n_snps, dtype=bool)
    ordered = np.empty(eff_limit, dtype=np.int32)
    count = 0

    while count < eff_limit:
        p_idx = int(np.argmin(picked / weights))
        p_ord = pair_orders[p_idx]
        ptr = int(ptrs[p_idx])
        while ptr < n_snps and seen[p_ord[ptr]]:
            ptr += 1
        if ptr >= n_snps:
            weights[p_idx] = 1e-12
            picked[p_idx] = 1e18
            continue
        snp_idx = int(p_ord[ptr])
        ptrs[p_idx] = ptr + 1
        seen[snp_idx] = True
        ordered[count] = snp_idx
        count += 1
        picked[p_idx] += 1.0

    return ordered


def svm_rfe_rank(X_pool, y_tr, rfe_params, random_state=42):
    params = copy.deepcopy(rfe_params)
    drop_frac = params.pop("drop_frac", 0.25)
    min_step = int(params.pop("min_step", 100))
    n_keep = min(int(params.pop("n_features_to_select", 100)), X_pool.shape[1])
    coef_agg = params.pop("coef_agg", "l2_sq")
    params.setdefault("dual", True)
    params.setdefault("random_state", random_state)

    def score_coef(coef):
        if coef.ndim == 1:
            return coef ** 2 if coef_agg == "l2_sq" else np.abs(coef)
        if coef_agg == "l2_sq":
            return np.sum(coef ** 2, axis=0)
        if coef_agg == "l1_sum":
            return np.sum(np.abs(coef), axis=0)
        if coef_agg == "max_abs":
            return np.max(np.abs(coef), axis=0)
        raise ValueError(f"Unsupported RFE coef_agg: '{coef_agg}'")

    active = np.arange(X_pool.shape[1], dtype=np.int32)
    eliminated_chunks = []

    while len(active) > n_keep:
        clf = LinearSVC(**params)
        clf.fit(X_pool[:, active], y_tr)
        imp = score_coef(clf.coef_)
        order_asc = np.argsort(imp, kind="stable")

        if isinstance(drop_frac, float) and 0.0 < drop_frac < 1.0:
            step = max(min_step, int(len(active) * drop_frac))
        else:
            step = max(1, int(drop_frac))
        n_drop = min(step, len(active) - n_keep)

        eliminated_chunks.append(active[order_asc[:n_drop]])
        active = active[order_asc[n_drop:]]

    clf = LinearSVC(**params)
    clf.fit(X_pool[:, active], y_tr)
    imp = score_coef(clf.coef_)
    final_desc = active[np.argsort(-imp, kind="stable")]

    ranked_parts = [final_desc]
    for chunk in reversed(eliminated_chunks):
        ranked_parts.append(chunk[::-1])
    return np.concatenate(ranked_parts)


def select_tier2_snps_on_train(X_tr, y_tr, pops, pairs, sp_cfg, random_state=42):
    """Run continent-specific feature selection strictly on X_tr, y_tr and return top-k column indices."""
    method = normalize_fs_method(sp_cfg["fs_method"])
    n_snps = X_tr.shape[1]
    k_target = n_snps if method == "All_Unlinked" else min(int(sp_cfg["k"]), n_snps)

    if method == "All_Unlinked":
        return np.arange(n_snps, dtype=np.int32)

    fst_params = copy.deepcopy(DEFAULT_FST_PARAMS)
    fst_params.update(sp_cfg.get("fst_params", {}))

    pool_size = parse_pool_size(sp_cfg.get("pool_size", 12000))
    pool_limit = n_snps if (pool_size is None or pool_size >= n_snps) else min(n_snps, max(pool_size, k_target))

    cand_idx = weighted_pairwise_fst_order(
        X_tr,
        y_tr,
        pops,
        pairs,
        limit=pool_limit,
        denom_eps=float(fst_params.get("denom_eps", 1e-5)),
        weight_power=float(fst_params.get("weight_power", 1.0)),
        top_m=int(fst_params.get("top_m", 500)),
        max_weight_ratio=fst_params.get("max_weight_ratio", 4.0),
    )

    if method == "Pairwise_Fst":
        return cand_idx[:k_target]

    X_pool = np.ascontiguousarray(X_tr[:, cand_idx], dtype=np.float64)

    if method == "L1_Lasso":
        params = copy.deepcopy(DEFAULT_FS_PARAMS["L1_Lasso"])
        params.update(sp_cfg.get("fs_params", {}))
        coef_agg = params.pop("coef_agg", "l1_sum")
        params.setdefault("random_state", random_state)
        l1 = LogisticRegression(**params)
        l1.fit(X_pool, y_tr)
        coefs = l1.coef_
        if coefs.ndim == 1:
            scores = np.abs(coefs)
        elif coef_agg == "l1_sum":
            scores = np.sum(np.abs(coefs), axis=0)
        elif coef_agg == "l2_norm":
            scores = np.linalg.norm(coefs, axis=0)
        elif coef_agg == "max_abs":
            scores = np.max(np.abs(coefs), axis=0)
        else:
            raise ValueError(f"Unsupported L1 coef_agg: '{coef_agg}'")
        order = np.argsort(-scores, kind="stable")
        return cand_idx[order[:k_target]]

    if method == "SVM_RFE":
        params = copy.deepcopy(DEFAULT_FS_PARAMS["SVM_RFE"])
        params.update(sp_cfg.get("fs_params", {}))
        order = svm_rfe_rank(X_pool, y_tr, params, random_state=random_state)
        return cand_idx[order[:k_target]]

    raise ValueError(f"Unsupported FS method: {method}")


def load_all_datasets(l1_mode, l1_k):
    df_l1 = pd.read_csv("data/processed/genotype_matrix_combined170.csv")
    df_l1["sample_id"] = df_l1["sample_id"].astype(str)

    tier2_raw = {}
    valid_iids = set()
    for sp in SUPERPOPS:
        sp_l = sp.lower()
        npz_path = (
            "data/processed/eas_tier2/eas_60k_matrix.npz"
            if sp == "EAS"
            else f"data/processed/{sp_l}_tier2/{sp_l}_unlinked_matrix.npz"
        )
        d = np.load(npz_path, allow_pickle=True)
        iids = np.array([str(x) for x in d["iids"].tolist()])
        y_sp = d["y"].astype(str)
        pops = sorted(list(np.unique(y_sp)))
        pairs = [(pops[i], pops[j]) for i in range(len(pops)) for j in range(i + 1, len(pops))]
        valid_iids.update(iids.tolist())
        tier2_raw[sp] = {
            "X": d["X"],
            "y": y_sp,
            "iids": iids,
            "iid_to_row": {iid: r for r, iid in enumerate(iids)},
            "pops": pops,
            "pairs": pairs,
        }

    df_aligned = df_l1[df_l1["sample_id"].isin(valid_iids)].copy()
    df_aligned = df_aligned.sort_values("sample_id").reset_index(drop=True)

    if l1_mode == "fixed":
        with open("results/tables/snp_rankings_by_algorithm.json", "r", encoding="utf-8") as f:
            rankings = json.load(f)
        l1_snps = rankings["RFE (Recursive Elimination)"][:l1_k]
        l1_cols = [f"{snp}_add" for snp in l1_snps]
    else:
        l1_cols = [c for c in df_aligned.columns if c.endswith("_add")]
        if not l1_cols:
            raise ValueError("No '*_add' genotype columns found in genotype_matrix_combined170.csv for nested_rfe.")

    return df_aligned, l1_cols, tier2_raw


def main():
    parser = argparse.ArgumentParser(
        description="Leak-free 5-Fold Stratified Nested CV for End-to-End 26-Class BGA Pipeline."
    )
    parser.add_argument("--config", type=str, required=True, help="Path to 5-continent JSON config (e.g. configs/final_5continents.json)")
    parser.add_argument(
        "--clf-map",
        type=str,
        default="",
        help="Comma-separated SP:Classifier (default: AFR/EAS/EUR/SAS=LDA_Shrinkage, AMR=LR_C1.0)",
    )
    parser.add_argument(
        "--l1-mode",
        choices=["nested_rfe", "fixed"],
        default="nested_rfe",
        help="nested_rfe (select top-50 L1 SNPs inside each outer fold, 100%% leak-free) or fixed (use pre-ranked JSON)",
    )
    parser.add_argument("--l1-k", type=int, default=LAYER1_K, help="Number of Layer-1 SNPs (default: 50)")
    parser.add_argument("--n-splits", type=int, default=5, help="Outer StratifiedKFold splits (default: 5)")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--out-dir", type=str, default="results/tables", help="Output folder for summary CSVs")
    parser.add_argument("--tag", type=str, default="final", help="Output filename tag")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)
    cont_cfgs = {k.upper(): v for k, v in raw_cfg.get("continents", raw_cfg).items()}
    missing = [sp for sp in SUPERPOPS if sp not in cont_cfgs]
    if missing:
        raise KeyError(f"Config is missing continents: {missing}")

    clf_map = parse_clf_map(args.clf_map)

    print("=" * 84)
    print(f"STRICTLY LEAK-FREE {args.n_splits}-FOLD NESTED CV: END-TO-END 26-CLASS BGA ({args.tag.upper()})")
    print(f"Layer 1 mode: {args.l1_mode} (k={args.l1_k}) | Layer 2 classifiers: {clf_map}")
    print("=" * 84, flush=True)

    df_aligned, l1_cols, tier2_raw = load_all_datasets(args.l1_mode, args.l1_k)
    X1_all = df_aligned[l1_cols].values.astype(np.float32)
    y_super = df_aligned["super_population"].astype(str).values
    y_sub = df_aligned["population"].astype(str).values
    sample_ids = df_aligned["sample_id"].astype(str).values
    all_26_labels = sorted(list(np.unique(y_sub)))

    print(
        f"Loaded {len(df_aligned)} aligned donors across {len(all_26_labels)} sub-populations "
        f"(L1 candidate features: {X1_all.shape[1]}).",
        flush=True,
    )

    cv = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.random_state)

    l1_accs, l1_f1s, l1_baccs = [], [], []
    e2e_accs, e2e_f1s, e2e_baccs, e2e_misroutes = [], [], [], []
    oracle_l2_accs = {sp: [] for sp in SUPERPOPS}
    oracle_l2_f1s = {sp: [] for sp in SUPERPOPS}
    oracle_l2_baccs = {sp: [] for sp in SUPERPOPS}

    oof_true = np.empty(len(df_aligned), dtype=object)
    oof_pred = np.empty(len(df_aligned), dtype=object)
    oof_l1_true = np.empty(len(df_aligned), dtype=object)
    oof_l1_pred = np.empty(len(df_aligned), dtype=object)

    for fold_i, (tr_idx, te_idx) in enumerate(cv.split(X1_all, y_sub), 1):
        tf0 = time.time()
        train_iids_set = set(sample_ids[tr_idx].tolist())

        # --- Layer 1 (strictly on tr_idx) ---
        if args.l1_mode == "nested_rfe" and X1_all.shape[1] > args.l1_k:
            l1_rfe_params = {
                "C": 0.05,
                "max_iter": 1500,
                "dual": True,
                "drop_frac": 0.25,
                "min_step": 25,
                "n_features_to_select": args.l1_k,
                "coef_agg": "l2_sq",
            }
            l1_rank = svm_rfe_rank(
                np.ascontiguousarray(X1_all[tr_idx], dtype=np.float64),
                y_super[tr_idx],
                l1_rfe_params,
                random_state=args.random_state,
            )
            l1_sel = l1_rank[: args.l1_k]
        else:
            l1_sel = np.arange(X1_all.shape[1], dtype=np.int32)

        clf1 = build_classifier("LR_C1.0", random_state=args.random_state)
        clf1.fit(X1_all[tr_idx][:, l1_sel], y_super[tr_idx])
        l1_pred_te = clf1.predict(X1_all[te_idx][:, l1_sel])

        l1_acc = accuracy_score(y_super[te_idx], l1_pred_te) * 100.0
        l1_f1 = f1_score(y_super[te_idx], l1_pred_te, average="macro") * 100.0
        l1_bacc = balanced_accuracy_score(y_super[te_idx], l1_pred_te) * 100.0
        l1_accs.append(l1_acc)
        l1_f1s.append(l1_f1)
        l1_baccs.append(l1_bacc)

        # --- Layer 2 FS + Fit (strictly inside train_iids_set per continent) ---
        fold_l2_models = {}
        fold_l2_cols = {}
        for sp in SUPERPOPS:
            t2 = tier2_raw[sp]
            sp_tr = [i for i, iid in enumerate(t2["iids"]) if iid in train_iids_set]
            sp_te = [i for i, iid in enumerate(t2["iids"]) if iid not in train_iids_set]

            sel_cols = select_tier2_snps_on_train(
                t2["X"][sp_tr],
                t2["y"][sp_tr],
                t2["pops"],
                t2["pairs"],
                cont_cfgs[sp],
                random_state=args.random_state,
            )
            clf2 = build_classifier(clf_map[sp], random_state=args.random_state)
            clf2.fit(t2["X"][sp_tr][:, sel_cols].astype(np.float32), t2["y"][sp_tr])
            fold_l2_models[sp] = clf2
            fold_l2_cols[sp] = sel_cols

            oracle_preds = clf2.predict(t2["X"][sp_te][:, sel_cols].astype(np.float32))
            oracle_l2_accs[sp].append(accuracy_score(t2["y"][sp_te], oracle_preds) * 100.0)
            oracle_l2_f1s[sp].append(f1_score(t2["y"][sp_te], oracle_preds, average="macro") * 100.0)
            oracle_l2_baccs[sp].append(balanced_accuracy_score(t2["y"][sp_te], oracle_preds) * 100.0)

        # --- End-to-End 26-Class Routing on unseen te_idx ---
        fold_true = []
        fold_pred = []
        misroutes = 0
        for pos, orig_i in enumerate(te_idx):
            sid = sample_ids[orig_i]
            true_sub = y_sub[orig_i]
            pred_sp = str(l1_pred_te[pos])
            t2 = tier2_raw[pred_sp]

            oof_l1_true[orig_i] = y_super[orig_i]
            oof_l1_pred[orig_i] = pred_sp
            oof_true[orig_i] = true_sub
            fold_true.append(true_sub)

            if sid in t2["iid_to_row"]:
                r2 = t2["iid_to_row"][sid]
                x2 = t2["X"][r2 : r2 + 1, fold_l2_cols[pred_sp]].astype(np.float32)
                pred_sub = str(fold_l2_models[pred_sp].predict(x2)[0])
            else:
                misroutes += 1
                pred_sub = f"MISROUTED_{pred_sp}"

            oof_pred[orig_i] = pred_sub
            fold_pred.append(pred_sub)

        e2e_acc = accuracy_score(fold_true, fold_pred) * 100.0
        e2e_f1 = f1_score(fold_true, fold_pred, labels=all_26_labels, average="macro", zero_division=0) * 100.0
        e2e_bacc = balanced_accuracy_score(fold_true, fold_pred) * 100.0
        e2e_accs.append(e2e_acc)
        e2e_f1s.append(e2e_f1)
        e2e_baccs.append(e2e_bacc)
        e2e_misroutes.append(misroutes)

        print(
            f"  [Fold {fold_i}/{args.n_splits}] L1={l1_acc:.2f}% (misroutes={misroutes}/{len(te_idx)}) | "
            f"E2E 26-Class Acc={e2e_acc:.2f}% | Macro F1={e2e_f1:.2f}% ({time.time() - tf0:.1f}s)",
            flush=True,
        )

    # Summary Table
    summary_rows = [
        {
            "Stage": "Layer1_Superpop",
            "FS_Method": f"L1_{args.l1_mode}",
            "Classifier": "LR_C1.0",
            "k_SNPs": int(args.l1_k),
            "Accuracy_Mean": round(float(np.mean(l1_accs)), 2),
            "Accuracy_Std": round(float(np.std(l1_accs)), 2),
            "Macro_F1_Mean": round(float(np.mean(l1_f1s)), 2),
            "Macro_F1_Std": round(float(np.std(l1_f1s)), 2),
            "Balanced_Acc_Mean": round(float(np.mean(l1_baccs)), 2),
        }
    ]
    for sp in SUPERPOPS:
        summary_rows.append({
            "Stage": f"Layer2_Oracle_{sp}",
            "FS_Method": cont_cfgs[sp]["fs_method"],
            "Classifier": clf_map[sp],
            "k_SNPs": int(cont_cfgs[sp]["k"]),
            "Accuracy_Mean": round(float(np.mean(oracle_l2_accs[sp])), 2),
            "Accuracy_Std": round(float(np.std(oracle_l2_accs[sp])), 2),
            "Macro_F1_Mean": round(float(np.mean(oracle_l2_f1s[sp])), 2),
            "Macro_F1_Std": round(float(np.std(oracle_l2_f1s[sp])), 2),
            "Balanced_Acc_Mean": round(float(np.mean(oracle_l2_baccs[sp])), 2),
        })

    total_snps = int(args.l1_k + sum(int(cont_cfgs[sp]["k"]) for sp in SUPERPOPS))
    summary_rows.append({
        "Stage": "EndToEnd_26Class_LeakFree",
        "FS_Method": "Hierarchical_Nested_CV",
        "Classifier": "L1_LR_C1.0 + L2_ClfMap",
        "k_SNPs": total_snps,
        "Accuracy_Mean": round(float(np.mean(e2e_accs)), 2),
        "Accuracy_Std": round(float(np.std(e2e_accs)), 2),
        "Macro_F1_Mean": round(float(np.mean(e2e_f1s)), 2),
        "Macro_F1_Std": round(float(np.std(e2e_f1s)), 2),
        "Balanced_Acc_Mean": round(float(np.mean(e2e_baccs)), 2),
    })

    df_summary = pd.DataFrame(summary_rows)
    summary_path = os.path.join(args.out_dir, f"nested_e2e_26class_{args.tag}_summary.csv")
    df_summary.to_csv(summary_path, index=False)

    # Per-Population (All 26) Out-of-Fold Metrics
    prec, rec, f1_arr, supp = precision_recall_fscore_support(
        oof_true, oof_pred, labels=all_26_labels, zero_division=0
    )
    pop_to_sp = dict(zip(y_sub, y_super))
    per_pop_rows = []
    for i, pop in enumerate(all_26_labels):
        mask = oof_true == pop
        l1_pop_acc = float(np.mean(oof_l1_pred[mask] == oof_l1_true[mask]) * 100.0)
        per_pop_rows.append({
            "Superpopulation": pop_to_sp[pop],
            "Population": pop,
            "N_Samples": int(supp[i]),
            "L1_Routing_Acc_Pct": round(l1_pop_acc, 2),
            "E2E_Recall_Pct": round(float(rec[i] * 100.0), 2),
            "E2E_Precision_Pct": round(float(prec[i] * 100.0), 2),
            "E2E_F1_Pct": round(float(f1_arr[i] * 100.0), 2),
        })
    df_per_pop = pd.DataFrame(per_pop_rows).sort_values(["Superpopulation", "Population"])
    per_pop_path = os.path.join(args.out_dir, f"nested_e2e_26class_{args.tag}_per_pop.csv")
    df_per_pop.to_csv(per_pop_path, index=False)

    print("\n" + "=" * 84)
    print(df_summary.to_string(index=False))
    print("=" * 84)
    print(f"Total L1 misroutes across all folds: {sum(e2e_misroutes)}/{len(df_aligned)}")
    print(f"[+] Saved summary to {summary_path}")
    print(f"[+] Saved 26-population out-of-fold breakdown to {per_pop_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()