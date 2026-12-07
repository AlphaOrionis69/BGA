#!/usr/bin/env python3
"""
benchmark_continent_nested_cv.py

Leak-free 5-Fold Stratified Nested Cross-Validation Benchmark for 1000G Tier-2 superpopulations.
Uses raw genotype matrices (no scaling) and strictly 3 FS methods + All_Unlinked baseline:
  1. Pairwise_Fst (Weighted Smooth Round-Robin Pairwise Fst)
  2. L1_Lasso     (LogisticRegression saga L1 on candidate pool)
  3. SVM_RFE      (Geometric tie-free LinearSVC RFE on candidate pool)
  4. All_Unlinked (all SNPs baseline)

Supports per-continent tuned defaults, CLI overrides, pool-size sweeps, and JSON config.

Example usage:
  .venv/bin/python src/benchmark_continent_nested_cv.py --superpops AFR AMR EAS EUR SAS
  .venv/bin/python src/benchmark_continent_nested_cv.py --superpops EUR SAS --pool-sizes 20k,30k,45k
  .venv/bin/python src/benchmark_continent_nested_cv.py --superpops EUR --fst-weight-power 1.5 --rfe-c 0.01 --l1-c 1.0
"""

import os
import copy
import json
import time
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, recall_score

os.makedirs("results/tables", exist_ok=True)

DEFAULT_K_GRID = [250, 500, 1000, 1500, 2000, 2500, 3000, 5000]

# Per-continent tuned defaults (pool_size, weighted Fst, L1_Lasso, SVM_RFE)
DEFAULT_POP_CONFIGS = {
    "AFR": {
        "pool_size": 35000,
        "fst_params": {"denom_eps": 1e-5, "weight_power": 1.0, "top_m": 500, "max_weight_ratio": 4.0},
        "l1_params": {"solver": "saga", "l1_ratio": 1.0, "C": 0.8, "max_iter": 150, "tol": 5e-3, "coef_agg": "l1_sum"},
        "rfe_params": {"C": 0.02, "max_iter": 1200, "drop_frac": 0.25, "min_step": 150, "n_features_to_select": 100, "coef_agg": "l2_sq"},
    },
    "AMR": {
        "pool_size": 15000,
        "fst_params": {"denom_eps": 1e-5, "weight_power": 0.5, "top_m": 500, "max_weight_ratio": 3.0},
        "l1_params": {"solver": "saga", "l1_ratio": 1.0, "C": 0.5, "max_iter": 150, "tol": 5e-3, "coef_agg": "l1_sum"},
        "rfe_params": {"C": 0.05, "max_iter": 1200, "drop_frac": 0.25, "min_step": 100, "n_features_to_select": 100, "coef_agg": "l2_sq"},
    },
    "EAS": {
        "pool_size": 25000,
        "fst_params": {"denom_eps": 1e-5, "weight_power": 1.0, "top_m": 500, "max_weight_ratio": 3.5},
        "l1_params": {"solver": "saga", "l1_ratio": 1.0, "C": 0.8, "max_iter": 150, "tol": 5e-3, "coef_agg": "l1_sum"},
        "rfe_params": {"C": 0.03, "max_iter": 1200, "drop_frac": 0.25, "min_step": 100, "n_features_to_select": 100, "coef_agg": "l2_sq"},
    },
    "EUR": {
        "pool_size": 30000,
        "fst_params": {"denom_eps": 1e-5, "weight_power": 1.2, "top_m": 500, "max_weight_ratio": 4.0},
        "l1_params": {"solver": "saga", "l1_ratio": 1.0, "C": 1.0, "max_iter": 200, "tol": 5e-3, "coef_agg": "max_abs"},
        "rfe_params": {"C": 0.01, "max_iter": 1500, "drop_frac": 0.20, "min_step": 100, "n_features_to_select": 100, "coef_agg": "max_abs"},
    },
    "SAS": {
        "pool_size": 30000,
        "fst_params": {"denom_eps": 1e-5, "weight_power": 1.0, "top_m": 500, "max_weight_ratio": 4.0},
        "l1_params": {"solver": "saga", "l1_ratio": 1.0, "C": 1.0, "max_iter": 200, "tol": 5e-3, "coef_agg": "l1_sum"},
        "rfe_params": {"C": 0.01, "max_iter": 1500, "drop_frac": 0.20, "min_step": 100, "n_features_to_select": 100, "coef_agg": "l2_sq"},
    },
}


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


def format_pool_label(pool_size, total_snps):
    if pool_size is None or pool_size >= total_snps:
        return "All"
    if pool_size % 1000 == 0:
        return f"{pool_size // 1000}k"
    return str(pool_size)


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
    """
    Rank SNPs by Weighted Smooth Round-Robin pairwise Fst on training fold only.
    Harder pairs (lower mean top-m Fst) receive proportionally higher SNP quota.
    Set weight_power=0.0 for standard equal-quota round-robin.
    """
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

    return ordered, weights, pair_top_fst


def l1_lasso_rank(X_pool, y_tr, l1_params, random_state=42):
    """Rank columns of X_pool using L1 LogisticRegression (stable fallback to pool order on ties)."""
    params = copy.deepcopy(l1_params)
    coef_agg = params.pop("coef_agg", "l1_sum")
    params.setdefault("random_state", random_state)

    clf = LogisticRegression(**params)
    clf.fit(X_pool, y_tr)
    coefs = clf.coef_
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
    return np.argsort(-scores, kind="stable")


def svm_rfe_rank(X_pool, y_tr, rfe_params, random_state=42):
    """
    Geometric, tie-free LinearSVC-RFE ranking on X_pool.
    Drops a fraction (drop_frac) of remaining features each round, preserving exact
    importance ordering inside every eliminated batch.
    """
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


def resolve_pop_config(sp, args, raw_cfg):
    cfg = copy.deepcopy(DEFAULT_POP_CONFIGS[sp])

    # Merge optional JSON config
    if raw_cfg:
        cfg_defaults = raw_cfg.get("defaults", {})
        cfg_cont = raw_cfg.get("continents", raw_cfg).get(sp, {})
        for block in (cfg_defaults, cfg_cont):
            if not isinstance(block, dict):
                continue
            if "pool_size" in block:
                cfg["pool_size"] = parse_pool_size(block["pool_size"])
            if "fst_params" in block and isinstance(block["fst_params"], dict):
                cfg["fst_params"].update(block["fst_params"])
            if "l1_params" in block and isinstance(block["l1_params"], dict):
                cfg["l1_params"].update(block["l1_params"])
            if "rfe_params" in block and isinstance(block["rfe_params"], dict):
                cfg["rfe_params"].update(block["rfe_params"])

    # CLI overrides
    if args.fst_weight_power is not None:
        cfg["fst_params"]["weight_power"] = float(args.fst_weight_power)
    if args.fst_max_ratio is not None:
        cfg["fst_params"]["max_weight_ratio"] = float(args.fst_max_ratio)
    if args.fst_top_m is not None:
        cfg["fst_params"]["top_m"] = int(args.fst_top_m)

    if args.l1_c is not None:
        cfg["l1_params"]["C"] = float(args.l1_c)
    if args.l1_max_iter is not None:
        cfg["l1_params"]["max_iter"] = int(args.l1_max_iter)
    if args.l1_tol is not None:
        cfg["l1_params"]["tol"] = float(args.l1_tol)
    if args.l1_coef_agg is not None:
        cfg["l1_params"]["coef_agg"] = args.l1_coef_agg

    if args.rfe_c is not None:
        cfg["rfe_params"]["C"] = float(args.rfe_c)
    if args.rfe_drop_frac is not None:
        cfg["rfe_params"]["drop_frac"] = float(args.rfe_drop_frac)
    if args.rfe_min_step is not None:
        cfg["rfe_params"]["min_step"] = int(args.rfe_min_step)
    if args.rfe_coef_agg is not None:
        cfg["rfe_params"]["coef_agg"] = args.rfe_coef_agg

    if args.pool_sizes:
        pool_list = [parse_pool_size(x) for x in args.pool_sizes.split(",") if x.strip()]
    else:
        pool_list = [parse_pool_size(cfg["pool_size"])]

    return cfg, pool_list


def run_superpop(sp, args, raw_cfg):
    t0 = time.time()
    sp_l = sp.lower()
    npz_path = (
        f"data/processed/{sp_l}_tier2/{sp_l}_60k_matrix.npz"
        if sp == "EAS"
        else f"data/processed/{sp_l}_tier2/{sp_l}_unlinked_matrix.npz"
    )
    d = np.load(npz_path, allow_pickle=True)
    X, y = d["X"], d["y"]
    n_samples, n_snps = X.shape
    pops = sorted(list(np.unique(y)))
    pairs = [(pops[i], pops[j]) for i in range(len(pops)) for j in range(i + 1, len(pops))]

    cfg, pool_list = resolve_pop_config(sp, args, raw_cfg)
    k_grid = sorted([int(k) for k in args.k_grid.split(",") if k.strip()]) if args.k_grid else list(DEFAULT_K_GRID)
    n_splits = args.n_splits
    random_state = args.random_state

    # Deduplicate effective pool sizes
    eff_pools = []
    seen_eff = set()
    for ps in pool_list:
        eff = n_snps if (ps is None or ps >= n_snps) else ps
        if eff not in seen_eff:
            seen_eff.add(eff)
            eff_pools.append(ps)

    max_pool_limit = max(n_snps if (ps is None or ps >= n_snps) else ps for ps in eff_pools)
    max_pool_limit = max(max_pool_limit, max([k for k in k_grid if k <= n_snps], default=n_snps))

    fst_p = cfg["fst_params"]
    l1_p = cfg["l1_params"]
    rfe_p = cfg["rfe_params"]
    wp = fst_p["weight_power"]

    print(f"\n=== {sp}: {n_samples} samples, {n_snps} SNPs, populations={pops} ===", flush=True)
    print(f"    Pools={[format_pool_label(p, n_snps) for p in eff_pools]} | k_grid={k_grid}", flush=True)
    print(f"    Fst={fst_p}", flush=True)
    print(f"    L1 ={l1_p}", flush=True)
    print(f"    RFE={rfe_p}", flush=True)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_data = []
    fs_registry = []  # list of (fs_name, pool_val, params_dict)

    for fold_i, (tr, te) in enumerate(cv.split(X, y), 1):
        tf0 = time.time()
        X_tr, y_tr = X[tr], y[tr]

        # Compute weighted Fst ordering once per fold up to max_pool_limit
        full_fst_order, weights, _ = weighted_pairwise_fst_order(
            X_tr,
            y_tr,
            pops,
            pairs,
            limit=max_pool_limit,
            denom_eps=fst_p.get("denom_eps", 1e-5),
            weight_power=wp,
            top_m=fst_p.get("top_m", 500),
            max_weight_ratio=fst_p.get("max_weight_ratio", 4.0),
        )

        if fold_i == 1:
            top_w_pairs = sorted(zip(pairs, weights), key=lambda x: -x[1])[:4]
            w_str = ", ".join(f"{p1}-{p2}:{w:.2f}x" for (p1, p2), w in top_w_pairs)
            print(f"    [Fold 1 highest pair weights] {w_str}", flush=True)

        rankings = {}
        fst_tag = f"WFst{wp:g}" if wp > 0 else "FstEq"

        # 1) Weighted Pairwise Fst ranking (shared across pools)
        fst_name = f"Pool{format_pool_label(max_pool_limit, n_snps)}_{fst_tag}_Pairwise_Fst"
        rankings[fst_name] = full_fst_order
        if fold_i == 1:
            fs_registry.append((fst_name, max_pool_limit, fst_p))

        # 2) L1_Lasso & SVM_RFE for each requested pool size
        for ps in eff_pools:
            eff_n = n_snps if (ps is None or ps >= n_snps) else ps
            p_label = format_pool_label(ps, n_snps)
            cand_idx = full_fst_order[:eff_n]
            X_pool_tr = np.ascontiguousarray(X_tr[:, cand_idx], dtype=np.float64)

            l1_name = f"Pool{p_label}_{fst_tag}_L1_Lasso"
            l1_ord = l1_lasso_rank(X_pool_tr, y_tr, l1_p, random_state=random_state)
            rankings[l1_name] = cand_idx[l1_ord]

            rfe_name = f"Pool{p_label}_{fst_tag}_SVM_RFE"
            rfe_ord = svm_rfe_rank(X_pool_tr, y_tr, rfe_p, random_state=random_state)
            rankings[rfe_name] = cand_idx[rfe_ord]

            if fold_i == 1:
                fs_registry.append((l1_name, eff_n, l1_p))
                fs_registry.append((rfe_name, eff_n, rfe_p))

        fold_data.append({"tr": tr, "te": te, "rankings": rankings})
        print(f"  [{sp} Fold {fold_i}/{n_splits}] rankings done in {time.time() - tf0:.1f}s", flush=True)

    classifiers = {
        "LR_C0.05": lambda: LogisticRegression(C=0.05, max_iter=500, random_state=random_state),
        "LR_C0.1": lambda: LogisticRegression(C=0.1, max_iter=500, random_state=random_state),
        "LR_C1.0": lambda: LogisticRegression(C=1.0, max_iter=500, random_state=random_state),
        "LinearSVM_C0.01": lambda: LinearSVC(C=0.01, max_iter=1500, dual=True, random_state=random_state),
        "LinearSVM_C0.05": lambda: LinearSVC(C=0.05, max_iter=1500, dual=True, random_state=random_state),
        "LDA_Shrinkage": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    }

    records = []

    def eval_fold_subset(fs_name, pool_sz, params_dict, k_val, get_cols_fn):
        for clf_name, clf_builder in classifiers.items():
            if clf_name == "LDA_Shrinkage" and k_val > args.lda_max_k:
                continue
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
                "Superpopulation": sp,
                "FS_Method": fs_name,
                "Pool_Size": int(pool_sz),
                "Fst_Weight_Power": float(wp),
                "k_SNPs": int(k_val),
                "Classifier": clf_name,
                "Accuracy_Mean": np.mean(accs) * 100.0,
                "Accuracy_Std": np.std(accs) * 100.0,
                "Macro_F1_Mean": np.mean(f1s) * 100.0,
                "Balanced_Acc_Mean": np.mean(baccs) * 100.0,
                "FS_Params": json.dumps(params_dict, sort_keys=True),
            }
            for p in pops:
                row[f"Recall_{p}"] = np.mean(recalls[p]) * 100.0
            records.append(row)

    for fs_name, pool_sz, params_dict in fs_registry:
        for k in k_grid:
            if k > pool_sz or k > n_snps:
                continue
            eval_fold_subset(fs_name, pool_sz, params_dict, k, lambda fd, fn=fs_name, kk=k: fd["rankings"][fn][:kk])
        print(f"  [{sp}] Evaluated {fs_name} (elapsed {time.time() - t0:.1f}s)", flush=True)

    if not args.skip_all_unlinked:
        all_cols = np.arange(n_snps)
        eval_fold_subset("All_Unlinked", n_snps, {}, n_snps, lambda fd: all_cols)

    df_out = pd.DataFrame(records).sort_values(["Accuracy_Mean", "Macro_F1_Mean"], ascending=False)
    suffix = f"_{args.tag}" if args.tag else ""
    out_csv = os.path.join(args.out_dir, f"{sp_l}_nested_cv_benchmark{suffix}.csv")
    df_out.to_csv(out_csv, index=False)

    print(f"\n[+] {sp} saved {len(df_out)} rows to {out_csv} in {time.time() - t0:.1f}s", flush=True)
    best_by_k = df_out.groupby("k_SNPs", as_index=False).first().sort_values("k_SNPs")
    cols_show = ["k_SNPs", "FS_Method", "Classifier", "Accuracy_Mean", "Accuracy_Std", "Macro_F1_Mean"]
    print(best_by_k[cols_show].to_string(index=False), flush=True)

    mod_k = df_out[df_out["k_SNPs"] <= 3000]
    if len(mod_k):
        top_row = mod_k.iloc[0]
        rec_summary = " | ".join(f"{p}:{top_row[f'Recall_{p}']:.1f}%" for p in pops)
        print(
            f"    [Best k<=3000] k={int(top_row['k_SNPs'])} | {top_row['FS_Method']} + {top_row['Classifier']} "
            f"-> Acc={top_row['Accuracy_Mean']:.2f}% ± {top_row['Accuracy_Std']:.2f}% | {rec_summary}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description="Fine-tunable Nested CV benchmark for 1000G Tier-2 panels.")
    parser.add_argument("--superpops", nargs="+", required=True, help="Superpopulations to run (AFR AMR EAS EUR SAS)")
    parser.add_argument("--config", type=str, default="", help="Optional JSON config file for per-continent params")
    parser.add_argument("--pool-sizes", type=str, default="", help="Comma-separated pool sizes to sweep, e.g. 15k,25k,35k or all")
    parser.add_argument("--k-grid", type=str, default="", help="Comma-separated k values (default: 250,500,1000,1500,2000,3000,5000)")
    parser.add_argument("--fst-weight-power", type=float, default=None, help="Override Weighted Fst exponent (0=unweighted, 1.0=inverse Fst)")
    parser.add_argument("--fst-max-ratio", type=float, default=None, help="Override max pair weight ratio cap (default: 3.0-4.0)")
    parser.add_argument("--fst-top-m", type=int, default=None, help="Override top-m SNPs per pair for difficulty estimation (default: 500)")
    parser.add_argument("--l1-c", type=float, default=None, help="Override L1_Lasso C")
    parser.add_argument("--l1-max-iter", type=int, default=None, help="Override L1_Lasso max_iter")
    parser.add_argument("--l1-tol", type=float, default=None, help="Override L1_Lasso tol")
    parser.add_argument("--l1-coef-agg", choices=["l1_sum", "l2_norm", "max_abs"], default=None, help="Override L1_Lasso coef aggregation")
    parser.add_argument("--rfe-c", type=float, default=None, help="Override SVM_RFE LinearSVC C")
    parser.add_argument("--rfe-drop-frac", type=float, default=None, help="Override SVM_RFE geometric drop fraction (e.g. 0.2)")
    parser.add_argument("--rfe-min-step", type=int, default=None, help="Override SVM_RFE minimum elimination step")
    parser.add_argument("--rfe-coef-agg", choices=["l2_sq", "l1_sum", "max_abs"], default=None, help="Override SVM_RFE coef aggregation")
    parser.add_argument("--lda-max-k", type=int, default=3000, help="Max k for LDA_Shrinkage (default: 3000)")
    parser.add_argument("--n-splits", type=int, default=5, help="StratifiedKFold splits (default: 5)")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--skip-all-unlinked", action="store_true", help="Skip All_Unlinked baseline for faster tuning runs")
    parser.add_argument("--out-dir", type=str, default="results/tables", help="Output folder for CSV tables")
    parser.add_argument("--tag", type=str, default="", help="Optional suffix tag for output CSV filenames")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    raw_cfg = {}
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)

    for sp in args.superpops:
        run_superpop(sp.upper(), args, raw_cfg)


if __name__ == "__main__":
    main()
