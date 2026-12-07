#!/usr/bin/env python3
"""
export_nested_optimal_panels.py

Exports fixed Tier-2 SNP panels for each superpopulation using either:
  - Plan A (--mode plan_a): Fit the chosen feature selection method on 100% of samples.
  - Plan B (--mode plan_b): Consensus / Stability Selection across Stratified folds.

Uses the exact same raw-genotype (no scaling), Weighted Pairwise Fst, L1_Lasso, and
Geometric tie-free SVM_RFE ranking logic as benchmark_continent_nested_cv.py.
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

SUPERPOPS = ["AFR", "AMR", "EAS", "EUR", "SAS"]

DEFAULT_K_MAP = {"AFR": 1500, "AMR": 1000, "EAS": 1500, "EUR": 2000, "SAS": 2000}
DEFAULT_FS_MAP = {
    "AFR": "Pairwise_Fst",
    "AMR": "SVM_RFE",
    "EAS": "L1_Lasso",
    "EUR": "SVM_RFE",
    "SAS": "SVM_RFE",
}
DEFAULT_POOL_MAP = {
    "AFR": 35000,
    "AMR": 15000,
    "EAS": 25000,
    "EUR": 30000,
    "SAS": 30000,
}
DEFAULT_N_SPLITS = 5
DEFAULT_RANDOM_STATE = 42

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
        "C": 0.02,
        "max_iter": 1200,
        "dual": True,
        "drop_frac": 0.25,
        "min_step": 100,
        "n_features_to_select": 100,
        "coef_agg": "l2_sq",
    },
}

FST_KEYS = {"denom_eps", "weight_power", "top_m", "max_weight_ratio"}


def normalize_fs_method(name):
    key = str(name).strip().lower()
    if key in FS_ALIASES:
        return FS_ALIASES[key]
    raise ValueError(
        f"Unsupported FS method: '{name}'. "
        f"Supported: All_Unlinked, Pairwise_Fst, L1_Lasso, SVM_RFE."
    )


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


def parse_kv_map(raw_str, val_cast=str):
    out = {}
    if not raw_str:
        return out
    for item in raw_str.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split(":", 1)
        out[k.strip().upper()] = val_cast(v.strip())
    return out


def parse_json_arg(raw_str, arg_name):
    if not raw_str:
        return {}
    try:
        parsed = json.loads(raw_str)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON passed to {arg_name}: {e}") from e
    if not isinstance(parsed, dict):
        raise ValueError(f"{arg_name} must be a JSON object/dict.")
    return parsed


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
    """Rank SNPs by Weighted Smooth Round-Robin pairwise Fst."""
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
    """Geometric, tie-free LinearSVC-RFE ranking on X_pool."""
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


def rank_snps_on_split(X_tr, y_tr, pops, pairs, fs_method, target_k, pool_size, fst_params, fs_params, random_state=42):
    method = normalize_fs_method(fs_method)
    n_snps = X_tr.shape[1]
    if method == "All_Unlinked":
        return np.arange(n_snps, dtype=np.int32)

    if pool_size is None or pool_size >= n_snps:
        pool_limit = n_snps
    else:
        if pool_size < target_k:
            print(
                f"  [!] pool_size ({pool_size}) < target_k ({target_k}); raising pool_limit to {target_k}.",
                flush=True,
            )
        pool_limit = min(n_snps, max(pool_size, target_k))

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
        return cand_idx

    X_pool = np.ascontiguousarray(X_tr[:, cand_idx], dtype=np.float64)

    if method == "L1_Lasso":
        params = copy.deepcopy(DEFAULT_FS_PARAMS["L1_Lasso"])
        params.update(fs_params or {})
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
        return cand_idx[order]

    if method == "SVM_RFE":
        params = copy.deepcopy(DEFAULT_FS_PARAMS["SVM_RFE"])
        params.update(fs_params or {})
        order = svm_rfe_rank(X_pool, y_tr, params, random_state=random_state)
        return cand_idx[order]

    raise ValueError(f"Unsupported FS method: {fs_method}")


def load_continent_matrix(sp):
    sp_l = sp.lower()
    if sp == "EAS":
        npz_path = "data/processed/eas_tier2/eas_60k_matrix.npz"
        bim_path = "data/processed/eas_tier2/eas_60k.bim"
    else:
        npz_path = f"data/processed/{sp_l}_tier2/{sp_l}_unlinked_matrix.npz"
        bim_path = f"data/processed/{sp_l}_tier2/{sp_l}_clean.bim"

    d = np.load(npz_path, allow_pickle=True)
    bim = pd.read_csv(bim_path, sep=r"\s+", header=None, names=["CHR", "SNP", "CM", "BP", "A1", "A2"])
    return d["X"], d["y"], d["snp_cols"], bim


def resolve_continent_configs(args):
    cfg_defaults = {}
    cfg_continents = {}
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)
        if "continents" in raw_cfg or "defaults" in raw_cfg:
            cfg_defaults = raw_cfg.get("defaults", {})
            cfg_continents = {k.upper(): v for k, v in raw_cfg.get("continents", {}).items()}
        else:
            cfg_continents = {k.upper(): v for k, v in raw_cfg.items()}

    cli_k_map = parse_kv_map(args.k_map, int)
    cli_fs_map = parse_kv_map(args.fs_map, str)
    cli_pool_map = parse_kv_map(args.pool_map, parse_pool_size)
    cli_global_fs_params = parse_json_arg(args.fs_params, "--fs-params")
    cli_fs_params_map = {
        k.upper(): v for k, v in parse_json_arg(args.fs_params_map, "--fs-params-map").items()
    }
    cli_fst_params_map = {
        k.upper(): v for k, v in parse_json_arg(args.fst_params_map, "--fst-params-map").items()
    }

    if args.pops:
        selected_pops = [p.strip().upper() for p in args.pops.split(",") if p.strip()]
    else:
        selected_pops = list(SUPERPOPS)

    resolved = {}
    for sp in selected_pops:
        sp_cfg = cfg_continents.get(sp, {})

        k_val = sp_cfg.get("k", cfg_defaults.get("k", DEFAULT_K_MAP[sp]))
        if sp in cli_k_map:
            k_val = cli_k_map[sp]

        fs_raw = sp_cfg.get("fs_method", cfg_defaults.get("fs_method", DEFAULT_FS_MAP[sp]))
        if sp in cli_fs_map:
            fs_raw = cli_fs_map[sp]
        fs_method = normalize_fs_method(fs_raw)

        if "pool_size" in sp_cfg:
            pool_size = parse_pool_size(sp_cfg["pool_size"])
        elif "pool_size" in cfg_defaults:
            pool_size = parse_pool_size(cfg_defaults["pool_size"])
        else:
            pool_size = DEFAULT_POOL_MAP[sp]
        if args.pool_size is not None:
            pool_size = parse_pool_size(args.pool_size)
        if sp in cli_pool_map:
            pool_size = cli_pool_map[sp]

        n_splits = int(
            args.n_splits
            if args.n_splits is not None
            else sp_cfg.get("n_splits", cfg_defaults.get("n_splits", DEFAULT_N_SPLITS))
        )
        random_state = int(
            args.random_state
            if args.random_state is not None
            else sp_cfg.get("random_state", cfg_defaults.get("random_state", DEFAULT_RANDOM_STATE))
        )

        fst_params = copy.deepcopy(DEFAULT_FST_PARAMS)
        fst_params.update(cfg_defaults.get("fst_params", {}))
        fst_params.update(sp_cfg.get("fst_params", {}))
        if args.fst_weight_power is not None:
            fst_params["weight_power"] = float(args.fst_weight_power)
        fst_params.update(cli_fst_params_map.get(sp, {}))

        fs_params = copy.deepcopy(DEFAULT_FS_PARAMS[fs_method])
        fs_params.update(sp_cfg.get("fs_params", {}))
        fs_params.update(cli_global_fs_params)
        fs_params.update(cli_fs_params_map.get(sp, {}))

        # Allow Fst keys passed inside fs_params for convenience
        for fk in list(fs_params.keys()):
            if fk in FST_KEYS:
                fst_params[fk] = fs_params.pop(fk)

        resolved[sp] = {
            "k": int(k_val),
            "fs_method": fs_method,
            "pool_size": pool_size,
            "fst_params": fst_params,
            "fs_params": fs_params,
            "n_splits": n_splits,
            "random_state": random_state,
        }

    return resolved


def export_for_continent(sp, mode, cfg, out_dir):
    t0 = time.time()
    X, y, snp_cols, bim = load_continent_matrix(sp)
    pops = sorted(list(np.unique(y)))
    pairs = [(pops[i], pops[j]) for i in range(len(pops)) for j in range(i + 1, len(pops))]

    fs_method = cfg["fs_method"]
    k_target = cfg["k"]
    pool_size = cfg["pool_size"]
    fst_params = cfg["fst_params"]
    fs_params = cfg["fs_params"]
    n_splits = cfg["n_splits"]
    random_state = cfg["random_state"]

    k_eff = X.shape[1] if fs_method == "All_Unlinked" else min(k_target, X.shape[1])
    pool_label = "ALL" if pool_size is None else str(pool_size)

    print(
        f"\n[{sp}] Mode={mode} | FS={fs_method} | Pool={pool_label} | k={k_eff} | Total SNPs={X.shape[1]}\n"
        f"      Fst={fst_params}\n      FS ={fs_params}",
        flush=True,
    )

    if mode == "plan_a":
        ranked_idx = rank_snps_on_split(
            X, y, pops, pairs, fs_method, k_eff, pool_size, fst_params, fs_params, random_state=random_state
        )
        selected_idx = ranked_idx[:k_eff]
        fold_freq = np.ones(len(selected_idx), dtype=int)
        mean_rank = np.arange(1, len(selected_idx) + 1, dtype=float)
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        n_snps = X.shape[1]
        freq_counts = np.zeros(n_snps, dtype=int)
        rank_sums = np.zeros(n_snps, dtype=float)

        for fold_i, (tr, _) in enumerate(cv.split(X, y), 1):
            ranked_fold = rank_snps_on_split(
                X[tr], y[tr], pops, pairs, fs_method, k_eff, pool_size, fst_params, fs_params, random_state=random_state
            )
            top_k_fold = ranked_fold[:k_eff]
            freq_counts[top_k_fold] += 1
            for r_pos, snp_i in enumerate(ranked_fold, 1):
                rank_sums[snp_i] += r_pos
            unranked_mask = np.ones(n_snps, dtype=bool)
            unranked_mask[ranked_fold] = False
            rank_sums[unranked_mask] += (len(ranked_fold) + 1000)
            print(f"  Fold {fold_i}/{n_splits} ranked.", flush=True)

        mean_ranks_all = rank_sums / float(n_splits)
        order_all = np.lexsort((mean_ranks_all, -freq_counts))
        selected_idx = order_all[:k_eff]
        fold_freq = freq_counts[selected_idx]
        mean_rank = np.round(mean_ranks_all[selected_idx], 2)

    clean_rsids = [str(snp_cols[i]).split("_")[0] for i in selected_idx]
    df_panel = pd.DataFrame({
        "Rank": np.arange(1, len(selected_idx) + 1),
        "SNP": clean_rsids,
        "CHR": bim.iloc[selected_idx]["CHR"].values,
        "BP": bim.iloc[selected_idx]["BP"].values,
        "A1": bim.iloc[selected_idx]["A1"].values,
        "A2": bim.iloc[selected_idx]["A2"].values,
        "Fold_Frequency": fold_freq,
        "Mean_Fold_Rank": mean_rank,
    })

    out_csv = os.path.join(out_dir, f"tier2_{sp.lower()}_k{k_eff}_snps.csv")
    df_panel.to_csv(out_csv, index=False)
    print(f"  [+] Saved {len(df_panel)} SNPs to {out_csv} ({time.time() - t0:.1f}s)", flush=True)
    return {
        "superpopulation": sp,
        "k": int(k_eff),
        "fs_method": fs_method,
        "pool_size": pool_size,
        "fst_params": fst_params,
        "fs_params": fs_params,
        "n_splits": n_splits,
        "random_state": random_state,
        "panel_csv": out_csv,
    }


def main():
    parser = argparse.ArgumentParser(description="Export Tier-2 optimal SNP panels (Weighted Fst + L1 + Geometric SVM-RFE).")
    parser.add_argument("--mode", choices=["plan_a", "plan_b"], required=True)
    parser.add_argument("--config", type=str, default="")
    parser.add_argument("--pops", type=str, default="")
    parser.add_argument("--k-map", type=str, default="")
    parser.add_argument("--fs-map", type=str, default="")
    parser.add_argument("--pool-size", type=str, default=None)
    parser.add_argument("--pool-map", type=str, default="")
    parser.add_argument("--fst-weight-power", type=float, default=None)
    parser.add_argument("--fst-params-map", type=str, default="")
    parser.add_argument("--fs-params", type=str, default="")
    parser.add_argument("--fs-params-map", type=str, default="")
    parser.add_argument("--n-splits", type=int, default=None)
    parser.add_argument("--random-state", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args()

    continent_configs = resolve_continent_configs(args)
    out_dir = args.out_dir or os.path.join("results", "panels_nested", args.mode)
    os.makedirs(out_dir, exist_ok=True)

    manifest = {"mode": args.mode, "continents": {}}
    for sp, cfg in continent_configs.items():
        manifest["continents"][sp] = export_for_continent(sp, args.mode, cfg, out_dir)

    manifest_path = os.path.join(out_dir, "panel_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[+] Export complete! Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()