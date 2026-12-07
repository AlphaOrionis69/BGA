#!/usr/bin/env python3
"""
export_nested_optimal_panels.py

Exports fixed Tier-2 SNP panels for each superpopulation using either:
  - Plan A (--mode plan_a): Fit the chosen feature selection method on 100% of samples
                            for each continent and select the top k SNPs.
  - Plan B (--mode plan_b): Consensus / Stability Selection across 5 Stratified folds:
                            run feature selection inside each fold's 80% training split,
                            rank SNPs by (fold_frequency DESC, mean_rank ASC), and export top k.

Note: These exported panels are for downstream production training, XAI, and external
validation ONLY. Generalization accuracy should be reported from the leak-free Nested CV
benchmark (results/tables/all_continents_nested_cv_best_by_k.csv).

Example usage:
  .venv/bin/python src/export_nested_optimal_panels.py --mode plan_a
  .venv/bin/python src/export_nested_optimal_panels.py --mode plan_b \\
      --k-map AFR:1000,AMR:1000,EAS:2000,EUR:5000,SAS:5000 \\
      --fs-map AFR:Pool12k_Pairwise_Fst,AMR:Pool12k_SVM_RFE,EAS:Pool12k_L1_Lasso,EUR:Pool12k_SVM_RFE,SAS:Pool12k_SVM_RFE
"""

import os
import json
import time
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.feature_selection import RFE

SUPERPOPS = ["AFR", "AMR", "EAS", "EUR", "SAS"]

# Sensible defaults balancing accuracy vs. panel size from all_continents_nested_cv_best_by_k.csv
DEFAULT_K_MAP = {"AFR": 1000, "AMR": 1000, "EAS": 2000, "EUR": 5000, "SAS": 5000}
DEFAULT_FS_MAP = {
    "AFR": "Pool12k_Pairwise_Fst",
    "AMR": "Pool12k_SVM_RFE",
    "EAS": "Pool12k_L1_Lasso",
    "EUR": "Pool12k_SVM_RFE",
    "SAS": "Pool12k_SVM_RFE",
}


def parse_kv_map(raw_str, defaults, val_cast=str):
    out = dict(defaults)
    if not raw_str:
        return out
    for item in raw_str.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split(":", 1)
        out[k.strip().upper()] = val_cast(v.strip())
    return out


def stratified_pairwise_fst_order(X_tr, y_tr, pops, pairs, limit=12000):
    """Rank SNPs by stratified round-robin pairwise Fst on given samples."""
    freqs = {p: np.mean(X_tr[y_tr == p], axis=0) / 2.0 for p in pops}
    pair_orders = []
    for p1, p2 in pairs:
        f1, f2 = freqs[p1], freqs[p2]
        p_bar = (f1 + f2) / 2.0
        denom = 4.0 * p_bar * (1.0 - p_bar)
        fst = np.zeros_like(f1)
        v = denom > 1e-5
        fst[v] = ((f1[v] - f2[v]) ** 2) / denom[v]
        pair_orders.append(np.argsort(-fst))

    seen = set()
    ordered = []
    n_snps = X_tr.shape[1]
    for rank_i in range(n_snps):
        for p_ord in pair_orders:
            idx = int(p_ord[rank_i])
            if idx not in seen:
                seen.add(idx)
                ordered.append(idx)
        if len(ordered) >= limit:
            break
    return np.array(ordered[:limit], dtype=np.int32)


def rank_snps_on_split(X_tr, y_tr, pops, pairs, fs_method, target_k):
    """Return full ranked SNP indices (within X_tr columns) for the given fs_method."""
    if fs_method == "All_Unlinked":
        return np.arange(X_tr.shape[1], dtype=np.int32)

    pool_limit = max(12000, target_k)
    cand_idx = stratified_pairwise_fst_order(X_tr, y_tr, pops, pairs, limit=pool_limit)

    if fs_method == "Pool12k_Pairwise_Fst":
        return cand_idx

    X_pool = X_tr[:, cand_idx]
    if fs_method == "Pool12k_L1_Lasso":
        l1 = LogisticRegression(solver="saga", l1_ratio=1.0, C=0.35, max_iter=80, tol=1e-2, random_state=42)
        l1.fit(X_pool, y_tr)
        order = np.argsort(-np.sum(np.abs(l1.coef_), axis=0))
        return cand_idx[order]

    if fs_method == "Pool12k_SVM_RFE":
        step = max(200, len(cand_idx) // 12)
        rfe = RFE(
            estimator=LinearSVC(C=0.05, random_state=42, max_iter=1000),
            n_features_to_select=min(100, target_k),
            step=step,
        )
        rfe.fit(X_pool, y_tr)
        order = np.argsort(rfe.ranking_)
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


def export_for_continent(sp, mode, k_target, fs_method, out_dir):
    t0 = time.time()
    X, y, snp_cols, bim = load_continent_matrix(sp)
    pops = sorted(list(np.unique(y)))
    pairs = [(pops[i], pops[j]) for i in range(len(pops)) for j in range(i + 1, len(pops))]
    k_eff = X.shape[1] if fs_method == "All_Unlinked" else min(k_target, X.shape[1])

    print(f"\n[{sp}] Mode={mode} | FS={fs_method} | k={k_eff} | Total SNPs={X.shape[1]}", flush=True)

    if mode == "plan_a":
        ranked_idx = rank_snps_on_split(X, y, pops, pairs, fs_method, k_eff)
        selected_idx = ranked_idx[:k_eff]
        fold_freq = np.ones(len(selected_idx), dtype=int)
        mean_rank = np.arange(1, len(selected_idx) + 1, dtype=float)
    else:
        # Plan B: 5-Fold Consensus / Stability Selection
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        n_snps = X.shape[1]
        freq_counts = np.zeros(n_snps, dtype=int)
        rank_sums = np.zeros(n_snps, dtype=float)

        for fold_i, (tr, _) in enumerate(cv.split(X, y), 1):
            ranked_fold = rank_snps_on_split(X[tr], y[tr], pops, pairs, fs_method, k_eff)
            top_k_fold = ranked_fold[:k_eff]
            freq_counts[top_k_fold] += 1
            for r_pos, snp_i in enumerate(ranked_fold, 1):
                rank_sums[snp_i] += r_pos
            # Penalize SNPs not in candidate pool so they sort after ranked SNPs
            unranked_mask = np.ones(n_snps, dtype=bool)
            unranked_mask[ranked_fold] = False
            rank_sums[unranked_mask] += (len(ranked_fold) + 1000)
            print(f"  Fold {fold_i}/5 ranked.", flush=True)

        mean_ranks_all = rank_sums / 5.0
        # Sort by highest fold frequency, then lowest average rank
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
        "panel_csv": out_csv,
    }


def main():
    parser = argparse.ArgumentParser(description="Export Tier-2 optimal SNP panels using Plan A or Plan B.")
    parser.add_argument("--mode", choices=["plan_a", "plan_b"], required=True, help="plan_a (100%% fit) or plan_b (5-fold consensus)")
    parser.add_argument("--k-map", type=str, default="", help="Comma-separated SP:k, e.g. AFR:1000,AMR:1000,EAS:2000,EUR:5000,SAS:5000")
    parser.add_argument("--fs-map", type=str, default="", help="Comma-separated SP:FS_Method")
    parser.add_argument("--out-dir", type=str, default="", help="Output directory (defaults to results/panels_nested/{mode})")
    args = parser.parse_args()

    k_map = parse_kv_map(args.k_map, DEFAULT_K_MAP, int)
    fs_map = parse_kv_map(args.fs_map, DEFAULT_FS_MAP, str)
    out_dir = args.out_dir or os.path.join("results", "panels_nested", args.mode)
    os.makedirs(out_dir, exist_ok=True)

    manifest = {"mode": args.mode, "continents": {}}
    for sp in SUPERPOPS:
        info = export_for_continent(sp, args.mode, k_map[sp], fs_map[sp], out_dir)
        manifest["continents"][sp] = info

    manifest_path = os.path.join(out_dir, "panel_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[+] Export complete! Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
