#!/usr/bin/env python3
"""
export_unified_best_snps.py

Standardizes and exports the Top 100 optimal SNP panels for all 5 superpopulations:
  1. EAS (expanded from 50 to 100 SNPs using the optimal M_pair=30, SVM-RFE ranking)
  2. EUR (Top 100 SNPs)
  3. SAS (Top 100 SNPs)
  4. AMR (Top 100 SNPs)
  5. AFR (Top 100 SNPs)

Generates:
  - results/tables/tier2_eas_optimal_panel_snps.csv (100 rows, standardized columns)
  - results/tables/tier2_eur_optimal_panel_snps.csv (100 rows, standardized columns)
  - results/tables/tier2_sas_optimal_panel_snps.csv (100 rows, standardized columns)
  - results/tables/tier2_amr_optimal_panel_snps.csv (100 rows, standardized columns)
  - results/tables/tier2_afr_optimal_panel_snps.csv (100 rows, standardized columns)
  - results/tables/tier2_all_continents_best_snps_top100.csv (500 rows, consolidated master table)
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.svm import LinearSVC

os.makedirs("results/tables", exist_ok=True)

superpops = ["EAS", "EUR", "SAS", "AMR", "AFR"]

master_records = []

for sp in superpops:
    sp_lower = sp.lower()
    print(f"\nProcessing Top 100 SNPs for {sp}...")
    
    # 1. Load matrix
    if sp == "EAS":
        matrix_path = "data/processed/eas_tier2/eas_60k_matrix.npz"
        bim_path = "data/processed/eas_tier2/eas_60k.bim"
        opt_m = 30
    else:
        matrix_path = f"data/processed/{sp_lower}_tier2/{sp_lower}_unlinked_matrix.npz"
        bim_path = f"data/processed/{sp_lower}_tier2/{sp_lower}_clean.bim"
        opt_m = 40 if sp == "EUR" else (50 if sp == "SAS" else (30 if sp == "AMR" else 20))
        
    data = np.load(matrix_path, allow_pickle=True)
    X = data['X']
    y = data['y']
    snp_cols = data['snp_cols']
    pops = sorted(list(np.unique(y)))
    
    bim = pd.read_csv(bim_path, sep=r'\s+', header=None, names=['CHR', 'SNP', 'CM', 'BP', 'A1', 'A2'])
    
    # Check if bim matches snp_cols directly or via stripping
    if sp == "EAS":
        stripped_cols = [s.split('_')[0] for s in snp_cols]
        bim_map = dict(zip(bim['SNP'], bim.index))
        bim_indices = [bim_map[s] for s in stripped_cols]
        bim_aligned = bim.iloc[bim_indices].reset_index(drop=True)
    else:
        bim_aligned = bim
        
    # Compute allele frequencies
    freqs = {p: np.mean(X[y == p, :], axis=0) / 2.0 for p in pops}
    
    # Pairwise Fst
    pairs = []
    for i in range(len(pops)):
        for j in range(i + 1, len(pops)):
            pairs.append((pops[i], pops[j]))
            
    pairwise_fst = {}
    for p1, p2 in pairs:
        pair_name = f"{p1}_vs_{p2}"
        f1 = freqs[p1]
        f2 = freqs[p2]
        p_bar = (f1 + f2) / 2.0
        denom = 4.0 * p_bar * (1.0 - p_bar)
        valid = denom > 1e-5
        fst = np.zeros_like(f1)
        fst[valid] = ((f1[valid] - f2[valid]) ** 2) / denom[valid]
        pairwise_fst[pair_name] = fst
        
    global_p_bar = np.mean([freqs[p] for p in pops], axis=0)
    global_var = np.mean([(freqs[p] - global_p_bar) ** 2 for p in pops], axis=0)
    global_denom = global_p_bar * (1.0 - global_p_bar) + 1e-6
    global_fst = global_var / global_denom
    
    # Candidate pool
    pair_ranked_indices = {p: np.argsort(-fst) for p, fst in pairwise_fst.items()}
    global_ranked_indices = np.argsort(-global_fst)
    
    cand_set = set()
    for p_name, ranked in pair_ranked_indices.items():
        cand_set.update(ranked[:opt_m])
    m_glob = int(opt_m * (1.5 if sp == "AFR" else 1.4))
    cand_set.update(global_ranked_indices[:m_glob])
    cand_list = sorted(list(cand_set))
    
    X_pool = X[:, cand_list]
    print(f"  {sp}: Candidate pool M_pair={opt_m} has {len(cand_list)} SNPs.")
    
    # Run SVM-RFE to get ranked Top 100
    svc_base = LinearSVC(C=0.1, random_state=42, max_iter=2000)
    rfe = RFE(estimator=svc_base, n_features_to_select=20, step=max(5, len(cand_list) // 25))
    rfe.fit(X_pool, y)
    rfe_ranking = np.argsort(rfe.ranking_)
    
    top100_cand_idx = rfe_ranking[:100]
    top100_global_idx = [cand_list[i] for i in top100_cand_idx]
    
    # Build per-continent dataframe
    df_sp = pd.DataFrame()
    df_sp['Rank'] = np.arange(1, 101)
    df_sp['SNP'] = bim_aligned.iloc[top100_global_idx]['SNP'].values
    df_sp['CHR'] = bim_aligned.iloc[top100_global_idx]['CHR'].values
    df_sp['BP'] = bim_aligned.iloc[top100_global_idx]['BP'].values
    df_sp['A1'] = bim_aligned.iloc[top100_global_idx]['A1'].values
    df_sp['A2'] = bim_aligned.iloc[top100_global_idx]['A2'].values
    df_sp['Global_Fst'] = np.round(global_fst[top100_global_idx], 5)
    
    # Find max differentiating pair for each SNP
    max_pair_names = []
    max_pair_fsts = []
    for g_idx in top100_global_idx:
        best_p = None
        best_f = -1.0
        for p_name, f_arr in pairwise_fst.items():
            if f_arr[g_idx] > best_f:
                best_f = f_arr[g_idx]
                best_p = p_name
        max_pair_names.append(best_p)
        max_pair_fsts.append(np.round(best_f, 5))
        
    df_sp['Max_Differentiating_Pair'] = max_pair_names
    df_sp['Max_Pairwise_Fst'] = max_pair_fsts
    
    # Add population frequencies
    for p in pops:
        df_sp[f"Freq_{p}"] = np.round(freqs[p][top100_global_idx], 4)
        
    # Save per-continent CSV
    sp_csv = f"results/tables/tier2_{sp_lower}_optimal_panel_snps.csv"
    df_sp.to_csv(sp_csv, index=False)
    print(f"  Saved {len(df_sp)} SNPs to {sp_csv}")
    
    # Add to master records
    for _, row in df_sp.iterrows():
        freq_dict = {p: row[f"Freq_{p}"] for p in pops}
        master_records.append({
            "Superpopulation": sp,
            "Rank": row["Rank"],
            "SNP": row["SNP"],
            "CHR": row["CHR"],
            "BP": row["BP"],
            "A1": row["A1"],
            "A2": row["A2"],
            "Global_Fst": row["Global_Fst"],
            "Max_Differentiating_Pair": row["Max_Differentiating_Pair"],
            "Max_Pairwise_Fst": row["Max_Pairwise_Fst"],
            "Allele_Frequencies_JSON": json.dumps(freq_dict)
        })

df_master = pd.DataFrame(master_records)
master_csv = "results/tables/tier2_all_continents_best_snps_top100.csv"
df_master.to_csv(master_csv, index=False)
print(f"\nSaved consolidated master table with {len(df_master)} SNPs to {master_csv}")
print("Done!")
