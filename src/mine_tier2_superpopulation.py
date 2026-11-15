#!/usr/bin/env python3
"""
mine_tier2_superpopulation.py

Universal From-Scratch AISNP Mining, Candidate Pool Ablation, and Machine Learning Benchmark
for Tier-2 Intra-Continental Differentiation in any 1000 Genomes Superpopulation
(EUR, AFR, SAS, AMR, EAS).

Usage:
    python3 src/mine_tier2_superpopulation.py --superpop EUR
    python3 src/mine_tier2_superpopulation.py --superpop AFR
    python3 src/mine_tier2_superpopulation.py --superpop SAS
    python3 src/mine_tier2_superpopulation.py --superpop AMR
"""

import os
import sys
import time
import argparse
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, recall_score, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE

# Setup argument parser
parser = argparse.ArgumentParser(description="Tier-2 AISNP Mining Pipeline for 1000 Genomes Superpopulations")
parser.add_argument("--superpop", type=str, required=True, choices=["EUR", "AFR", "SAS", "AMR", "EAS"],
                    help="Target superpopulation to mine and benchmark")
parser.add_argument("--plink", type=str, default="/home/geuse/bin/plink", help="Path to PLINK binary")
parser.add_argument("--data-raw", type=str, default="data/raw", help="Directory of raw 1000G PLINK data")
parser.add_argument("--data-proc", type=str, default="data/processed", help="Directory for processed data")
parser.add_argument("--results-dir", type=str, default="results", help="Directory for outputs")
parser.add_argument("--skip-qc", action="store_true", help="Skip PLINK QC if matrix .npz exists")
args = parser.parse_args()

superpop = args.superpop.upper()
superpop_lower = superpop.lower()
proc_dir = os.path.join(args.data_proc, f"{superpop_lower}_tier2")
tables_dir = os.path.join(args.results_dir, "tables")
figures_dir = os.path.join(args.results_dir, "figures")

os.makedirs(proc_dir, exist_ok=True)
os.makedirs(tables_dir, exist_ok=True)
os.makedirs(figures_dir, exist_ok=True)

print("=" * 80)
print(f"TIER 2 AISNP FROM-SCRATCH MINING PIPELINE: {superpop}")
print("=" * 80)

# -----------------------------------------------------------------------------
# 1. Check Raw Data & Sample Mapping
# -----------------------------------------------------------------------------
raw_dir = os.path.join(args.data_raw, f"1000G_{superpop}")
bed_path = os.path.join(raw_dir, f"1000G_{superpop}.bed")
fam_path = os.path.join(raw_dir, f"1000G_{superpop}.fam")
bim_path = os.path.join(raw_dir, f"1000G_{superpop}.bim")

if not os.path.exists(bim_path):
    # Link to EAS bim if available
    eas_bim = "data/raw/1000G_EAS/1000G_EAS.bim"
    if os.path.exists(eas_bim):
        os.symlink(os.path.abspath(eas_bim), bim_path)
        print(f"Linked {bim_path} -> {eas_bim}")

for p in [bed_path, fam_path, bim_path]:
    if not os.path.exists(p):
        sys.exit(f"Error: Missing required file {p}. Please ensure it is downloaded.")

# Read metadata mapping
meta_file = "forensic-ancestry-benchmark/metadata/1000g_sample_panel.tsv"
df_meta = pd.read_csv(meta_file, sep="\t")
pop_map = dict(zip(df_meta['sample'], df_meta['pop']))

# Read FAM file and write cluster mapping
fam = pd.read_csv(fam_path, sep=r'\s+', header=None, names=['FID', 'IID', 'PID', 'MID', 'SEX', 'PHENO'])
cluster_rows = []
for _, row in fam.iterrows():
    iid = str(row['IID'])
    pop = pop_map.get(iid, "UNKNOWN")
    cluster_rows.append(f"{row['FID']} {iid} {pop}")

clusters_file = os.path.join(proc_dir, f"{superpop_lower}_pop_clusters.txt")
with open(clusters_file, 'w') as f:
    f.write("\n".join(cluster_rows) + "\n")

pop_counts = pd.Series([r.split()[-1] for r in cluster_rows]).value_counts().to_dict()
print(f"Loaded {len(fam)} individuals in {superpop}. Populations: {pop_counts}")

# -----------------------------------------------------------------------------
# 2. PLINK Quality Control & LD Pruning
# -----------------------------------------------------------------------------
matrix_npz = os.path.join(proc_dir, f"{superpop_lower}_unlinked_matrix.npz")
clean_bim = os.path.join(proc_dir, f"{superpop_lower}_clean.bim")

if not os.path.exists(matrix_npz) or not args.skip_qc:
    print("\n[Step 1/5] Running PLINK QC and LD Pruning (MAF >= 0.05, HWE >= 1e-5, r2 < 0.1)...")
    
    # 2.1 LD Pruning
    prune_prefix = os.path.join(proc_dir, "ld_pruned")
    cmd_prune = [
        args.plink, "--bfile", os.path.join(raw_dir, f"1000G_{superpop}"),
        "--maf", "0.05",
        "--hwe", "1e-5",
        "--indep-pairwise", "50", "5", "0.1",
        "--out", prune_prefix
    ]
    t0 = time.time()
    res = subprocess.run(cmd_prune, capture_output=True, text=True)
    if res.returncode != 0:
        print("PLINK Prune Error:", res.stderr)
        sys.exit(1)
    
    prune_in = f"{prune_prefix}.prune.in"
    with open(prune_in) as f:
        n_unlinked = sum(1 for _ in f)
    print(f"  Retained {n_unlinked:,} unlinked SNPs in {time.time() - t0:.1f}s.")
    
    # 2.2 Extract clean dataset
    clean_prefix = os.path.join(proc_dir, f"{superpop_lower}_clean")
    cmd_extract = [
        args.plink, "--bfile", os.path.join(raw_dir, f"1000G_{superpop}"),
        "--extract", prune_in,
        "--make-bed",
        "--out", clean_prefix
    ]
    subprocess.run(cmd_extract, capture_output=True, check=True)
    
    # 2.3 Recode to 0/1/2 additive dosage
    raw_prefix = os.path.join(proc_dir, f"{superpop_lower}_clean_raw")
    cmd_recode = [
        args.plink, "--bfile", clean_prefix,
        "--recode", "A",
        "--out", raw_prefix
    ]
    subprocess.run(cmd_recode, capture_output=True, check=True)
    
    # 2.4 Parse RAW into NumPy matrix
    print("  Converting dosage .raw file into compressed matrix...")
    raw_file = f"{raw_prefix}.raw"
    df_raw = pd.read_csv(raw_file, sep=r'\s+')
    
    meta_cols = ['FID', 'IID', 'PAT', 'MAT', 'SEX', 'PHENOTYPE']
    snp_cols = np.array([c for c in df_raw.columns if c not in meta_cols])
    X = df_raw[snp_cols].values.astype(np.float32)
    iids = df_raw['IID'].astype(str).values
    y = np.array([pop_map.get(iid, "UNK") for iid in iids])
    
    # Impute missing values with column mean
    col_means = np.nanmean(X, axis=0)
    col_means = np.nan_to_num(col_means, nan=0.0)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(col_means, inds[1])
    
    # Save NPZ
    np.savez_compressed(matrix_npz, X=X, y=y, snp_cols=snp_cols, iids=iids)
    print(f"  Saved clean matrix {X.shape} to {matrix_npz}")
    
    # Remove large .raw file to save disk space
    if os.path.exists(raw_file):
        os.remove(raw_file)
else:
    print(f"\n[Step 1/5] Loading existing processed matrix {matrix_npz}...")
    data = np.load(matrix_npz, allow_pickle=True)
    X = data['X']
    y = data['y']
    snp_cols = data['snp_cols']
    iids = data['iids']

# Load BIM file for annotations
bim = pd.read_csv(clean_bim, sep=r'\s+', header=None, names=['CHR', 'SNP', 'CM', 'BP', 'A1', 'A2'])
pops = np.unique(y)
print(f"Genotype matrix ready: {X.shape[0]} samples, {X.shape[1]} unlinked SNPs, {len(pops)} populations: {pops}")

# -----------------------------------------------------------------------------
# 3. Vectorized Pairwise Divergence Screening (Fst, delta, In)
# -----------------------------------------------------------------------------
print("\n[Step 2/5] Computing vectorized pairwise population differentiation...")
freqs = {p: np.mean(X[y == p, :], axis=0) / 2.0 for p in pops}

pairs = []
for i in range(len(pops)):
    for j in range(i + 1, len(pops)):
        pairs.append((pops[i], pops[j]))

print(f"Formed {len(pairs)} pairwise contrast comparisons.")

pairwise_fst = {}
pairwise_delta = {}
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
    pairwise_delta[pair_name] = np.abs(f1 - f2)

# Global Fst
global_p_bar = np.mean([freqs[p] for p in pops], axis=0)
global_var = np.mean([(freqs[p] - global_p_bar) ** 2 for p in pops], axis=0)
global_denom = global_p_bar * (1.0 - global_p_bar) + 1e-6
global_fst = global_var / global_denom

# Print top pairwise SNPs
print(f"\n{'Contrast':<15} {'Top SNP':<15} {'Chr:Pos':<18} {'Fst':<8} {'Delta':<8}")
print("-" * 68)
pair_ranked_indices = {}
for p1, p2 in pairs:
    pair_name = f"{p1}_vs_{p2}"
    fst_arr = pairwise_fst[pair_name]
    ranked = np.argsort(-fst_arr)
    pair_ranked_indices[pair_name] = ranked
    best_idx = ranked[0]
    snp_name = bim.iloc[best_idx]['SNP']
    chr_pos = f"Chr{bim.iloc[best_idx]['CHR']}:{bim.iloc[best_idx]['BP']}"
    print(f"{pair_name:<15} {snp_name:<15} {chr_pos:<18} {fst_arr[best_idx]:<8.4f} {pairwise_delta[pair_name][best_idx]:<8.4f}")

global_ranked_indices = np.argsort(-global_fst)

# -----------------------------------------------------------------------------
# 4. Multi-k Candidate Pool Ablation Benchmark
# -----------------------------------------------------------------------------
print("\n[Step 3/5] Running systematic Candidate Pool Ablation (M_pair vs k)...")

# Choose M_pair grid according to number of pairs
if len(pairs) > 15:  # e.g., AFR (21 pairs)
    m_grid = [10, 15, 20, 25, 30]
    m_default = 20
elif len(pairs) < 8:  # e.g., AMR (6 pairs)
    m_grid = [20, 30, 40, 50, 60]
    m_default = 40
else:  # e.g., EUR, SAS (10 pairs)
    m_grid = [15, 20, 25, 30, 35, 40, 50]
    m_default = 35

k_grid = [20, 30, 50, 75, 100]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

ablation_records = []

for m in m_grid:
    # Build candidate pool
    cand_set = set()
    for pair_name, ranked in pair_ranked_indices.items():
        cand_set.update(ranked[:m])
    cand_set.update(global_ranked_indices[:m])
    cand_list = sorted(list(cand_set))
    pool_size = len(cand_list)
    X_pool = X[:, cand_list]
    
    print(f"  M_pair = {m:2d} | Candidate Pool = {pool_size} SNPs")
    
    # Ranking Method 1: SVM-RFE
    svc_base = LinearSVC(C=0.1, random_state=42, max_iter=2000)
    step = max(5, int(pool_size / 25))
    rfe = RFE(estimator=svc_base, n_features_to_select=min(k_grid), step=step)
    rfe.fit(X_pool, y)
    rfe_ranking = np.argsort(rfe.ranking_)
    
    # Ranking Method 2: L1-Lasso
    l1_lr = LogisticRegression(solver='saga', l1_ratio=1.0, penalty='elasticnet', C=0.35, max_iter=1000, random_state=42)
    l1_lr.fit(X_pool, y)
    l1_ranking = np.argsort(-np.sum(np.abs(l1_lr.coef_), axis=0))
    
    # Ranking Method 3: Pairwise-Fst Stratified
    def select_pw_fst(k_target):
        per_pair = max(1, int(np.ceil(k_target / len(pairs))))
        sel = set()
        for p_name in pairwise_fst:
            f_arr = pairwise_fst[p_name][cand_list]
            ord_c = np.argsort(-f_arr)
            added = 0
            for idx in ord_c:
                if idx not in sel:
                    sel.add(idx)
                    added += 1
                    if added >= per_pair or len(sel) >= k_target:
                        break
                if len(sel) >= k_target:
                    break
            if len(sel) >= k_target:
                break
        if len(sel) < k_target:
            g_arr = global_fst[cand_list]
            rem = [i for i in np.argsort(-g_arr) if i not in sel]
            sel.update(rem[:k_target - len(sel)])
        return sorted(list(sel))[:k_target]

    fs_dict = {
        "SVM-RFE": lambda k: rfe_ranking[:min(k, pool_size)],
        "L1-Lasso": lambda k: l1_ranking[:min(k, pool_size)],
        "Pairwise-Fst": lambda k: select_pw_fst(min(k, pool_size))
    }
    
    for fs_name, selector in fs_dict.items():
        for k in k_grid:
            if k > pool_size:
                continue
            sel_idx = selector(k)
            actual_k = len(sel_idx)
            X_sub = X_pool[:, sel_idx]
            
            svm_accs, svm_f1s = [], []
            lr_accs, lr_f1s = [], []
            for tr_idx, te_idx in cv.split(X_sub, y):
                clf_svm = LinearSVC(C=0.2, random_state=42, max_iter=2000)
                clf_svm.fit(X_sub[tr_idx], y[tr_idx])
                p_s = clf_svm.predict(X_sub[te_idx])
                svm_accs.append(accuracy_score(y[te_idx], p_s))
                svm_f1s.append(f1_score(y[te_idx], p_s, average='macro'))
                
                clf_lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
                clf_lr.fit(X_sub[tr_idx], y[tr_idx])
                p_l = clf_lr.predict(X_sub[te_idx])
                lr_accs.append(accuracy_score(y[te_idx], p_l))
                lr_f1s.append(f1_score(y[te_idx], p_l, average='macro'))
            
            ablation_records.append({
                "Superpop": superpop,
                "M_pair": m,
                "Pool_Size": pool_size,
                "FS_Method": fs_name,
                "k_Panel": actual_k,
                "SVM_Acc_Mean": np.mean(svm_accs) * 100,
                "SVM_Acc_Std": np.std(svm_accs) * 100,
                "SVM_F1_Mean": np.mean(svm_f1s) * 100,
                "LR_Acc_Mean": np.mean(lr_accs) * 100,
                "LR_Acc_Std": np.std(lr_accs) * 100,
                "LR_F1_Mean": np.mean(lr_f1s) * 100
            })

df_ablation = pd.DataFrame(ablation_records)
ablation_csv = os.path.join(tables_dir, f"tier2_{superpop_lower}_candidate_pool_ablation.csv")
df_ablation.to_csv(ablation_csv, index=False)
print(f"Saved ablation table to {ablation_csv}")

# Plot Ablation Figure
sns.set_theme(style="whitegrid", font="sans-serif")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sub_rfe = df_ablation[df_ablation['FS_Method'] == 'SVM-RFE']
palette_k = {20: "#1f77b4", 30: "#ff7f0e", 50: "#2ca02c", 75: "#d62728", 100: "#9467bd"}
markers_k = {20: "o", 30: "s", 50: "^", 75: "D", 100: "p"}

for k in k_grid:
    k_df = sub_rfe[sub_rfe['k_Panel'] == k]
    axes[0].plot(k_df['M_pair'], k_df['SVM_Acc_Mean'], marker=markers_k[k], label=f"k = {k} SNPs", color=palette_k[k], linewidth=2.2)

axes[0].axvline(x=m_default, color='black', linestyle='--', linewidth=1.5, label=f"Selected M_pair = {m_default}")
axes[0].set_title(f"({superpop}) SVM-RFE Accuracy vs M_pair across Panel Sizes (k)", fontsize=12, fontweight='bold')
axes[0].set_xlabel("Number of Top Pairwise SNPs per Contrast (M_pair)", fontsize=10, fontweight='bold')
axes[0].set_ylabel("Linear SVM Accuracy (%)", fontsize=10, fontweight='bold')
axes[0].set_xticks(m_grid)
axes[0].legend(loc="lower right", frameon=True)

# Method comparison at k = 50
method_colors = {"SVM-RFE": "#1f77b4", "L1-Lasso": "#2ca02c", "Pairwise-Fst": "#ff7f0e"}
for m_name in method_colors.keys():
    m_df = df_ablation[(df_ablation['FS_Method'] == m_name) & (df_ablation['k_Panel'] == 50)]
    axes[1].plot(m_df['M_pair'], m_df['SVM_Acc_Mean'], marker='o', label=f"{m_name}", color=method_colors[m_name], linewidth=2.2)

axes[1].axvline(x=m_default, color='black', linestyle='--', linewidth=1.5, label=f"Selected M_pair = {m_default}")
axes[1].set_title(f"({superpop}) Feature Selection Methods at k = 50 SNPs", fontsize=12, fontweight='bold')
axes[1].set_xlabel("Number of Top Pairwise SNPs per Contrast (M_pair)", fontsize=10, fontweight='bold')
axes[1].set_ylabel("Linear SVM Accuracy (%)", fontsize=10, fontweight='bold')
axes[1].set_xticks(m_grid)
axes[1].legend(loc="lower right", frameon=True)

plt.tight_layout()
ablation_png = os.path.join(figures_dir, f"tier2_{superpop_lower}_candidate_pool_ablation.png")
plt.savefig(ablation_png, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved ablation figure to {ablation_png}")

# -----------------------------------------------------------------------------
# 5. Extract Optimal Panels & Full Multi-Classifier Benchmark
# -----------------------------------------------------------------------------
print(f"\n[Step 4/5] Extracting optimal panels using M_pair = {m_default} and benchmarking...")

opt_cand_set = set()
for pair_name, ranked in pair_ranked_indices.items():
    opt_cand_set.update(ranked[:m_default])
opt_cand_set.update(global_ranked_indices[:m_default])
opt_cand_list = sorted(list(opt_cand_set))
X_opt_pool = X[:, opt_cand_list]

# Run RFE on optimal candidate pool
svc_base = LinearSVC(C=0.1, random_state=42, max_iter=2000)
rfe = RFE(estimator=svc_base, n_features_to_select=20, step=10)
rfe.fit(X_opt_pool, y)
opt_rfe_rank = np.argsort(rfe.ranking_)

# Export Top 100 Optimal SNPs list
top100_pool_indices = opt_rfe_rank[:100]
top100_global_indices = [opt_cand_list[i] for i in top100_pool_indices]
df_top_snps = bim.iloc[top100_global_indices].copy().reset_index(drop=True)
df_top_snps['Rank'] = np.arange(1, len(df_top_snps) + 1)
df_top_snps['Global_Fst'] = global_fst[top100_global_indices]

for p in pops:
    df_top_snps[f"Freq_{p}"] = freqs[p][top100_global_indices]

panel_snps_csv = os.path.join(tables_dir, f"tier2_{superpop_lower}_optimal_panel_snps.csv")
df_top_snps.to_csv(panel_snps_csv, index=False)
print(f"Saved optimal SNP panel annotations to {panel_snps_csv}")

# Full Benchmark across k in [20, 30, 40, 50, 75, 100]
eval_k_list = [20, 30, 40, 50, 75, 100]
classifiers = {
    "Logistic_Regression": lambda: LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    "Linear_SVM": lambda: LinearSVC(C=0.2, random_state=42, max_iter=2000),
    "Random_Forest": lambda: RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
}

benchmark_rows = []

# 5.1 Random 50 SNPs Baseline
np.random.seed(42)
rand_indices = np.random.choice(X.shape[1], 50, replace=False)
X_rand = X[:, rand_indices]
for clf_name, clf_builder in classifiers.items():
    r_accs, r_f1s = [], []
    r_recalls = {p: [] for p in pops}
    for tr, te in cv.split(X_rand, y):
        clf = clf_builder()
        clf.fit(X_rand[tr], y[tr])
        preds = clf.predict(X_rand[te])
        r_accs.append(accuracy_score(y[te], preds))
        r_f1s.append(f1_score(y[te], preds, average='macro'))
        rec_arr = recall_score(y[te], preds, labels=pops, average=None)
        for p_i, p in enumerate(pops):
            r_recalls[p].append(rec_arr[p_i])
    row = {
        "Superpop": superpop,
        "Method": "Baseline_Random_GenomeWide",
        "k_SNPs": 50,
        "Classifier": clf_name,
        "Accuracy_Mean": np.mean(r_accs) * 100,
        "Accuracy_Std": np.std(r_accs) * 100,
        "Macro_F1_Mean": np.mean(r_f1s) * 100
    }
    for p in pops:
        row[f"Recall_{p}"] = np.mean(r_recalls[p]) * 100
    benchmark_rows.append(row)

# 5.2 Mined Panels
for k in eval_k_list:
    if k > len(opt_rfe_rank):
        continue
    sel_sub = opt_rfe_rank[:k]
    X_k = X_opt_pool[:, sel_sub]
    
    for clf_name, clf_builder in classifiers.items():
        k_accs, k_f1s, k_baccs = [], [], []
        k_recalls = {p: [] for p in pops}
        for tr, te in cv.split(X_k, y):
            clf = clf_builder()
            clf.fit(X_k[tr], y[tr])
            preds = clf.predict(X_k[te])
            k_accs.append(accuracy_score(y[te], preds))
            k_f1s.append(f1_score(y[te], preds, average='macro'))
            rec_arr = recall_score(y[te], preds, labels=pops, average=None)
            for p_i, p in enumerate(pops):
                k_recalls[p].append(rec_arr[p_i])
        
        row = {
            "Superpop": superpop,
            "Method": "Mined_SVM_RFE",
            "k_SNPs": k,
            "Classifier": clf_name,
            "Accuracy_Mean": np.mean(k_accs) * 100,
            "Accuracy_Std": np.std(k_accs) * 100,
            "Macro_F1_Mean": np.mean(k_f1s) * 100
        }
        for p in pops:
            row[f"Recall_{p}"] = np.mean(k_recalls[p]) * 100
        benchmark_rows.append(row)

df_benchmark = pd.DataFrame(benchmark_rows)
bench_csv = os.path.join(tables_dir, f"tier2_{superpop_lower}_mined_snps_benchmark.csv")
df_benchmark.to_csv(bench_csv, index=False)
print(f"Saved benchmark results to {bench_csv}")

# -----------------------------------------------------------------------------
# 6. Generate Publication-Quality Benchmark Figures
# -----------------------------------------------------------------------------
print("\n[Step 5/5] Generating publication figures (Accuracy vs k, Confusion Matrix, PCA)...")

# Figure 1: Accuracy vs k
plt.figure(figsize=(9, 6))
sub_bench = df_benchmark[df_benchmark['Method'] == 'Mined_SVM_RFE']
for clf_name, col in zip(["Linear_SVM", "Logistic_Regression", "Random_Forest"], ["#1f77b4", "#2ca02c", "#ff7f0e"]):
    c_df = sub_bench[sub_bench['Classifier'] == clf_name]
    plt.plot(c_df['k_SNPs'], c_df['Accuracy_Mean'], marker='o', linewidth=2.4, label=clf_name, color=col)
    plt.fill_between(c_df['k_SNPs'], c_df['Accuracy_Mean'] - c_df['Accuracy_Std'], c_df['Accuracy_Mean'] + c_df['Accuracy_Std'], alpha=0.15, color=col)

# Random baseline
rand_svm = df_benchmark[(df_benchmark['Method'] == 'Baseline_Random_GenomeWide') & (df_benchmark['Classifier'] == 'Linear_SVM')]['Accuracy_Mean'].values[0]
plt.axhline(y=rand_svm, color='gray', linestyle=':', label=f"Random 50 SNPs Baseline ({rand_svm:.1f}%)")

plt.title(f"Tier 2 ({superpop}): Classification Accuracy vs Number of AISNPs (k)", fontsize=13, fontweight='bold', pad=12)
plt.xlabel("Number of Mined AISNPs (k)", fontsize=11, fontweight='bold')
plt.ylabel("5-Fold CV Accuracy (%)", fontsize=11, fontweight='bold')
plt.xticks(eval_k_list)
plt.legend(loc="lower right", frameon=True)
plt.tight_layout()
fig1_path = os.path.join(figures_dir, f"tier2_{superpop_lower}_accuracy_vs_k.png")
plt.savefig(fig1_path, dpi=300)
plt.close()

# Figure 2: Confusion Matrix (at k = 50)
X_50 = X_opt_pool[:, opt_rfe_rank[:50]]
oof_preds = np.empty_like(y)
for tr, te in cv.split(X_50, y):
    clf = LinearSVC(C=0.2, random_state=42, max_iter=2000)
    clf.fit(X_50[tr], y[tr])
    oof_preds[te] = clf.predict(X_50[te])

cm = confusion_matrix(y, oof_preds, labels=pops, normalize='true') * 100
plt.figure(figsize=(8, 7))
sns.heatmap(cm, annot=True, fmt=".1f", cmap="Blues", xticklabels=pops, yticklabels=pops,
            cbar_kws={'label': 'Recall (%)'}, linewidths=0.5)
plt.title(f"Tier 2 ({superpop}): Out-of-Fold Confusion Matrix (Panel k = 50 SNPs)", fontsize=12, fontweight='bold', pad=10)
plt.xlabel("Predicted Subpopulation", fontsize=10, fontweight='bold')
plt.ylabel("True Subpopulation", fontsize=10, fontweight='bold')
plt.tight_layout()
fig2_path = os.path.join(figures_dir, f"tier2_{superpop_lower}_confusion_matrix.png")
plt.savefig(fig2_path, dpi=300)
plt.close()

# Figure 3: PCA Projection on Top 50 Mined SNPs
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_50)
df_pca = pd.DataFrame({'PC1': X_pca[:, 0], 'PC2': X_pca[:, 1], 'Population': y})

plt.figure(figsize=(9, 7))
sns.scatterplot(data=df_pca, x='PC1', y='PC2', hue='Population', style='Population', s=70, alpha=0.85)
plt.title(f"Tier 2 ({superpop}): PCA Projection on Top 50 Mined AISNPs", fontsize=12, fontweight='bold', pad=10)
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% Variance)", fontsize=10, fontweight='bold')
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% Variance)", fontsize=10, fontweight='bold')
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()
fig3_path = os.path.join(figures_dir, f"tier2_{superpop_lower}_pca_projection.png")
plt.savefig(fig3_path, dpi=300)
plt.close()

print("\n" + "=" * 80)
print(f"PIPELINE COMPLETED SUCCESSFULLY FOR {superpop}!")
print("=" * 80)
