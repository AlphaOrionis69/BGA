#!/usr/bin/env python3
"""
compile_unified_tier2_master_benchmark.py

Compiles a unified, standardized cross-continent benchmark table and comparative plot
for all 5 Superpopulations (EAS, EUR, SAS, AMR, AFR) across:
  - Baselines: Combined-170 Continental Panel & Random 50 SNPs
  - Mined De Novo AISNP Panels: k in [20, 30, 40, 50, 75, 100]
  - 4 Feature Selection Methods: Pairwise_Fst, L1_Lasso, SVM_RFE, Random_Forest_MDI
  - Classifiers: Linear SVM, Logistic Regression, Random Forest

Saves:
  - results/tables/tier2_all_continents_master_benchmark.csv
  - results/figures/tier2_all_continents_comparison_vs_k.png
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("results/tables", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

superpops = ["EAS", "EUR", "SAS", "AMR", "AFR"]
superpop_names = {
    "EAS": "East Asia (5 pops, N=504)",
    "EUR": "Europe (5 pops, N=503)",
    "SAS": "South Asia (5 pops, N=484)",
    "AMR": "Americas (4 pops, N=347)",
    "AFR": "Africa (7 pops, N=652)"
}

# 1. Load Combined-170 Baseline
df_c170 = pd.read_csv("results/tables/tier2_continental_combined170_baseline.csv")

# 2. Load Mined Benchmarks for all continents
master_rows = []

for sp in superpops:
    # 2.1 Combined-170 rows
    sub_c170 = df_c170[df_c170['Superpop'] == sp]
    for _, r in sub_c170.iterrows():
        master_rows.append({
            "Superpopulation": sp,
            "Method": "Baseline_Combined170",
            "k_SNPs": int(r['k_SNPs']),
            "Classifier": r['Classifier'],
            "Accuracy_Mean": r['Accuracy_Mean'],
            "Accuracy_Std": r['Accuracy_Std'],
            "Macro_F1_Mean": r['Macro_F1_Mean'],
            "Balanced_Acc_Mean": r.get('Balanced_Acc_Mean', r['Accuracy_Mean'])
        })
    
    # 2.2 Mined Benchmark
    csv_path = f"results/tables/tier2_{sp.lower()}_mined_snps_benchmark.csv"
    if os.path.exists(csv_path):
        df_sp = pd.read_csv(csv_path)
        for _, r in df_sp.iterrows():
            m_name = r['Method']
            if "Baseline_Random" in m_name or "Random_GenomeWide" in m_name:
                m_type = "Baseline_Random50"
            elif "SunLi" in m_name:
                m_type = "Baseline_SunLi74"
            else:
                m_type = m_name
                
            master_rows.append({
                "Superpopulation": sp,
                "Method": m_type,
                "k_SNPs": int(r['k_SNPs']),
                "Classifier": r['Classifier'],
                "Accuracy_Mean": r['Accuracy_Mean'],
                "Accuracy_Std": r['Accuracy_Std'],
                "Macro_F1_Mean": r['Macro_F1_Mean'],
                "Balanced_Acc_Mean": r.get('Balanced_Acc_Mean', r['Accuracy_Mean'])
            })

df_master = pd.DataFrame(master_rows)
out_csv = "results/tables/tier2_all_continents_master_benchmark.csv"
df_master.to_csv(out_csv, index=False)
print(f"[+] Saved Master Benchmark to {out_csv} ({len(df_master)} evaluation entries).")

# 3. Create Multi-Continent Comparative Figure
sns.set_theme(style="whitegrid", font="sans-serif")
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Plot 1: Linear SVM Accuracy vs k for all 5 Continents (Mined SVM_RFE)
palette_sp = {
    "AMR": "#2ca02c",  # Green
    "EAS": "#d62728",  # Red
    "SAS": "#ff7f0e",  # Orange
    "EUR": "#1f77b4",  # Blue
    "AFR": "#9467bd"   # Purple
}
markers_sp = {"AMR": "s", "EAS": "o", "SAS": "^", "EUR": "D", "AFR": "v"}

ax = axes[0]
for sp in superpops:
    sub = df_master[(df_master['Superpopulation'] == sp) & 
                    (df_master['Method'] == 'SVM_RFE') & 
                    (df_master['Classifier'] == 'Linear_SVM')].sort_values('k_SNPs')
    ax.plot(sub['k_SNPs'], sub['Accuracy_Mean'], marker=markers_sp[sp], 
            label=f"{sp}: {superpop_names[sp]}", color=palette_sp[sp], linewidth=2.4, markersize=8)
    ax.fill_between(sub['k_SNPs'], 
                    sub['Accuracy_Mean'] - sub['Accuracy_Std'], 
                    sub['Accuracy_Mean'] + sub['Accuracy_Std'], 
                    alpha=0.12, color=palette_sp[sp])

ax.set_title("(A) Tier 2 Mined Panels (SVM-RFE): Classification Accuracy vs k Across 5 Continents", fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel("Number of Mined AISNPs (k)", fontsize=11, fontweight='bold')
ax.set_ylabel("5-Fold Cross-Validation Accuracy (%)", fontsize=11, fontweight='bold')
ax.set_xticks([20, 30, 40, 50, 75, 100])
ax.set_ylim(55, 102)
ax.legend(loc="lower right", frameon=True, fontsize=10)

# Plot 2: Bar Comparison of Combined-170 vs Mined-50 vs Mined-100 across 5 Continents
ax2 = axes[1]
x = np.arange(len(superpops))
width = 0.25

acc_c170 = []
acc_m50 = []
acc_m100 = []

for sp in superpops:
    val_c170 = df_master[(df_master['Superpopulation'] == sp) & 
                         (df_master['Method'] == 'Baseline_Combined170') & 
                         (df_master['Classifier'] == 'Linear_SVM')]['Accuracy_Mean'].values[0]
    val_m50 = df_master[(df_master['Superpopulation'] == sp) & 
                        (df_master['Method'] == 'SVM_RFE') & 
                        (df_master['k_SNPs'] == 50) & 
                        (df_master['Classifier'] == 'Linear_SVM')]['Accuracy_Mean'].values[0]
    val_m100 = df_master[(df_master['Superpopulation'] == sp) & 
                         (df_master['Method'] == 'SVM_RFE') & 
                        (df_master['k_SNPs'] == 100) & 
                         (df_master['Classifier'] == 'Linear_SVM')]['Accuracy_Mean'].values[0]
    acc_c170.append(val_c170)
    acc_m50.append(val_m50)
    acc_m100.append(val_m100)

rects1 = ax2.bar(x - width, acc_c170, width, label='Combined-170 (Continental Panel)', color='#7f7f7f', alpha=0.85)
rects2 = ax2.bar(x, acc_m50, width, label='Mined Panel (k = 50 SNPs)', color='#1f77b4', alpha=0.9)
rects3 = ax2.bar(x + width, acc_m100, width, label='Mined Panel (k = 100 SNPs)', color='#2ca02c', alpha=0.9)

# Add values above bars
for rects in [rects1, rects2, rects3]:
    for rect in rects:
        h = rect.get_height()
        ax2.annotate(f'{h:.1f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

ax2.set_title("(B) Breakthrough: Continental Baseline (Combined-170) vs Mined Tier-2 Panels", fontsize=13, fontweight='bold', pad=12)
ax2.set_xlabel("Superpopulation", fontsize=11, fontweight='bold')
ax2.set_ylabel("Linear SVM Accuracy (%)", fontsize=11, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(superpops, fontsize=11, fontweight='bold')
ax2.set_ylim(0, 115)
ax2.legend(loc="upper left", frameon=True, fontsize=10)

plt.tight_layout()
out_png = "results/figures/tier2_all_continents_comparison_vs_k.png"
plt.savefig(out_png, dpi=300, bbox_inches='tight')
plt.close()
print(f"[+] Saved multi-continent figure to {out_png}")
