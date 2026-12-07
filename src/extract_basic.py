#!/usr/bin/env python3
"""
extract_chapter2_data_stats.py

Trích xuất toàn bộ số liệu thống kê dữ liệu cho Chương 2 (Khảo sát bài toán và phân tích dữ liệu):
  1. Số lượng mẫu của 5 siêu quần thể và 26 phân quần thể (bản gốc 2.504 mẫu vs bản đồng bộ 2.490 mẫu).
  2. Số lượng SNP sạch của các panel Tầng 1 (5-AISNP, Kidd-55, Seldin-128, Combined-170 - bỏ Sun-Li-74).
  3. Số lượng SNP độc lập sau lọc PLINK QC & cắt tỉa LD của từng siêu quần thể ở Tầng 2.
  4. Xuất biểu đồ phân bố cỡ mẫu 26 quần thể (results/figures/eda_population_distribution.png).
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUPERPOPS = ["AFR", "AMR", "EAS", "EUR", "SAS"]


def main():
    master_path = "data/processed/master_genotype_matrix.csv"
    df_master = pd.read_csv(master_path)
    df_master["sample_id"] = df_master["sample_id"].astype(str)

    valid_iids = set()
    tier2_snp_counts = {}
    for sp in SUPERPOPS:
        sp_l = sp.lower()
        npz_path = (
            "data/processed/eas_tier2/eas_60k_matrix.npz"
            if sp == "EAS"
            else f"data/processed/{sp_l}_tier2/{sp_l}_unlinked_matrix.npz"
        )
        d = np.load(npz_path, allow_pickle=True)
        iids = [str(x) for x in d["iids"].tolist()]
        valid_iids.update(iids)
        tier2_snp_counts[sp] = {
            "n_samples_npz": len(iids),
            "n_unlinked_snps": int(d["X"].shape[1]),
        }

    df_aligned = df_master[df_master["sample_id"].isin(valid_iids)].copy()

    print("=" * 78)
    print("1. THỐNG KÊ MẪU & SỐ SNP ĐỘC LẬP THEO 5 SIÊU QUẦN THỂ")
    print("=" * 78)
    sp_rows = []
    for sp in SUPERPOPS:
        n_raw = int((df_master["super_population"] == sp).sum())
        n_aln = int((df_aligned["super_population"] == sp).sum())
        n_pops = int(df_master.loc[df_master["super_population"] == sp, "population"].nunique())
        sp_rows.append({
            "Superpopulation": sp,
            "Num_Subpops": n_pops,
            "Samples_Raw_2504": n_raw,
            "Samples_Aligned_2490": n_aln,
            "Filtered_QC": n_raw - n_aln,
            "Tier2_Unlinked_SNPs": tier2_snp_counts[sp]["n_unlinked_snps"],
        })
    df_sp = pd.DataFrame(sp_rows)
    print(df_sp.to_string(index=False))
    print(f"TỔNG CỘNG: {len(df_master)} mẫu gốc -> {len(df_aligned)} mẫu đồng bộ (loại {len(df_master) - len(df_aligned)} mẫu sau PLINK QC)")

    print("\n" + "=" * 78)
    print("2. THỐNG KÊ CHI TIẾT 26 PHÂN QUẦN THỂ")
    print("=" * 78)
    pop_rows = []
    for (sp, pop), grp in df_master.groupby(["super_population", "population"], sort=True):
        n_raw = len(grp)
        n_aln = int(grp["sample_id"].isin(valid_iids).sum())
        pop_rows.append({
            "Superpop": sp,
            "Population": pop,
            "Raw_Count": n_raw,
            "Aligned_Count": n_aln,
            "Ratio_Aligned_%": round(n_aln / len(df_aligned) * 100.0, 2),
        })
    df_pop = pd.DataFrame(pop_rows)
    print(df_pop.to_string(index=False))

    print("\n" + "=" * 78)
    print("3. THỐNG KÊ SỐ LƯỢNG SNP SẠCH CỦA CÁC PANEL TẦNG 1 (BỎ SUN-LI-74)")
    print("=" * 78)
    layer1_panels = [
        ("5-AISNP", "data/processed/genotype_matrix_5snp_clean.csv"),
        ("Kidd-55", "data/processed/genotype_matrix_kidd55.csv"),
        ("Seldin-128", "data/processed/genotype_matrix_seldin128.csv"),
        ("Combined-170", "data/processed/genotype_matrix_combined170.csv"),
    ]
    for name, path in layer1_panels:
        if os.path.exists(path):
            df_p = pd.read_csv(path)
            snp_cols = [c for c in df_p.columns if c.endswith("_add")]
            na_cells = int(df_p[snp_cols].isna().sum().sum())
            print(f"  - {name:<15}: {len(snp_cols):>3} SNPs sạch | {len(df_p)} mẫu | Số ô thiếu (NaN) = {na_cells}")
        else:
            print(f"  - {name:<15}: Không tìm thấy file {path}")

    os.makedirs("results/figures", exist_ok=True)
    palette = {"AFR": "#1f77b4", "AMR": "#ff7f0e", "EAS": "#2ca02c", "EUR": "#d62728", "SAS": "#9467bd"}
    df_plot = df_pop.sort_values(["Superpop", "Aligned_Count"], ascending=[True, False])

    fig, ax = plt.subplots(figsize=(12, 4.8))
    colors = [palette[sp] for sp in df_plot["Superpop"]]
    bars = ax.bar(df_plot["Population"], df_plot["Aligned_Count"], color=colors, edgecolor="black", linewidth=0.5)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{int(h)}", ha="center", va="bottom", fontsize=8)

    handles = [plt.Rectangle((0, 0), 1, 1, color=palette[sp], label=sp) for sp in SUPERPOPS]
    ax.legend(handles=handles, title="Siêu quần thể", frameon=True)
    ax.set_ylabel("Số lượng cá thể (mẫu)")
    ax.set_xlabel("Phân quần thể (1000 Genomes Project Phase 3)")
    ax.set_title("Phân bố cỡ mẫu của 26 phân quần thể trên 5 siêu quần thể lục địa (N = 2.490)")
    ax.set_ylim(0, df_plot["Aligned_Count"].max() + 14)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig_path = "results/figures/eda_population_distribution.png"
    plt.savefig(fig_path, dpi=250)
    plt.close()
    print(f"\n[+] Đã lưu biểu đồ phân bố dữ liệu Chương 2 tại: {fig_path}")


if __name__ == "__main__":
    main()