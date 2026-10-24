"""
Script chuẩn hóa ma trận kiểu gen 1000 Genomes Phase 3 cho 2.504 cá thể.
Ghép nối metadata 26 quần thể với dữ liệu kiểu gen thật và mã hóa số học (Additive Model: 0, 1, 2).
"""

import os
import sys
import pandas as pd
import numpy as np

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCHMARK_DIR = os.path.join(BASE_DIR, "forensic-ancestry-benchmark")
DATA_DIR = os.path.join(BASE_DIR, "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

def encode_genotype(gt_str):
    """
    Mã hóa kiểu gen dạng chuỗi (ví dụ: '0|0', '0|1', '1|0', '1|1') sang số lượng alen đột biến (0, 1, 2).
    Nếu missing hoặc dị thường trả về NaN.
    """
    if pd.isna(gt_str) or not isinstance(gt_str, str):
        return np.nan
    alleles = gt_str.replace("/", "|").split("|")
    try:
        return sum(int(a) for a in alleles)
    except ValueError:
        return np.nan

def build_standardized_dataset():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    
    meta_path = os.path.join(BENCHMARK_DIR, "metadata", "1000g_sample_panel.tsv")
    geno_path = os.path.join(BENCHMARK_DIR, "data", "processed", "five_snp_matrix.tsv")
    output_csv = os.path.join(PROCESSED_DIR, "genotype_matrix_5snp.csv")
    
    print(f"[*] Đọc metadata từ: {meta_path}")
    meta = pd.read_csv(meta_path, sep="\t")
    # Lấy các cột metadata cần thiết
    meta = meta[["sample", "pop", "super_pop", "gender"]].rename(columns={
        "sample": "sample_id",
        "pop": "population",
        "super_pop": "super_population"
    })
    
    print(f"[*] Đọc ma trận 5-SNP từ: {geno_path}")
    geno = pd.read_csv(geno_path, sep="\t")
    
    # Danh sách các SNP trong file
    snp_cols = [c for c in geno.columns if c.startswith("rs")]
    print(f"[+] Tìm thấy {len(snp_cols)} SNP: {snp_cols}")
    
    # Ghép nối metadata và genotype
    merged = pd.merge(meta, geno[["sample"] + snp_cols], left_on="sample_id", right_on="sample", how="inner")
    merged = merged.drop(columns=["sample"])
    
    print(f"[+] Số lượng mẫu sau khi ghép nối: {len(merged)}")
    
    # Tạo các cột kiểu gen số học (additive encoding)
    for snp in snp_cols:
        additive_col = f"{snp}_add"
        merged[additive_col] = merged[snp].apply(encode_genotype)
    
    # Lưu file kết quả
    merged.to_csv(output_csv, index=False)
    print(f"[+] Đã lưu ma trận kiểu gen chuẩn hóa tại: {output_csv}")
    
    # Thống kê nhanh
    print("\n--- Phân bố Super-population ---")
    print(merged["super_population"].value_counts())
    
    print("\n--- Phân bố East Asian (EAS) sub-populations ---")
    eas_samples = merged[merged["super_population"] == "EAS"]
    print(eas_samples["population"].value_counts())
    
    print("\n--- Xem 5 dòng đầu ---")
    print(merged.head())
    
    return merged

if __name__ == "__main__":
    build_standardized_dataset()
