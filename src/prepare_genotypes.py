"""
Script tiền xử lý dữ liệu kiểu gen BGA chuẩn mực.
Ghép nối metadata 2.504 cá thể (26 quần thể, 5 siêu quần thể) với kiểu gen thật từ Ensembl cache.
Xuất ma trận tổng hợp (Master Genotype Matrix) và các lát cắt panel:
- Kidd-55
- Seldin-128
- Combined-170
- Sun & Li 74 East Asian
Mã hóa số học theo mô hình cộng gộp di truyền (Additive Model: 0, 1, 2).
"""

import os
import sys
import json
import pandas as pd
import numpy as np

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_GENO_DIR = os.path.join(DATA_DIR, "raw", "genotypes")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
BENCHMARK_DIR = os.path.join(BASE_DIR, "forensic-ancestry-benchmark")

sys.path.append(os.path.join(DATA_DIR, "snp_panels"))
from panels import KIDD_55_RSIDS, SELDIN_128_RSIDS, COMBINED_170_RSIDS, SUN_LI_74_EAS_RSIDS, MASTER_AISNP_POOL

def load_metadata():
    """Tải bảng metadata chuẩn của 2.504 cá thể 1000 Genomes Phase 3"""
    meta_path = os.path.join(BENCHMARK_DIR, "metadata", "1000g_sample_panel.tsv")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Không tìm thấy metadata tại {meta_path}")
    meta = pd.read_csv(meta_path, sep="\t")
    meta = meta[["sample", "pop", "super_pop", "gender"]].rename(columns={
        "sample": "sample_id",
        "pop": "population",
        "super_pop": "super_population"
    })
    return meta

def build_master_matrix():
    """Đọc toàn bộ cache JSON trong data/raw/genotypes/ và ghép nối thành master dataframe"""
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    meta = load_metadata()
    print(f"[*] Đã tải metadata: {len(meta)} mẫu.")
    
    # Quét tất cả file JSON có sẵn
    json_files = [f for f in os.listdir(RAW_GENO_DIR) if f.endswith(".json")]
    print(f"[*] Tìm thấy {len(json_files)} file kiểu gen SNP trong cache.")
    
    genotype_dict = {"sample_id": meta["sample_id"].tolist()}
    dosage_dict = {"sample_id": meta["sample_id"].tolist()}
    
    # Biến đổi thành DataFrame để merge dễ dàng
    df_dosage = pd.DataFrame({"sample_id": meta["sample_id"]})
    df_raw = pd.DataFrame({"sample_id": meta["sample_id"]})
    
    loaded_snps = []
    
    for jf in sorted(json_files):
        rsid = jf.replace(".json", "")
        fpath = os.path.join(RAW_GENO_DIR, jf)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                rec = json.load(f)
            dosages = rec.get("dosages", {})
            raw_gts = rec.get("genotypes", {})
            if len(dosages) >= 2000:
                df_dosage[f"{rsid}_add"] = df_dosage["sample_id"].map(dosages)
                df_raw[rsid] = df_raw["sample_id"].map(raw_gts)
                loaded_snps.append(rsid)
        except Exception as e:
            print(f"[-] Lỗi khi đọc {jf}: {e}")
            
    print(f"[+] Đã tải thành công dữ liệu kiểu gen cho {len(loaded_snps)} SNPs.")
    
    # Ghép nối metadata + dosage + raw
    master_df = pd.merge(meta, df_dosage, on="sample_id", how="inner")
    
    # Lưu Master Matrix
    master_csv = os.path.join(PROCESSED_DIR, "master_genotype_matrix.csv")
    master_df.to_csv(master_csv, index=False)
    print(f"[+] Đã lưu Master Matrix tại: {master_csv} ({master_df.shape})")
    
    # Xuất các lát cắt cho từng Panel cụ thể
    panels_to_export = [
        ("genotype_matrix_kidd55.csv", KIDD_55_RSIDS, "Kidd 55"),
        ("genotype_matrix_seldin128.csv", SELDIN_128_RSIDS, "Seldin 128"),
        ("genotype_matrix_combined170.csv", COMBINED_170_RSIDS, "Combined 170"),
        ("genotype_matrix_sunli74_eas.csv", SUN_LI_74_EAS_RSIDS, "Sun & Li 74 EAS")
    ]
    
    meta_cols = ["sample_id", "population", "super_population", "gender"]
    
    print("\n--- XUẤT CÁC PANEL PHÂN TÍCH ---")
    for fname, snp_list, pname in panels_to_export:
        available_cols = [f"{s}_add" for s in snp_list if f"{s}_add" in master_df.columns]
        missing_snps = [s for s in snp_list if f"{s}_add" not in master_df.columns]
        
        panel_df = master_df[meta_cols + available_cols]
        out_path = os.path.join(PROCESSED_DIR, fname)
        panel_df.to_csv(out_path, index=False)
        
        na_count = panel_df[available_cols].isna().sum().sum()
        print(f"[+] Panel '{pname}': {len(available_cols)}/{len(snp_list)} SNPs khả dụng | Missing: {na_count} | Lưu tại: {fname}")
        if missing_snps:
            print(f"    [-] Còn thiếu: {missing_snps}")
            
    return master_df

if __name__ == "__main__":
    build_master_matrix()
