"""
Pipeline tải và xử lý dữ liệu Biogeographical Ancestry (BGA) từ 1000 Genomes Project.
Hỗ trợ lấy metadata (2.504 cá thể, 26 quần thể) và trích xuất kiểu gen theo panel AISNP.
"""

import os
import sys
import json
import urllib.request
import pandas as pd

# Đường dẫn thư mục
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

# URL metadata 1000 Genomes Phase 3
PED_URL = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/integrated_call_samples_v3.20130502.ALL.ped"

# Ánh xạ 26 Sub-populations vào 5 Super-populations
POP_TO_SUPERPOP = {
    # AFR (African)
    "YRI": "AFR", "LWK": "AFR", "GWD": "AFR", "MSL": "AFR", 
    "ESN": "AFR", "ASW": "AFR", "ACB": "AFR",
    # EUR (European)
    "CEU": "EUR", "TSI": "EUR", "FIN": "EUR", "GBR": "EUR", "IBS": "EUR",
    # EAS (East Asian)
    "CHB": "EAS", "JPT": "EAS", "CHS": "EAS", "CDX": "EAS", "KHV": "EAS",
    # SAS (South Asian)
    "GIH": "SAS", "PJL": "SAS", "BEB": "SAS", "STU": "SAS", "ITU": "SAS",
    # AMR (Admixed American)
    "MXL": "AMR", "PUR": "AMR", "CLM": "AMR", "PEL": "AMR"
}

def download_sample_metadata():
    """Tải và xử lý file metadata của 2.504 cá thể thuộc 26 quần thể"""
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    
    ped_path = os.path.join(RAW_DIR, "samples.ped")
    output_csv = os.path.join(PROCESSED_DIR, "samples_metadata.csv")
    
    print(f"[*] Đang tải metadata từ: {PED_URL}...")
    try:
        urllib.request.urlretrieve(PED_URL, ped_path)
        print(f"[+] Đã tải xong: {ped_path}")
    except Exception as e:
        print(f"[-] Lỗi khi tải trực tiếp: {e}")
        print("    Bạn có thể tải thủ công file ped từ link trên và đặt vào data/raw/samples.ped")
        return None

    # Đọc và lọc các cột cần thiết
    # Cấu trúc file ped: Family ID, Individual ID, Paternal ID, Maternal ID, Gender, Phenotype, Population
    df = pd.read_csv(ped_path, sep="\t")
    print(f"[+] Tổng số mẫu trong file gốc: {len(df)}")
    
    # Chuẩn hóa tên cột
    df.columns = [c.strip() for c in df.columns]
    
    # Lấy các cột quan trọng
    # ID cá thể thường là 'Individual ID', Quần thể là 'Population'
    sample_col = [c for c in df.columns if "Individual" in c or "Sample" in c][0]
    pop_col = [c for c in df.columns if "Population" in c or "Pop" in c][0]
    
    clean_df = pd.DataFrame({
        "sample_id": df[sample_col],
        "population": df[pop_col],
        "super_population": df[pop_col].map(POP_TO_SUPERPOP)
    })
    
    # Lọc các mẫu thuộc 26 quần thể chính
    clean_df = clean_df.dropna(subset=["super_population"]).drop_duplicates(subset=["sample_id"])
    clean_df.to_csv(output_csv, index=False)
    print(f"[+] Đã lưu metadata sạch ({len(clean_df)} cá thể) tại: {output_csv}")
    print("\nPhân bố theo 5 Super-populations:")
    print(clean_df["super_population"].value_counts())
    return clean_df

if __name__ == "__main__":
    download_sample_metadata()
