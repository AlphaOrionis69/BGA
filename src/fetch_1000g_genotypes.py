"""
Module tự động trích xuất kiểu gen thực tế của 2.504 cá thể 1000 Genomes Phase 3
qua Ensembl REST API cho các panel AISNP (Kidd-55, Seldin-128, East Asian...).
"""

import os
import sys
import time
import json
import ssl
import urllib.request
import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_GENO_DIR = os.path.join(DATA_DIR, "raw", "genotypes")
BENCHMARK_TABLES = os.path.join(BASE_DIR, "forensic-ancestry-benchmark", "results", "tables")

# Thêm đường dẫn để import panels.py
sys.path.append(os.path.join(DATA_DIR, "snp_panels"))
try:
    from panels import KIDD_55_RSIDS, EAST_ASIAN_DIFFERENTIATORS
except ImportError:
    KIDD_55_RSIDS = []
    EAST_ASIAN_DIFFERENTIATORS = []

# SSL context bỏ qua lỗi chứng chỉ cục bộ trên Windows
SSL_CTX = ssl.create_default_context()
SSL_CTX.check_hostname = False
SSL_CTX.verify_mode = ssl.CERT_NONE

def fetch_snp_genotypes_ensembl(rsid, max_retries=3):
    """
    Truy vấn kiểu gen của 2.504 cá thể 1000G từ Ensembl REST API cho một rsID.
    Trả về dict: {sample_id: genotype_str} ví dụ {'HG00096': '0|0'}
    """
    url = f"https://rest.ensembl.org/variation/human/{rsid}?genotypes=1"
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "BGA-Ancestry-Research/1.0"
    }
    
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, context=SSL_CTX, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                genotypes_raw = data.get("genotypes", [])
                
                # Lọc đúng các mẫu thuộc 1000 Genomes Phase 3
                sample_genotypes = {}
                for item in genotypes_raw:
                    sample_name = item.get("sample", "")
                    if "1000GENOMES:phase_3:" in sample_name:
                        clean_id = sample_name.replace("1000GENOMES:phase_3:", "")
                        sample_genotypes[clean_id] = item.get("genotype", "")
                    elif sample_name.startswith("HG") or sample_name.startswith("NA"):
                        sample_genotypes[sample_name] = item.get("genotype", "")
                
                return sample_genotypes
        except Exception as e:
            if attempt < max_retries:
                time.sleep(1.5 * attempt)
            else:
                print(f"[-] Thất bại khi tải {rsid} sau {max_retries} lần: {e}")
                return None

def sync_snp(rsid):
    """Đảm bảo một SNP đã có file dữ liệu kiểu gen trong data/raw/genotypes/{rsid}.tsv"""
    os.makedirs(RAW_GENO_DIR, exist_ok=True)
    out_tsv = os.path.join(RAW_GENO_DIR, f"{rsid}_genotypes.tsv")
    
    # 1. Nếu đã có trong RAW_GENO_DIR
    if os.path.exists(out_tsv) and os.path.getsize(out_tsv) > 1000:
        return True, "đã có sẵn"
    
    # 2. Nếu đã có trong benchmark cũ
    old_file = os.path.join(BENCHMARK_TABLES, f"{rsid}_genotypes.tsv")
    if os.path.exists(old_file) and os.path.getsize(old_file) > 1000:
        import shutil
        shutil.copy(old_file, out_tsv)
        return True, "sao chép từ benchmark"
    
    # 3. Tải từ Ensembl API
    print(f"[*] Đang tải kiểu gen từ Ensembl cho {rsid}...")
    geno_dict = fetch_snp_genotypes_ensembl(rsid)
    if not geno_dict or len(geno_dict) < 2000:
        print(f"[-] Cảnh báo: {rsid} chỉ lấy được {len(geno_dict) if geno_dict else 0} mẫu!")
        return False, "lỗi dữ liệu"
    
    # Lưu file TSV dạng sample \t genotype
    df = pd.DataFrame(list(geno_dict.items()), columns=["sample", rsid])
    df.to_csv(out_tsv, sep="\t", index=False, header=False)
    time.sleep(0.1) # Tôn trọng giới hạn tần suất API (15 req/sec)
    return True, f"tải mới ({len(geno_dict)} mẫu)"

def fetch_panel(snp_list, panel_name="Custom"):
    """Tải toàn bộ danh sách SNP trong panel"""
    print(f"\n==========================================")
    print(f"BẮT ĐẦU ĐỒNG BỘ DỮ LIỆU PANEL: {panel_name} ({len(snp_list)} SNPs)")
    print(f"==========================================")
    
    success_count = 0
    failed = []
    
    for i, rsid in enumerate(snp_list, 1):
        ok, msg = sync_snp(rsid)
        if ok:
            success_count += 1
            print(f"[{i}/{len(snp_list)}] {rsid}: {msg}")
        else:
            failed.append(rsid)
            print(f"[{i}/{len(snp_list)}] {rsid}: THẤT BẠI")
            
    print(f"\n[+] Kết quả: Thành công {success_count}/{len(snp_list)} SNPs.")
    if failed:
        print(f"[-] Các SNP thất bại: {failed}")
    return success_count, failed

if __name__ == "__main__":
    # Gộp danh sách các SNP quan trọng nhất
    all_targets = sorted(list(set(KIDD_55_RSIDS + EAST_ASIAN_DIFFERENTIATORS)))
    fetch_panel(all_targets, panel_name="Kidd 55 + East Asian Differentiators")
