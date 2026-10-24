"""
Module tự động trích xuất kiểu gen thực tế của 2.504 cá thể 1000 Genomes Phase 3
qua Ensembl REST API cho toàn bộ Master Pool AISNPs (Kidd-55, Seldin-128, Sun & Li 74 EAS...).
Hỗ trợ đa luồng (multi-threading), tự động retry, kiểm tra tính toàn vẹn (QC) và lưu cache.
"""

import os
import sys
import time
import json
import ssl
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_GENO_DIR = os.path.join(DATA_DIR, "raw", "genotypes")

# Thêm đường dẫn để import panels.py
sys.path.append(os.path.join(DATA_DIR, "snp_panels"))
from panels import MASTER_AISNP_POOL, KIDD_55_RSIDS, SELDIN_128_RSIDS, COMBINED_170_RSIDS

# SSL context bỏ qua lỗi chứng chỉ cục bộ trên Windows
SSL_CTX = ssl.create_default_context()
SSL_CTX.check_hostname = False
SSL_CTX.verify_mode = ssl.CERT_NONE

def fetch_single_snp(rsid, max_retries=4):
    """
    Tải kiểu gen và tọa độ ref/alt của một rsID từ Ensembl REST API.
    Lưu kết quả dạng JSON vào data/raw/genotypes/{rsid}.json
    """
    os.makedirs(RAW_GENO_DIR, exist_ok=True)
    cache_path = os.path.join(RAW_GENO_DIR, f"{rsid}.json")
    
    # Kiểm tra cache
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 5000:
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
                if len(cached.get("dosages", {})) == 2504:
                    return rsid, True, "Cache có sẵn (2.504 mẫu)"
        except Exception:
            pass

    url = f"https://rest.ensembl.org/variation/human/{rsid}?genotypes=1"
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "BGA-Ancestry-Research/1.0"
    }
    
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, context=SSL_CTX, timeout=35) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                
                # Xác định alen tham chiếu (Ref) và alen thay thế (Alt) từ GRCh38 mapping
                mappings = data.get("mappings", [])
                grch38_map = next((m for m in mappings if m.get("assembly_name") == "GRCh38"), None)
                if not grch38_map and mappings:
                    grch38_map = mappings[0]
                    
                allele_str = grch38_map.get("allele_string", "") if grch38_map else ""
                parts = allele_str.split("/")
                ref_allele = parts[0] if parts else ""
                alt_allele = parts[1] if len(parts) > 1 else ""
                
                # Trích xuất kiểu gen 1000G Phase 3
                raw_genotypes = data.get("genotypes", [])
                sample_genotypes = {}
                sample_dosages = {}
                
                for item in raw_genotypes:
                    sname = item.get("sample", "")
                    if "1000GENOMES:phase_3:" in sname:
                        sid = sname.replace("1000GENOMES:phase_3:", "")
                        gt = item.get("genotype", "")
                        sample_genotypes[sid] = gt
                        # Tính liều alen thay thế (0, 1, 2)
                        alleles = gt.split("|") if "|" in gt else gt.split("/")
                        dosage = sum(1 for a in alleles if a != ref_allele)
                        sample_dosages[sid] = dosage
                
                if len(sample_dosages) < 2000:
                    raise ValueError(f"Chỉ thu được {len(sample_dosages)} mẫu 1000G")
                
                # Ghi cache JSON
                record = {
                    "rsid": rsid,
                    "ref": ref_allele,
                    "alt": alt_allele,
                    "allele_string": allele_str,
                    "chromosome": grch38_map.get("seq_region_name") if grch38_map else "",
                    "start": grch38_map.get("start") if grch38_map else 0,
                    "genotypes": sample_genotypes,
                    "dosages": sample_dosages
                }
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(record, f, ensure_ascii=False)
                
                return rsid, True, f"Tải mới thành công ({len(sample_dosages)} mẫu, Ref={ref_allele})"
                
        except Exception as e:
            if attempt < max_retries:
                time.sleep(1.0 * attempt)
            else:
                return rsid, False, f"Thất bại sau {max_retries} lần: {e}"

def download_all_snps(snp_list, max_workers=4):
    """Tải đồng thời danh sách SNPs bằng ThreadPoolExecutor"""
    print(f"\n==================================================")
    print(f"BẮT ĐẦU ĐỒNG BỘ DỮ LIỆU {len(snp_list)} AISNPs TỪ ENSEMBL REST API")
    print(f"==================================================")
    
    success = []
    failed = []
    
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_snp = {executor.submit(fetch_single_snp, snp): snp for snp in snp_list}
        
        for i, future in enumerate(as_completed(future_to_snp), 1):
            rsid, ok, msg = future.result()
            if ok:
                success.append(rsid)
                print(f"[{i:3d}/{len(snp_list)}] [OK] {rsid:12s} -> {msg}")
            else:
                failed.append(rsid)
                print(f"[{i:3d}/{len(snp_list)}] [LỖI] {rsid:12s} -> {msg}")
                
    elapsed = time.time() - start_time
    print(f"\n==================================================")
    print(f"HOÀN THÀNH: {len(success)}/{len(snp_list)} SNPs ({elapsed:.1f} giây)")
    if failed:
        print(f"Các SNP thất bại: {failed}")
    print(f"==================================================")
    return success, failed

if __name__ == "__main__":
    # Tải toàn bộ Master Pool (185 SNPs)
    download_all_snps(MASTER_AISNP_POOL, max_workers=4)
