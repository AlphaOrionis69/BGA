# Hướng Dẫn Cài Đặt và Chạy Thực Nghiệm Dự Án Suy Luận Nguồn Gốc Địa Lý Sinh Học (BGA)

Hệ thống suy luận nguồn gốc địa lý sinh học phân tầng hai lớp (**Stratified Biogeographical Ancestry Inference**) trên bộ dữ liệu chuẩn **1000 Genomes Project Phase 3** ($N = 2.504$ cá thể gốc; $N = 2.490$ cá thể đồng bộ sau kiểm soát chất lượng trên **5 siêu quần thể lục địa** và **26 phân quần thể**), kết hợp giải thích mô hình toàn nền bằng **Dual-Layer LinearSHAP**.

---

## 1. Cấu Trúc Thư Mục Dự Án

Để đảm bảo tính minh bạch giữa các thử nghiệm thăm dò ban đầu và quy trình kiểm định chéo lồng nhau không rò rỉ dữ liệu (**leak-free Nested CV**) dùng trong báo cáo đồ án, mã nguồn và dữ liệu được tổ chức như sau:

```text
.
├── configs/
│   └── final_5continents.json                  # Siêu tham số tối ưu cho Tầng 1 và Tầng 2
├── data/
│   ├── snp_panels/                             # Danh sách các bộ AISNP chuẩn (5-AISNP, Kidd-55, Seldin-128, Combined-170, Sun-Li-74)
│   ├── raw/
│   │   ├── 1000g_sample_panel.tsv              # Bảng metadata gốc 2.504 cá thể của 1000G Phase 3
│   │   ├── genotypes/rs*.json                  # Cache kiểu gen tải từ Ensembl REST API (185 AISNPs, hệ tham chiếu GRCh38)
│   │   └── 1000G_{AFR,AMR,EAS,EUR,SAS}/        # Dữ liệu nhị phân PLINK (.bed/.bim/.fam) tách theo 5 siêu quần thể
│   └── processed/
│       ├── samples_metadata.csv                # Bảng metadata đã làm sạch (2.504 cá thể)
│       ├── master_genotype_matrix.csv          # Ma trận kiểu gen Tầng 1 đã mã hóa cộng gộp (0/1/2)
│       ├── genotype_matrix_*.csv               # Dữ liệu từng bộ panel Tầng 1 (5-AISNP, Kidd-55, Seldin-128, Combined-170, Sun-Li-74)
│       └── {afr,amr,eas,eur,sas}_tier2/        # Dữ liệu PLINK sau lọc QC/LD + ma trận nén .npz Tầng 2 (420.940 SNPs)
├── models/
│   └── bga_nested_plan_b_final_pipeline.joblib # Mô hình hoàn chỉnh 2 tầng + bộ giải thích LinearSHAP (9.550 SNPs)
├── results/
│   ├── panels_nested/plan_b_final/             # Danh sách SNP đồng thuận Tầng 2 theo Plan B và file panel_manifest.json
│   ├── tables/                                 # Bảng kết quả thực nghiệm Nested CV, mô hình cơ sở (baselines) và XAI
│   └── figures/nested_plan_b_final/            # Biểu đồ LinearSHAP (beeswarm & waterfall) cho cả hai tầng
├── src/                                        # Mã nguồn chính thức (không rò rỉ dữ liệu)
├── docs/                                       # Tài liệu tổng hợp cấu hình mô hình
├── slides/report                               # Mã nguồn LaTeX
```

> **Lưu ý về thư mục cũ (`backup_old_run/` và `src/error/`):** Hai thư mục này chỉ giữ lại để đối chiếu lịch sử quá trình nghiên cứu. Toàn bộ số liệu chính thức trong đồ án được sinh ra từ các script trong thư mục `src/`.

---

## 2. Yêu Cầu Môi Trường và Cài Đặt

* **Hệ điều hành:** Linux (khuyến nghị chạy trong môi trường ảo Python `.venv`; các script xử lý ma trận Tầng 2 đã được tối ưu bộ nhớ để chạy ổn định trên máy có **4 GB RAM** với mức chiếm dụng đỉnh $< 450\text{ MB}$).
* **Công cụ tin sinh học ngoài:** `PLINK v1.90` đã cài đặt và khai báo trong biến môi trường `PATH` (ví dụ: `~/bin/plink`).
* **Các thư viện Python (`.venv`):**
  * Tính toán khoa học & học máy: `numpy==2.5.5`, `scipy==1.18.1`, `pandas==3.1.1`, `scikit-learn==1.9.1`, `joblib==1.6.0`
  * Mô hình cây tăng cường độ dốc (dùng để đối chứng `TreeSHAP` với `LinearSHAP`): `xgboost==3.4.1`, `lightgbm==4.7.0`, `catboost==1.2.10`
  * Giải thích mô hình (XAI) & trực quan hóa: `shap==0.54.1`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `tqdm==4.70.1`

Khởi tạo môi trường ảo `.venv` và cài đặt thư viện:
```bash
python3.12 -m venv .venv
.venv/bin/pip install numpy==2.5.5 scipy==1.18.1 pandas==3.1.1 scikit-learn==1.9.1 joblib==1.6.0 \
    xgboost==3.4.1 lightgbm==4.7.0 catboost==1.2.10 shap==0.54.1 matplotlib==3.11.2 seaborn==0.13.2 tqdm==4.70.1
```

---

## 3. Quy Trình Chạy Thực Nghiệm Từng Bước

### Bước 0: Tải Metadata và Xây Dựng Dữ Liệu Kiểu Gen Tầng 1 (AISNPs)

1. **Tải bảng metadata chuẩn của 1000 Genomes Project Phase 3** (`integrated_call_samples_v3.20130502.ALL.panel`, gồm `2.504` cá thể không cùng huyết thống thuộc `26` phân quần thể):
   ```bash
   .venv/bin/python src/download_pipeline.py
   ```
2. **Tải kiểu gen từng cá thể (`GRCh38`) từ Ensembl REST API** vào `data/raw/genotypes/{rsid}.json` cho 185 biến thể AISNP:
   ```bash
   .venv/bin/python src/fetch_1000g_genotypes.py
   ```
3. **Ghép nối ma trận tổng hợp và xuất các lát cắt panel Tầng 1** (`5-AISNP`, `Kidd-55`, `Seldin-128`, `Combined-170`, `Sun-Li-74`) theo mã hóa cộng gộp (`0, 1, 2`):
   ```bash
   .venv/bin/python src/prepare_genotypes.py
   ```
4. *(Tùy chọn)* Xuất bảng thống kê phân bố mẫu và biểu đồ Chương 2 (`results/figures/eda_population_distribution.png`):
   ```bash
   .venv/bin/python src/extract_basic.py
   ```

---

### Bước 1: Kiểm Soát Chất Lượng (QC) và Cắt Tỉa LD Dữ Liệu Bộ Gen Tầng 2 (`PLINK v1.90`)

Dữ liệu nhị phân PLINK của 5 siêu quần thể (`data/raw/1000G_{AFR,AMR,EAS,EUR,SAS}/1000G_{POP}.{bed,bim,fam}`) được lấy từ kho lưu trữ công khai [Zenodo Record 6614170](https://zenodo.org/records/6614170).

Chạy lệnh sau để tự động tải (nếu chưa có trong `data/raw/`), lọc cân bằng Hardy–Weinberg ($p > 10^{-5}$), lọc tần số alen hiếm ($\text{MAF} \ge 0.05$), cắt tỉa mất cân bằng liên kết ($r^2 < 0.1$, cửa sổ $50$ SNPs, bước trượt $5$ SNPs) và đóng gói thành ma trận nén `.npz`:

```bash
# Thêm cờ --download nếu chưa tải các file 1000G_{POP}.{bed,bim,fam} vào data/raw/
.venv/bin/python src/prepare_tier2_plink.py --download --superpops AFR AMR EAS EUR SAS
```

Bên trong, script thực thi tuần tự 3 lệnh `PLINK v1.90` (giới hạn RAM ở mức `768 MB` để tránh tràn bộ nhớ) cho từng siêu quần thể (`POP` $\in \{\texttt{AFR, AMR, EAS, EUR, SAS}\}$):
```bash
plink --memory 768 --threads 1 --bfile data/raw/1000G_${POP}/1000G_${POP} \
      --hwe 1e-5 --indep-pairwise 50 5 0.1 --maf 0.05 \
      --out data/processed/${pop}_tier2/ld_pruned

plink --memory 768 --threads 1 --bfile data/raw/1000G_${POP}/1000G_${POP} \
      --extract data/processed/${pop}_tier2/ld_pruned.prune.in \
      --make-bed --out data/processed/${pop}_tier2/${pop}_clean

plink --memory 768 --threads 1 --bfile data/processed/${pop}_tier2/${pop}_clean \
      --out data/processed/${pop}_tier2/${pop}_clean_raw --recode A
```

Kết quả thu được `420.940` SNP độc lập trên `2.490` cá thể đồng bộ, lưu dưới dạng `{X, y, iids, snp_cols}`:
* `data/processed/afr_tier2/afr_unlinked_matrix.npz` (`652` cá thể, `139.367` SNPs)
* `data/processed/amr_tier2/amr_unlinked_matrix.npz` (`347` cá thể, `70.521` SNPs)
* `data/processed/eas_tier2/eas_unlinked_matrix.npz` (`504` cá thể, `60.749` SNPs)
* `data/processed/eur_tier2/eur_unlinked_matrix.npz` (`503` cá thể, `74.276` SNPs)
* `data/processed/sas_tier2/sas_unlinked_matrix.npz` (`484` cá thể, `76.027` SNPs)

---

### Bước 2: Chạy Thực Nghiệm Các Mô Hình Cơ Sở (Baselines)

Kiểm chứng hạn chế của phương pháp phân lớp phẳng 26 lớp và việc tái sử dụng bộ `Combined-170` để phân biệt các phân quần thể nội lục địa:
```bash
.venv/bin/python src/benchmark_flat.py
.venv/bin/python src/benchmark_combined170_all_superpops.py
```

---

### Bước 3: Đánh Giá Nested CV Không Rò Rỉ Dữ Liệu & Xuất Bộ SNP Đồng Thuận (Plan B)

1. **Đánh giá chọn đặc trưng Tầng 1** (so sánh `Pairwise_Fst`, `L1_Lasso` và `SVM_RFE` bên trong từng fold huấn luyện của `Combined-170`, rút gọn từ `168` xuống `50` AISNPs):
   ```bash
   .venv/bin/python src/benchmark_layer1.py
   ```
2. **Đánh giá chọn đặc trưng Tầng 2 theo từng siêu quần thể** (so sánh `Weighted Pairwise Fst`, `L1_Lasso`, `SVM_RFE` kết hợp bộ phân lớp `Ledoit–Wolf LDA` và `Logistic Regression` bên trong từng fold huấn luyện):
   ```bash
   .venv/bin/python src/benchmark.py --superpops AFR AMR EAS EUR SAS
   ```
3. **Xuất bộ `9.500` SNP Tầng 2 ổn định theo chiến lược Plan B** (tổng hợp tần suất xuất hiện `Fold_Frequency` và thứ hạng trung bình `Mean_Fold_Rank` qua 5 fold để xuất các file `tier2_{pop}_k{k}_snps.csv` và `panel_manifest.json`):
   ```bash
   .venv/bin/python src/export.py \
     --mode plan_b \
     --config configs/final_5continents.json \
     --out-dir results/panels_nested/plan_b_final
   ```

---

### Bước 4: Đánh Giá Toàn Trình 26 Phân Quần Thể (End-to-End) & So Sánh Họ Mô Hình

1. **Đánh giá toàn trình 26 lớp bằng 5-Fold Stratified Nested CV (`100%` không rò rỉ dữ liệu)** — toàn bộ quá trình chọn đặc trưng ở cả Tầng 1 và Tầng 2 đều được huấn luyện lại từ đầu trên tập huấn luyện 80% của từng fold (`N = 2.490` cá thể):
   ```bash
   .venv/bin/python src/evaluated_nested_e2e.py \
     --config configs/final_5continents.json \
     --clf-map AFR:LDA_Shrinkage,AMR:LR_C1.0,EAS:LDA_Shrinkage,EUR:LDA_Shrinkage,SAS:LDA_Shrinkage \
     --l1-mode nested_rfe \
     --tag final_9500
   ```
2. **Đối chứng họ mô hình cây (`TreeSHAP`) và mô hình tuyến tính/phân biệt (`LinearSHAP`)** trên cùng các chia tách Nested CV:
   ```bash
   .venv/bin/python src/treeshap_vs_linearshap.py
   ```

---

### Bước 5: Huấn Luyện Mô Hình Hoàn Chỉnh & Sinh Giải Thích `LinearSHAP` Hai Tầng

1. **Huấn luyện mô hình triển khai cuối cùng (`9.550` SNPs = `50` AISNPs Tầng 1 + `9.500` SNPs Tầng 2)** và vẽ các biểu đồ `LinearSHAP` toàn nền (`shap.maskers.Independent`):
   ```bash
   .venv/bin/python src/train_pipeline.py \
     --manifest results/panels_nested/plan_b_final/panel_manifest.json \
     --clf-map AFR:LDA_Shrinkage,AMR:LR_C1.0,EAS:LDA_Shrinkage,EUR:LDA_Shrinkage,SAS:LDA_Shrinkage \
     --tag plan_b_final
   ```
2. **Suy luận trên từng cá thể cụ thể và xuất biểu đồ thác nước (`Waterfall Plot`)** cho cả Tầng 1 và Tầng 2 (ví dụ với mẫu `HG02136` thuộc quần thể `KHV` - người Kinh tại TP. Hồ Chí Minh):
   ```bash
   .venv/bin/python src/predict_and_explain.py \
     --bundle models/bga_nested_plan_b_final_pipeline.joblib \
     --sample-id HG02136 \
     --out-dir results/figures/inference_plan_b
   ```

---

## 4. Bảng Đối Chiếu Kết Quả Thực Nghiệm (Chương 5)

| Nội dung thực nghiệm | Script thực thi | File kết quả đầu ra |
| :--- | :--- | :--- |
| So sánh phân lớp phẳng 5 lớp vs. 26 lớp (`Combined-170`: `98,80%` $\rightarrow$ `44,77%`) | `src/benchmark_flat.py` | `results/tables/flat_benchmark_comparison.csv` |
| Tái sử dụng `Combined-170` cho phân lớp nội lục địa Tầng 2 (`50,73%` trung bình) | `src/benchmark_combined170_all_superpops.py` | `results/tables/tier2_continental_combined170_baseline.csv` |
| Rút gọn đặc trưng Tầng 1 (`168` $\rightarrow$ `50` AISNPs, đạt `98,40%` Nested CV) | `src/benchmark_layer1.py` | `results/tables/layer1_nested_cv_best_by_k_full2504.csv` |
| Chọn đặc trưng Tầng 2 & đối chứng `Ledoit–Wolf LDA` theo từng châu lục | `src/benchmark.py` | `results/tables/{afr,amr,eas,eur,sas}_nested_cv_benchmark*.csv` |
| Xuất bộ `9.500` SNP đồng thuận Tầng 2 theo Plan B | `src/export.py` | `results/panels_nested/plan_b_final/panel_manifest.json` |
| Đối chứng mô hình cây (`TreeSHAP`) vs. Tuyến tính/LDA (`LinearSHAP`) (`+12,90%` đến `+16,32%`) | `src/treeshap_vs_linearshap.py` | `results/tables/nested_treeshap_vs_linear_summary.csv` |
| **Đánh giá toàn trình 26 phân quần thể không rò rỉ dữ liệu (`82,89% ± 1,05%`)** | `src/evaluated_nested_e2e.py` | `results/tables/nested_e2e_26class_final_9500_summary.csv` & `*_per_pop.csv` |
| Đóng gói mô hình hoàn chỉnh, kiểm tra hold-out (`97,79%`) & biểu đồ `LinearSHAP` | `src/train_pipeline.py` | `models/bga_nested_plan_b_final_pipeline.joblib`, `results/figures/nested_plan_b_final/` |
