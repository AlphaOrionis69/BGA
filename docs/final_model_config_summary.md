# Tóm tắt Cấu hình Mô hình Cuối cùng (`bga_nested_plan_b_final_pipeline.joblib`)

Tài liệu này tổng hợp đầy đủ cấu hình Tầng 1, Tầng 2, XAI (`LinearSHAP`), và kết quả đánh giá không rò rỉ dữ liệu (**5-Fold Nested CV End-to-End 26 lớp**) cho mô hình phân cấp BGA đã tinh chỉnh.

- **File mô hình production:** [`models/bga_nested_plan_b_final_pipeline.joblib`](../models/bga_nested_plan_b_final_pipeline.joblib) (~169 MB)
- **File cấu hình nguồn:** [`configs/final_5continents.json`](../configs/final_5continents.json)
- **Manifest panel đã xuất (Plan B):** [`results/panels_nested/plan_b_final/panel_manifest.json`](../results/panels_nested/plan_b_final/panel_manifest.json)
- **Tổng số SNP của toàn hệ thống:** **9.550 SNPs** (`50` SNPs Tầng 1 + `9.500` SNPs Tầng 2)
- **Tập dữ liệu huấn luyện cuối:** 2.490 mẫu 1000 Genomes Phase 3 căn chỉnh (thuộc 5 siêu quần thể, 26 phân quần thể)

---

## 1. Cấu hình Tầng 1 (Layer 1 — Định tuyến 5 Siêu quần thể)

| Hạng mục | Cấu hình chi tiết |
| :--- | :--- |
| **Bài toán** | Phân loại 5 siêu quần thể lục địa (`AFR`, `AMR`, `EAS`, `EUR`, `SAS`) |
| **Nguồn dữ liệu** | `data/processed/master_genotype_matrix.csv` (2.490 mẫu căn chỉnh) |
| **Tập đặc trưng trong model cuối** | **50 SNPs cố định** (Top-50 `RFE (Recursive Elimination)` từ `results/tables/snp_rankings_by_algorithm.json`; top 5: `rs1426654`, `rs2814778`, `rs1800414`, `rs16891982`, `rs3827760`) |
| **Đánh giá không rò rỉ (Nested CV)** | Trong `src/evaluated_nested_e2e.py --l1-mode nested_rfe`: chọn mới Top-50 SNPs bằng `LinearSVC-RFE` (`C=0.05`, `drop_frac=0.25`, `min_step=25`, `coef_agg=l2_sq`) **bên trong từng fold train** từ 183 cột `_add` |
| **Mô hình phân loại** | `LR_C1.0` — `LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, random_state=42)` |
| **Bộ giải thích XAI** | `LinearSHAP` (`shap.LinearExplainer` với full-background `shap.maskers.Independent(X_bg, max_samples=len(X_bg))`, không subsampling 100 mẫu) |

---

## 2. Cấu hình Tầng 2 (Layer 2 — Phân giải 26 Phân quần thể nội vùng)

- **Chiến lược xuất panel cố định:** **Plan B (5-Fold Consensus / Stability Selection)** qua `src/export.py` (`n_splits=5`, `random_state=42`): chạy chọn đặc trưng trong từng fold train 80%, sau đó xếp hạng toàn bộ SNP theo `(Fold_Frequency giảm dần, Mean_Fold_Rank tăng dần)` và lấy Top-`k`.
- **Tiền xử lý kiểu gen:** Ma trận liều alen thô (`0, 1, 2`, không scaling) từ các file `.npz` đã lọc LD của từng châu lục.
- **Bộ giải thích XAI:** `LinearSHAP` (`shap.LinearExplainer` + full-background `Independent` masker) cho cả 5 châu lục.

### Bảng cấu hình chi tiết theo từng châu lục

| Châu lục | Số quần thể con | `k` SNPs | Candidate Pool (`Weighted Fst`) | Thuật toán chọn SNP | Tham số `Weighted Pairwise Fst` (`fst_params`) | Tham số FS (`fs_params`) | Mô hình Tầng 2 (`clf_map`) | File Panel (Plan B) |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| **AFR** | 7 (`ACB, ASW, ESN, GWD, LWK, MSL, YRI`) | **1.500** | 25.000 | `Pairwise_Fst` | `weight_power=1.5`, `top_m=500`, `max_weight_ratio=4.0`, `denom_eps=1e-5` | *(trực tiếp từ Weighted Fst)* | `LDA_Shrinkage` (`solver='lsqr'`, `shrinkage='auto'`) | `results/panels_nested/plan_b_final/tier2_afr_k1500_snps.csv` |
| **AMR** | 4 (`CLM, MXL, PEL, PUR`) | **1.000** | 12.000 | `SVM_RFE` | `weight_power=0.0` *(equal round-robin)*, `top_m=500`, `max_weight_ratio=1.0` | `LinearSVC(C=0.05, max_iter=1000, dual=True)`, `drop_frac=1000`, `min_step=100`, `n_features_to_select=100`, `coef_agg='l2_sq'` | `LR_C1.0` (`LogisticRegression(C=1.0, max_iter=1000)`) | `results/panels_nested/plan_b_final/tier2_amr_k1000_snps.csv` |
| **EAS** | 5 (`CDX, CHB, CHS, JPT, KHV`) | **1.000** | 20.000 | `Pairwise_Fst` | `weight_power=1.2`, `top_m=500`, `max_weight_ratio=3.5`, `denom_eps=1e-5` | *(trực tiếp từ Weighted Fst)* | `LDA_Shrinkage` (`solver='lsqr'`, `shrinkage='auto'`) | `results/panels_nested/plan_b_final/tier2_eas_k1000_snps.csv` |
| **EUR** | 5 (`CEU, FIN, GBR, IBS, TSI`) | **3.000** | 15.000 | `Pairwise_Fst` | `weight_power=1.5`, `top_m=500`, `max_weight_ratio=4.0`, `denom_eps=1e-5` | *(trực tiếp từ Weighted Fst)* | `LDA_Shrinkage` (`solver='lsqr'`, `shrinkage='auto'`) | `results/panels_nested/plan_b_final/tier2_eur_k3000_snps.csv` |
| **SAS** | 5 (`BEB, GIH, ITU, PJL, STU`) | **3.000** | 15.000 | `SVM_RFE` | `weight_power=1.5`, `top_m=500`, `max_weight_ratio=4.0`, `denom_eps=1e-5` | `LinearSVC(C=0.05, max_iter=1500, dual=True)`, `drop_frac=0.2`, `min_step=100`, `n_features_to_select=100`, `coef_agg='max_abs'` | `LDA_Shrinkage` (`solver='lsqr'`, `shrinkage='auto'`) | `results/panels_nested/plan_b_final/tier2_sas_k3000_snps.csv` |

---

## 3. Kết quả Đánh giá Chuẩn (Để đưa vào Báo cáo)

### A. Kết quả 5-Fold Nested CV End-to-End 26 lớp — **100% Leak-Free**
Nguồn: [`results/tables/nested_e2e_26class_final_9500_summary.csv`](../results/tables/nested_e2e_26class_final_9500_summary.csv) (từ `src/evaluated_nested_e2e.py`, cả Tầng 1 và Tầng 2 đều chọn SNP hoàn toàn bên trong từng fold train 80%).

| Giai đoạn | Phương pháp chọn SNP | Mô hình | Số SNP | Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) | Balanced Acc |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Layer 1 (5 siêu quần thể)** | `L1_nested_rfe` | `LR_C1.0` | 50 | **97.83% ± 0.56%** | **97.44% ± 0.67%** | 97.34% |
| **Layer 2 Oracle — AFR** | `Pairwise_Fst` | `LDA_Shrinkage` | 1.500 | **84.04% ± 2.49%** | **81.19% ± 2.80%** | 80.70% |
| **Layer 2 Oracle — AMR** | `SVM_RFE` | `LR_C1.0` | 1.000 | **90.20% ± 2.81%** | **88.83% ± 3.80%** | 88.30% |
| **Layer 2 Oracle — EAS** | `Pairwise_Fst` | `LDA_Shrinkage` | 1.000 | **84.76% ± 3.62%** | **84.80% ± 3.58%** | 84.84% |
| **Layer 2 Oracle — EUR** | `Pairwise_Fst` | `LDA_Shrinkage` | 3.000 | **83.29% ± 2.74%** | **82.17% ± 3.17%** | 82.34% |
| **Layer 2 Oracle — SAS** | `SVM_RFE` | `LDA_Shrinkage` | 3.000 | **82.63% ± 4.32%** | **82.96% ± 4.14%** | 82.97% |
| **End-to-End 26 lớp (Leak-Free)** | `Hierarchical_Nested_CV` | `L1_LR_C1.0 + L2_ClfMap` | **9.550** | **82.89% ± 1.05%** | **82.65% ± 1.46%** | **81.70%** |

> Chi tiết Recall / Precision / F1 cho từng phân quần thể trong 26 nhóm: [`results/tables/nested_e2e_26class_final_9500_per_pop.csv`](../results/tables/nested_e2e_26class_final_9500_per_pop.csv).

### B. Kết quả Holdout 80/20 trên Panel cố định (Chỉ dùng kiểm chứng Pipeline & XAI)
Nguồn: [`results/tables/nested_plan_b_final_holdout_summary.csv`](../results/tables/nested_plan_b_final_holdout_summary.csv) (`train_pipeline.py`).
- Layer 1 Holdout (`N=498`): `98.39%` | End-to-End 26-Class Holdout: `97.79%` (Layer 2: AFR `97.71%`, AMR/EAS/EUR/SAS `100.0%`).
- **Lưu ý quan trọng:** Các con số Holdout này được đánh giá trên tập SNP đã chốt trước (`fixed` 50 SNPs L1 và `Plan B` 9.500 SNPs L2) nên **có rò rỉ chọn đặc trưng** — chỉ dùng để kiểm tra tích hợp pipeline và vẽ biểu đồ XAI (`results/figures/nested_plan_b_final/`), **không dùng thay thế con số Nested CV (82.89%) trong báo cáo**.

---

## 4. Các Script & Lệnh Tái lập Pipeline

1. **Benchmark tinh chỉnh từng châu lục:** `src/benchmark.py`
2. **Xuất panel cố định (Plan B):**
   ```bash
   .venv/bin/python src/export.py --mode plan_b --config configs/final_5continents.json --out-dir results/panels_nested/plan_b_final
   ```
3. **Đánh giá Nested CV 5-Fold End-to-End 26 lớp (100% leak-free):**
   ```bash
   .venv/bin/python src/evaluated_nested_e2e.py \
     --config configs/final_5continents.json \
     --clf-map AFR:LDA_Shrinkage,AMR:LR_C1.0,EAS:LDA_Shrinkage,EUR:LDA_Shrinkage,SAS:LDA_Shrinkage \
     --l1-mode nested_rfe --tag final_9500
   ```
4. **Huấn luyện model production & xuất biểu đồ Dual-Layer LinearSHAP:**
   ```bash
   .venv/bin/python src/train_pipeline.py \
     --manifest results/panels_nested/plan_b_final/panel_manifest.json \
     --clf-map AFR:LDA_Shrinkage,AMR:LR_C1.0,EAS:LDA_Shrinkage,EUR:LDA_Shrinkage,SAS:LDA_Shrinkage \
     --tag plan_b_final
   ```
5. **Suy luận & giải trình mẫu đơn lẻ:**
   ```bash
   .venv/bin/python src/predict_and_explain.py \
     --bundle models/bga_nested_plan_b_final_pipeline.joblib \
     --sample-id HG02136 \
     --out-dir results/figures/inference_plan_b
   ```
