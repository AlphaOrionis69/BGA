# Hierarchical Biogeographical Ancestry (BGA) & Explainable AI (XAI) System

Hệ thống suy luận nguồn gốc địa lý - di truyền người (**Biogeographical Ancestry - BGA**) theo kiến trúc phân cấp **2 tầng (Hierarchical Classification)** tích hợp **Explainable AI (SHAP)** trên bộ dữ liệu chuẩn quốc tế **1000 Genomes Project Phase 3** (2.504 cá thể thuộc 26 phân quần thể trên 5 siêu quần thể lục địa: `AFR`, `AMR`, `EAS`, `EUR`, `SAS`).

---

## Tổng quan kiến trúc & Kết quả cốt lõi

1. **Vấn đề của phân loại phẳng (Flat Classification):** Khi dùng trực tiếp các panel chuẩn lục địa (`Combined-170`, 168 SNPs sạch) để phân loại thẳng 26 quần thể con, độ chính xác sụp đổ xuống **44.7% – 48.3%** (`5-Fold CV ~44.2% – 44.8%`), dù ở cấp độ 5 châu lục đã đạt **99.00%**.
2. **Kiến trúc 2 tầng dùng các bộ SNP đã chọn lọc đặc trưng:**
   * **Tầng 1 (Continental Routing — 5 châu lục):** Sử dụng **Top 50 SNPs chọn lọc bằng RFE** (rút gọn từ `Combined-170`), đạt **99.04% 5-Fold CV** với `Logistic Regression` (**99.12%** routing End-to-End).
   * **Tầng 2 (Intra-Continental Resolution — 26 quần thể con):** Khai phá *de novo* từ ~60.000–66.000 SNPs độc lập đã lọc QC & cắt tỉa liên kết gen (`MAF ≥ 0.05`, `Call rate > 99%`, `HWE > 10^-5`, `LD r^2 < 0.1`, khoảng cách `> 500 kb`) cho từng châu lục, sử dụng **cấu hình tối ưu `Recommended_500`** (tổng 500 SNPs Tầng 2: `AMR=50`, `EAS=100`, `SAS=100`, `EUR=100`, `AFR=150 Hard-Pair Boosted`).
3. **Tích hợp Dual-Layer XAI (`TreeSHAP` vs `LinearSHAP`):**
   * Đã thử nghiệm toàn diện **10 cấu hình mô hình cây tương thích `TreeSHAP`** (`CatBoost`, `LightGBM`, `XGBoost`, `HistGradientBoosting`, `RandomForest`, `ExtraTrees`). Trên Tầng 1, `LightGBM_d1` (98.15%) và `HistGB_d1` (98.07%) tiệm cận `Logistic Regression` (99.04%), nhưng ở Tầng 2 toàn bộ mô hình cây đều tụt **−5.76% đến −14.12%** do bản chất cộng gộp tuyến tính của hàng trăm SNP vi sai.
   * Chuyển sang **`Logistic Regression` + `LinearSHAP` (`shap.LinearExplainer`) cho cả 2 tầng** mang lại hiệu năng nối tiếp cao nhất: **94.18% End-to-End 26-Class Accuracy** (**94.47% Macro-F1**), vượt trội `Adaptive_Hybrid` (92.61%) và `All_Tree` (79.88%), đồng thời xuất trực tiếp biểu đồ **Beeswarm** và **Waterfall** cho từng cá thể ở cả hai tầng.

---

## Sơ đồ các giai đoạn & Toàn bộ mã nguồn Python (`src/`)

Dưới đây là danh sách đầy đủ **24 tệp Python** trong `src/` được sắp xếp theo đúng trình tự từng giai đoạn thực hiện dự án từ đầu đến pipeline hoàn chỉnh.

### Giai đoạn 1: Tải dữ liệu & Tiền xử lý Tầng 1 (1000 Genomes Phase 3)
| File | Chức năng & Vai trò | Dữ liệu đầu vào / Kết quả đầu ra chính |
| :--- | :--- | :--- |
| [`src/download_pipeline.py`](src/download_pipeline.py) | Tải metadata mẫu 1000 Genomes Phase 3 (2.504 cá thể, 26 quần thể, 5 siêu quần thể) và chuẩn hóa ánh xạ nhãn quần thể. | **Input:** EBI 1000G `.ped` metadata<br>**Output:** `data/raw/` metadata chuẩn hóa |
| [`src/fetch_1000g_genotypes.py`](src/fetch_1000g_genotypes.py) | Trích xuất đa luồng kiểu gen thực tế của toàn bộ 2.504 cá thể qua Ensembl REST API cho các panel chuẩn (`5-AISNP`, `Kidd-55`, `Seldin-128`, `Sun-Li-74`). | **Input:** `data/snp_panels/panels.py`<br>**Output:** Cache JSON tại `data/raw/genotypes/` |
| [`src/prepare_genotypes.py`](src/prepare_genotypes.py) | Ghép nối metadata với cache kiểu gen và mã hóa cộng gộp (`0, 1, 2`) thành các ma trận kiểu gen sạch cho Tầng 1. | **Input:** `data/raw/genotypes/`<br>**Output:** `data/processed/master_genotype_matrix.csv` và `genotype_matrix_{5snp_clean,kidd55,seldin128,combined170,sunli74_eas}.csv` |

---

### Giai đoạn 2: Benchmark phân loại phẳng & Tối ưu đặc trưng / TreeSHAP Tầng 1
| File | Chức năng & Vai trò | Dữ liệu đầu vào / Kết quả đầu ra chính |
| :--- | :--- | :--- |
| [`src/benchmark_flat.py`](src/benchmark_flat.py) | Đánh giá `Linear SVM`, `Random Forest`, `Logistic Regression` trên cả 2 bài toán (5 châu lục vs 26 quần thể phẳng) với 4 panel chuẩn; chứng minh phân loại phẳng 26 lớp chỉ đạt ≤48.3%. | **Input:** `data/processed/genotype_matrix_*.csv`<br>**Output:** `results/tables/flat_benchmark_comparison.csv` |
| [`src/snp_feature_selection_benchmark.py`](src/snp_feature_selection_benchmark.py) | Benchmark 6 thuật toán chọn lọc đặc trưng (`Rosenberg's I_n`, `Global F_ST`, `L1-Lasso`, `RFE`, `mRMR`, `TreeSHAP`) trên `Combined-170` theo kích thước `k ∈ [5..168]` SNPs. | **Input:** `data/processed/genotype_matrix_combined170.csv`<br>**Output:** `results/tables/snp_selection_algorithm_comparison.csv`, `results/tables/snp_rankings_by_algorithm.json` |
| [`src/run_xai_shap_analysis.py`](src/run_xai_shap_analysis.py) | Thử nghiệm tích hợp `TreeSHAP` (`shap.TreeExplainer` + `RandomForestClassifier`) cho Tầng 1 (5 châu lục), xuất biểu đồ Beeswarm và Waterfall mẫu đơn lẻ. | **Input:** `data/processed/genotype_matrix_combined170.csv`<br>**Output:** `results/tables/xai_shap_{global_importance,case_studies}.csv`, `results/figures/xai_shap_*.png` |

---

### Giai đoạn 3: Kiểm chứng thất bại của panel Tầng 1 ở Tầng 2 & Khai phá thí điểm Đông Á (`EAS`)
| File | Chức năng & Vai trò | Dữ liệu đầu vào / Kết quả đầu ra chính |
| :--- | :--- | :--- |
| [`src/benchmark_combined170_all_superpops.py`](src/benchmark_combined170_all_superpops.py) | Đánh giá chéo 5-Fold dùng `Combined-170` để phân loại tiểu quần thể bên trong từng châu lục (`EAS`, `EUR`, `SAS`, `AMR`, `AFR`), chứng minh panel lục địa sụp đổ (41.5%–67.1%). | **Input:** `data/processed/master_genotype_matrix.csv`<br>**Output:** `results/tables/tier2_continental_combined170_baseline.csv` |
| [`src/mine_tier2_east_asia_aisnps.py`](src/mine_tier2_east_asia_aisnps.py) | Khai phá *de novo* từ **60.749 SNPs độc lập** của Đông Á (`CDX, CHB, CHS, JPT, KHV`): tính Pairwise $F_{ST}$ & $I_n$, lập kho ứng viên, benchmark FS + ML và xuất biểu đồ PCA/Confusion Matrix/Heatmap. | **Input:** `data/processed/eas_tier2/eas_60k_matrix.npz`<br>**Output:** `results/tables/tier2_eas_mined_snps_benchmark.csv`, `results/figures/tier2_eas_*.png` |
| [`src/ablate_eas_candidate_pool_size.py`](src/ablate_eas_candidate_pool_size.py) | Khảo sát ảnh hưởng kích thước kho ứng viên theo cặp `M_pair ∈ [5..75]` đến hiệu năng chọn lọc và thời gian tính tại Đông Á (`k=30, 50`). | **Input:** `data/processed/eas_tier2/eas_60k_matrix.npz`<br>**Output:** `results/tables/tier2_eas_candidate_pool_ablation.csv`, `results/figures/tier2_eas_candidate_pool_ablation.png` |
| [`src/benchmark_eas_multik_ablation.py`](src/benchmark_eas_multik_ablation.py) | Khảo sát lưới 2 chiều `M_pair ∈ [15..75]` × `k ∈ [20..100]` với 4 phương pháp FS trên Đông Á (`Linear SVM`, `Logistic Regression`). | **Input:** `data/processed/eas_tier2/eas_60k_matrix.npz`<br>**Output:** `results/tables/tier2_eas_multik_candidate_ablation.csv`, `results/figures/tier2_eas_multik_candidate_ablation.png` |
| [`src/benchmark_tier2_consistent.py`](src/benchmark_tier2_consistent.py) | Đối chiếu nhất quán tại `k=50` và `k=100` trên Đông Á cho `Rosenberg's I_n`, `mRMR`, `L1-Lasso`, `SVM-RFE`. | **Input:** `data/processed/eas_tier2/eas_60k_matrix.npz`<br>**Output:** `results/tables/tier2_eas_consistent_benchmark.csv` |

---

### Giai đoạn 4: Khai phá đồng bộ 5 siêu quần thể, lưới tích Descartes & Xuất Master 500-SNP
| File | Chức năng & Vai trò | Dữ liệu đầu vào / Kết quả đầu ra chính |
| :--- | :--- | :--- |
| [`src/mine_tier2_superpopulation.py`](src/mine_tier2_superpopulation.py) | Pipeline tổng quát cho bất kỳ siêu quần thể nào (`EUR`, `SAS`, `AMR`, `AFR`, `EAS`): chạy PLINK QC + LD pruning, tính Pairwise/Global $F_{ST}$, khảo sát `M_pair`, PCA và confusion matrix. | **Input:** `data/raw/1000G_{SP}/` hoặc `*_unlinked_matrix.npz`<br>**Output:** `results/tables/tier2_{sp}_candidate_pool_ablation.csv`, `results/figures/tier2_{sp}_*.png` |
| [`src/benchmark_all_continents_4algorithms.py`](src/benchmark_all_continents_4algorithms.py) | Chạy chuẩn hóa 4 phương pháp chọn lọc (`Pairwise_Fst`, `L1_Lasso`, `SVM_RFE`, `Random_Forest_MDI`) qua `k ∈ [20..100]` cho `EUR, SAS, AMR, AFR` trên 3 bộ phân loại. | **Input:** `data/processed/{sp}_tier2/{sp}_unlinked_matrix.npz`<br>**Output:** `results/tables/tier2_{eur,sas,amr,afr}_mined_snps_benchmark.csv` |
| [`src/compile_unified_tier2_master_benchmark.py`](src/compile_unified_tier2_master_benchmark.py) | Tổng hợp kết quả đối chiếu toàn cầu giữa panel Tầng 1 (`Combined-170`) và các panel Tầng 2 khai phá mới trên cả 5 châu lục. | **Input:** `results/tables/tier2_*_mined_snps_benchmark.csv`<br>**Output:** `results/tables/tier2_all_continents_master_benchmark.csv`, `results/figures/tier2_all_continents_comparison_vs_k.png` |
| [`src/export_unified_best_snps.py`](src/export_unified_best_snps.py) | Xuất danh sách **Top 100 SNPs tối ưu** (kèm tọa độ Chr/BP, Global/Pairwise $F_{ST}$ và tần số alen theo từng phân quần thể) cho mỗi lục địa và gộp thành bộ **Master 500-SNP**. | **Input:** `*_tier2` matrices & `.bim`<br>**Output:** `results/tables/tier2_{eas,eur,sas,amr,afr}_optimal_panel_snps.csv`, `results/tables/tier2_all_continents_best_snps_top100.csv` |
| [`src/run_cartesian_product_ablation.py`](src/run_cartesian_product_ablation.py) | Chạy lưới tích Descartes **3.200 cấu hình** (`5 siêu quần thể × 4 M_pair × 4 FS × 10 mức k [20..100] × 4 mô hình phân loại`, 5-Fold CV). | **Input:** `data/processed/{sp}_tier2/`<br>**Output:** `results/tables/tier2_cartesian_ablation_{sp}.csv`, `results/tables/tier2_cartesian_master_benchmark.csv` |
| [`src/plot_cartesian_analysis.py`](src/plot_cartesian_analysis.py) | Vẽ biểu đồ xác định ngưỡng tối thiểu $k^*$ đạt $\ge 90\%$ và đường giao cắt EAS/SAS từ bảng kết quả tích Descartes. | **Input:** `results/tables/tier2_cartesian_master_benchmark.csv`<br>**Output:** `results/figures/tier2_cartesian_threshold_and_crossover.png` |

---

### Giai đoạn 5: Tối ưu chuyên sâu & Hard-Pair Boosting cho Châu Phi (`AFR`)
| File | Chức năng & Vai trò | Dữ liệu đầu vào / Kết quả đầu ra chính |
| :--- | :--- | :--- |
| [`src/optimize_afr_deep_dive.py`](src/optimize_afr_deep_dive.py) | Khảo sát chuyên sâu cho AFR (tăng quy mô `k` lên `50..200`, thử nghiệm `Hard-Pair Boosting` và 9 bộ phân loại nâng cao gồm SVM, LR, LDA Shrinkage, MLP, HistGradientBoosting). | **Input:** `data/processed/afr_tier2/afr_unlinked_matrix.npz`<br>**Output:** `results/tables/tier2_afr_deep_dive_optimization.csv`, `results/figures/tier2_afr_deep_dive_optimization.png` |
| [`src/run_afr_harmonized_cartesian.py`](src/run_afr_harmonized_cartesian.py) | Đồng bộ hóa lưới khảo sát `M_pair ∈ [20, 30, 40, 50]` của Châu Phi cho khớp hoàn toàn với 4 châu lục còn lại và cập nhật bảng tổng hợp 3.200 cấu hình. | **Input:** `data/processed/afr_tier2/afr_unlinked_matrix.npz`<br>**Output:** Cập nhật `tier2_cartesian_ablation_afr.csv` và `tier2_cartesian_master_benchmark.csv` |
| [`src/run_afr_systematic_boosting.py`](src/run_afr_systematic_boosting.py) | Chạy lưới **Hard-Pair Boosting có hệ thống** (`M_base ∈ [20..50] × λ ∈ [1..4] × 15 mức k ∈ [20..150]`, 960 cấu hình) tập trung vào 5 cặp khó nhất ($\bar{F}_{ST}^{\text{genome}} < 0.005$: `ESN vs YRI`, `ACB vs YRI`, `GWD vs MSL`, `ACB vs ESN`, `ACB vs ASW`), ghi nhận Recall của cả 7 nhóm con AFR. | **Input:** `data/processed/afr_tier2/afr_unlinked_matrix.npz`<br>**Output:** `results/tables/tier2_afr_systematic_boosting_benchmark.csv` |

---

### Giai đoạn 6 & 7: Thẩm định TreeSHAP vs LinearSHAP, Full Pipeline 2 tầng & Suy luận mẫu đơn lẻ
| File | Chức năng & Vai trò | Dữ liệu đầu vào / Kết quả đầu ra chính |
| :--- | :--- | :--- |
| [`src/benchmark_all_tree_models_treeshap.py`](src/benchmark_all_tree_models_treeshap.py) | Kiểm chứng tương thích `TreeExplainer` và benchmark 5-Fold CV toàn diện **10 thuật toán cây** (`CatBoost`, `LightGBM`, `XGBoost`, `HistGradientBoosting`, `RandomForest`, `ExtraTrees`) so với `Logistic Regression` và `Linear SVM` qua cả Tầng 1 và 5 vùng Tầng 2. | **Input:** Panel chọn lọc L1 (50 SNPs) + L2 (`Recommended_500`)<br>**Output:** `results/tables/all_tree_models_treeshap_benchmark.csv`, `results/figures/all_tree_models_comparison.png` |
| [`src/bga_pipeline_models.py`](src/bga_pipeline_models.py) | Module dùng chung chứa wrapper `LabelEncodedXGB` giúp serialize/deserialize mô hình ổn định qua `joblib`. | Import bởi các script huấn luyện & suy luận pipeline. |
| [`src/train_full_hierarchical_xai_pipeline.py`](src/train_full_hierarchical_xai_pipeline.py) | **Script tổng hợp cuối cùng của hệ thống:** đối chiếu End-to-End 26 lớp (`All_Tree` vs `Adaptive_Hybrid` vs `All_Linear`) cho cả 2 cấu hình `Recommended_500` và `Uniform_Master500`, xuất panel AFR Boosted-150, huấn luyện bản production (`All_Linear` + `LinearSHAP` 2 tầng, **94.18% End-to-End**), xuất Beeswarm/Waterfall 2 tầng và lưu bundle `.joblib`. | **Input:** Aligned 2.490 mẫu (L1 50 SNPs RFE + L2 panels)<br>**Output:** `models/bga_full_pipeline.joblib`, `results/tables/tier2_afr_boosted150_panel_snps.csv`, `results/tables/full_pipeline_*.csv`, `results/figures/full_pipeline_comparison.png`, `results/figures/pipeline_*.png` |
| [`src/predict_and_explain_sample.py`](src/predict_and_explain_sample.py) | Script CLI suy luận đầu-cuối cho một mẫu cá thể bất kỳ: nạp `models/bga_full_pipeline.joblib`, dự đoán Tầng 1 $\to$ Tầng 2, in top marker đóng góp và xuất 2 biểu đồ Waterfall giải trình từng tầng. | **Input:** `--sample-id` (vd: `HG02136`, `NA19225`, `HG03280`, `NA20862`)<br>**Output:** Báo cáo console + `results/figures/inference_{SID}_layer{1,2}_waterfall.png` |

---

## Hướng dẫn chạy lại Pipeline & Suy luận thực tế

Đảm bảo đã kích hoạt môi trường `.venv` (có sẵn `scikit-learn`, `xgboost`, `lightgbm`, `catboost`, `shap`, `joblib`):

```bash
# 1. (Tùy chọn) Kiểm chứng so sánh toàn bộ 10 mô hình cây tương thích TreeSHAP vs Linear:
.venv/bin/python src/benchmark_all_tree_models_treeshap.py

# 2. Huấn luyện, kiểm định chéo End-to-End 26 lớp và lưu Full Pipeline + Dual-Layer LinearSHAP:
.venv/bin/python src/train_full_hierarchical_xai_pipeline.py

# 3. Chạy dự đoán & xuất biểu đồ Waterfall 2 tầng cho mẫu cá thể cụ thể:
.venv/bin/python src/predict_and_explain_sample.py --sample-id HG02136   # Kinh Việt Nam (EAS / KHV)
.venv/bin/python src/predict_and_explain_sample.py --sample-id HG03280   # Esan Nigeria (AFR / ESN)
.venv/bin/python src/predict_and_explain_sample.py --sample-id NA19225   # Yoruba Nigeria (AFR / YRI)
.venv/bin/python src/predict_and_explain_sample.py --sample-id NA20862   # Gujarati Ấn Độ (SAS / GIH)
```

---

## Slide trình chiếu & Tài liệu thuyết minh (`slides/`)

* [`slides/bga_tier2_all_continents_slides.tex`](slides/bga_tier2_all_continents_slides.tex) — Bộ slide Beamer hoàn chỉnh (10 slide) về chuẩn hóa Tầng 2 và chiến lược tăng cường Châu Phi.
* [`slides/SLIDE_EXPLANATIONS_AND_TALKING_POINTS.md`](slides/SLIDE_EXPLANATIONS_AND_TALKING_POINTS.md) — Tài liệu thuyết minh chi tiết, giải thích tham số lọc sinh học, công thức $F_{ST}$ và bảng số liệu.
* [`slides/EXPLAINABLE_AI_TREESHAP_GUIDE.md`](slides/EXPLAINABLE_AI_TREESHAP_GUIDE.md) — Hướng dẫn trực quan về lý thuyết SHAP, cách đọc Waterfall plot và Beeswarm plot kèm liên kết ảnh thực nghiệm.

---

## Cấu trúc thư mục dự án

```text
BGA/
├── data/
│   ├── snp_panels/         # Định nghĩa panel AISNP chuẩn (Kidd-55, Seldin-128, Sun-Li-74)
│   ├── raw/                # Dữ liệu PLINK thô theo châu lục & cache genotype JSON
│   └── processed/          # Ma trận kiểu gen Tầng 1 (.csv) và Tầng 2 đã lọc LD (.npz)
├── models/
│   └── bga_full_pipeline.joblib   # Production bundle (All_Linear + LinearSHAP 2 tầng)
├── results/
│   ├── tables/             # Bảng benchmark (.csv), ranking (.json) và danh sách SNP tối ưu
│   └── figures/            # Biểu đồ so sánh, PCA, Confusion Matrix, Beeswarm & Waterfall SHAP
├── slides/                 # Mã nguồn Beamer LaTeX và tài liệu thuyết minh
└── src/                    # 24 tệp Python từ bước tải dữ liệu đến Full Pipeline & XAI
```
