# BGA Project Handoff & Continuity Context

## 1. Mục tiêu và Định hướng Đề tài
- **Tên đề tài:** Xây dựng hệ thống dự đoán nguồn gốc địa lý - di truyền (Biogeographical Ancestry - BGA) có cấu trúc phân cấp (Hierarchical Classification) và giải thích được (Explainable AI - XAI / SHAP).
- **Các câu hỏi nghiên cứu cốt lõi:**
  1. *Hierarchical BGA có vượt trội hơn Flat Classification không?* (Giải quyết bài toán mất cân bằng khoảng cách di truyền, tránh pha loãng đặc trưng giữa cấp độ lục địa và cấp độ phân vùng).
  2. *SNP nào quyết định từng tầng?* (Tầng 1: Lục địa với Global F_ST cao như rs2814778, rs1426654, rs3827760... Tầng 2: Nội vùng Đông Á với Pairwise F_ST cao như rs671, rs1229984, rs17822931...).
  3. *Tối thiểu hóa số lượng SNP (Feature Minimization):* Tìm tập SNP nhỏ nhất vẫn đảm bảo độ chính xác cao.
  4. *Explainable AI:* Áp dụng TreeSHAP để minh bạch hóa đóng góp của từng alen/kiểu gen cho mỗi ca dự đoán cá thể trong giám định pháp y.

## 2. Tài nguyên & Dữ liệu
- **Dữ liệu nền tảng:** 1000 Genomes Project Phase 3 (2.504 cá thể, 26 quần thể thuộc 5 super-populations: AFR, EUR, EAS, SAS, AMR).
- **Các Panel AISNP đối chiếu:**
  - Kidd 55 AISNPs (Kidd et al., 2014 - FROG-kb)
  - Seldin 128 AISNPs (Kosoy et al., 2009)
  - EUROFORGEN nested panels (128, 88, 55, 28, 20, 12 SNPs)
  - East Asian 170 AISNP panel (Sun et al. / He et al.)
  - Benchmark nghiên cứu Feature Selection + XGBoost trên 26 quần thể (Cai et al., 2024 - Forensic Sci Int).
  - Nghiên cứu 56 AIM-InDel (Liu Liu, Bo-Feng Zhu et al., 2024 - Forensic Sci Int).

## 3. Trạng thái hiện tại tại E:\BGA
- Repo benchmark đã clone: `E:\BGA\forensic-ancestry-benchmark`
- Cấu hình panel: `E:\BGA\data\snp_panels\panels.py` (Kidd-55 và các marker Đông Á)
- Script tải metadata: `E:\BGA\src\download_pipeline.py`
- Tài liệu kiến trúc: `E:\BGA\README.md`

## 4. Kế hoạch công việc tiếp theo (Next Steps)
1. Kiểm tra cấu trúc dữ liệu và các file genotype sẵn có trong `forensic-ancestry-benchmark`.
2. Trích xuất bảng ma trận kiểu gen chuẩn hóa (`genotype_matrix.csv`) cho 2.504 cá thể.
3. Huấn luyện và benchmark mô hình Flat (Random Forest / SVM / XGBoost).
4. Xây dựng và đánh giá mô hình 2 tầng (Hierarchical Pipeline: Root Classifier -> Regional Sub-classifiers).
5. Tích hợp module SHAP (Beeswarm summary plot & Waterfall plot cá thể) để giải thích SNP quyết định từng tầng.
