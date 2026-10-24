# Biogeographical Ancestry (BGA) Analysis System

Hệ thống phân tích và dự đoán nguồn gốc địa lý - di truyền (BGA) dựa trên mô hình phân cấp (Hierarchical Classification) và giải thích được bằng Explainable AI (XAI / SHAP).

## Cấu trúc thư mục
- `references/`: Chứa các tài liệu, repo tham khảo (ví dụ: forensic-ancestry-benchmark).
- `data/snp_panels/`: Danh sách rsID các panel chuẩn (Kidd-55, Seldin-128, EUROFORGEN, East Asian 170).
- `data/raw/`: Dữ liệu thô tải về từ 1000 Genomes.
- `data/processed/`: Bảng ma trận kiểu gen (Genotype Matrix) đã được tiền xử lý.
- `src/`: Mã nguồn mô hình, tiền xử lý và giải thích XAI.
- `notebooks/`: Thử nghiệm, EDA và trực quan hóa kết quả.
