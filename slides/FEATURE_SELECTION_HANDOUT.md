# TÀI LIỆU ÔN TẬP TOÀN DIỆN (HANDOUT)
## TỐI THIỂU HÓA TẬP MARKER AISNP PHÁP Y (FEATURE SELECTION)
### Nghiên cứu Tối ưu hóa trên Panel Combined-170 với Quần thể 1000 Genomes Phase 3

---

## MỤC LỤC
1. [Tổng quan Bối cảnh, Dữ liệu & Bài toán Đặt ra](#1-tổng-quan-bối-cảnh-dữ-liệu--bài-toán-đặt-ra)
2. [Chi tiết 7 Thuật toán Chọn lọc Đặc trưng Đã Thực Nghiệm](#2-chi-tiết-7-thuật-toán-chọn-lọc-đặc-trưng-đã-thực-nghiệm)
   - [2.1 Bốn thuật toán cốt lõi](#21-bốn-thuật-toán-cốt-lõi-rosenbergs-i_n-mrmr-lasso-l_1-rfe)
   - [2.2 Ba thuật toán mở rộng (TreeSHAP, RF-MDI, $F_{ST}$)](#22-ba-thuật-toán-mở-rộng-treeshap-random-forest-mdi-wrights-f_st)
3. [Giải mã Hiệu năng: Vì sao Thuật toán Đa biến Vượt trội hơn Đơn biến?](#3-giải-mã-hiệu-năng-vì-sao-thuật-toán-đa-biến-vượt-trội-hơn-đơn-biến)
4. [Hệ thống 6 Thước đo Đánh giá Đa chiều](#4-hệ-thống-6-thước-đo-đánh-giá-đa-chiều)
5. [Kết quả Thực nghiệm & Bảng Benchmark Chi Tiết](#5-kết-quả-thực-nghiệm--bảng-benchmark-chi-tiết)
6. [Hai Tập Con Đề Xuất Tối Ưu & Hiện tượng Thanh lọc Nhiễu](#6-hai-tập-con-đề-xuất-tối-ưu--hiện-tượng-thanh-lọc-nhiễu)
7. [Luận cứ Sinh học Quần thể của các Locus Trụ Cột](#7-luận-cứ-sinh-học-quần-thể-của-các-locus-trụ-cột)
8. [Hướng Phát triển Tiếp theo: Mô hình Phân tầng (Hierarchical BGA)](#8-hướng-phát-triển-tiếp-theo-mô-hình-phân-tầng-hierarchical-bga)
9. [Từ điển Thuật ngữ Cốt lõi (Glossary)](#9-từ-điển-thuật-ngữ-cốt-lõi-glossary)

---

## 1. TỔNG QUAN BỐI CẢNH, DỮ LIỆU & BÀI TOÁN ĐẶT RA

### 1.1 Quần thể Dữ liệu Nghiên cứu
- **Nguồn dữ liệu:** Dự án 1000 Genomes Project Phase 3.
- **Tổng số mẫu:** **2.504 cá thể** độc lập thuộc 5 đại lục (Super-populations):
  1. **AFR (Châu Phi):** 661 mẫu (26.4%)
  2. **EAS (Đông Á):** 504 mẫu (20.1%)
  3. **EUR (Châu Âu):** 503 mẫu (20.1%)
  4. **SAS (Nam Á):** 489 mẫu (19.5%)
  5. **AMR (Châu Mỹ):** 347 mẫu (13.9%)
- **Đặc trưng:** Dữ liệu có sự chênh lệch số lượng mẫu tự nhiên giữa các nhóm (AFR đông nhất 661 mẫu, AMR ít nhất 347 mẫu).

### 1.2 Panel Gốc Combined-170
- Được xây dựng bằng cách hợp nhất 2 bộ marker pháp y kinh điển của thế giới:
  - **Kidd-55:** Panel của Kenneth Kidd (Đại học Yale, Mỹ).
  - **Seldin-128:** Panel của Michael Seldin (Đại học UC Davis, Mỹ).
- Sau khi loại bỏ các marker trùng lặp và làm sạch tiền xử lý (kiểm tra tỷ lệ khuyết thiếu $0\%$), panel giữ lại **168 SNPs sạch**.
- **Mã hóa dữ liệu:** Liều alen cộng gộp (Additive Allele Dosage): $0, 1, 2$ (tương ứng với số lượng alen đột biến/thứ cấp mang trong kiểu gen).

### 1.3 Vì sao Panel gốc đạt 99.00% Accuracy mà vẫn phải Tối thiểu hóa (Feature Selection)?
1. **Gánh nặng chi phí xét nghiệm:** Trong giám định pháp y hình sự hoặc phân tích mẫu hài cốt, chi phí hóa chất khuếch đại (Multiplex PCR) và giải trình tự (Targeted NGS) tăng tỷ lệ thuận với số lượng marker.
2. **Khó khăn với mẫu ADN hiện trường suy thoái:** Mẫu ADN tại hiện trường (mẩu xương cũ, vết máu khô lâu ngày, nước bọt ít) thường bị đứt gãy, nồng độ rất thấp ($< 100\text{ pg}$). Rất khó để khuếch đại đồng thời 168 vị trí mà không bị rớt alen (allele dropout).
3. **Dư thừa thông tin di truyền (Multicollinearity):** Nhiều SNP nằm gần nhau trên cùng một nhiễm sắc thể hoặc nằm trong cùng khối liên kết di truyền (Linkage Disequilibrium - LD), dẫn đến việc mang thông tin trùng lặp, gây lãng phí tài nguyên và làm mô hình bị quá khớp nhẹ (overfitting).

### 1.4 Mục tiêu của Đề tài
- Tìm ra tập con marker nhỏ nhất ($k \ll 168$, hướng tới mốc **25–30 SNPs**) mà:
  - Vẫn duy trì độ chính xác phân loại 5 đại lục $\ge 98\%$.
  - Bảo vệ vững chắc độ nhạy trên quần thể khó nhận diện nhất là nhóm hỗn huyết Châu Mỹ (**AMR Recall $\ge 90\%$**).

---

## 2. CHI TIẾT 7 THUẬT TOÁN CHỌN LỌC ĐẶC TRƯNG ĐÃ THỰC NGHIỆM

```mermaid
flowchart TD
    ROOT["Không gian 168 SNPs Ban đầu"] --> F_UNIVAR["1. Filter Đơn biến"]
    ROOT --> F_HYBRID["2. Filter Lai"]
    ROOT --> EMBED["3. Embedded (Nhúng)"]
    ROOT --> WRAP["4. Wrapper (Vỏ bọc)"]
    
    F_UNIVAR --> In["Rosenberg's I_n<br/>(Thông tin tương hỗ độc lập)"]
    F_UNIVAR --> Fst["Wright's F_ST<br/>(Phương sai tần số alen)"]
    
    F_HYBRID --> mRMR["mRMR<br/>(Cực đại thông tin - Cực tiểu tương quan)"]
    
    EMBED --> Lasso["Lasso L1-Regularization<br/>(Hình học Polytope ép w=0)"]
    EMBED --> TreeSHAP["TreeSHAP<br/>(Lý thuyết trò chơi Shapley)"]
    EMBED --> RF_MDI["Random Forest MDI<br/>(Độ giảm bất thuần Gini)"]
    
    WRAP --> RFE["Recursive Feature Elimination<br/>(Cắt tỉa đệ quy & Tái thích nghi)"]
```

---

### 2.1 Bốn Thuật Toán Cốt Lõi (Được trình bày trong Slide)

#### (1) Rosenberg's Informativeness for Assignment ($I_n$)
- **Phân loại:** Bộ lọc Đơn biến (Univariate Filter).
- **Công thức toán học:**
  $$I_n = -\sum_{j=1}^M \bar{p}_j \ln \bar{p}_j + \frac{1}{K}\sum_{k=1}^K \sum_{j=1}^M p_{kj} \ln p_{kj}$$
  *Trong đó:*
  - $K = 5$: Số lượng đại lục.
  - $M = 2$: Số alen của SNP (biallelic).
  - $p_{kj}$: Tần số của alen $j$ trong đại lục $k$.
  - $\bar{p}_j = \frac{1}{K}\sum_{k=1}^K p_{kj}$: Tần số trung bình của alen $j$ trên toàn cầu.
- **Bản chất toán học:** $I_n$ chính là **Lượng thông tin tương hỗ (Mutual Information)**:
  $$I_n = H(\text{Alen}) - H(\text{Alen} \mid \text{Đại lục})$$
  Nó đo lường mức độ giảm bớt sự mơ hồ (entropy) về nguồn gốc đại lục của một cá thể sau khi ta biết được alen tại locus này.
- **Ưu điểm:** Tính toán tức thì, trực quan, có ý nghĩa di truyền học quần thể rõ ràng, là tiêu chuẩn quốc tế truyền thống.
- **Nhược điểm chí mạng:** Đánh giá từng SNP hoàn toàn tách biệt, bị "mù" trước sự tương quan liên kết gen (LD) giữa các marker, dễ gom các marker đo cùng một nhóm dân số.

---

#### (2) mRMR (Minimum Redundancy Maximum Relevance)
- **Phân loại:** Bộ lọc Lai (Hybrid Filter).
- **Công thức toán học:**
  $$\max_{x_j \notin S} \left[ \underbrace{I(x_j; Y)}_{\text{Max Relevance}} - \underbrace{\frac{1}{|S|}\sum_{s \in S} |Corr(x_j, x_s)|}_{\text{Min Redundancy}} \right]$$
  *Trong đó:*
  - $S$: Tập hợp các SNP đã được chọn vào danh sách.
  - $x_j$: SNP ứng viên đang xem xét để nạp tiếp.
  - $Y$: Nhãn đại lục mục tiêu.
  - $I(x_j; Y)$: Thông tin tương hỗ giữa SNP $x_j$ và đại lục $Y$.
  - $\frac{1}{|S|}\sum |Corr(x_j, x_s)|$: Mức độ tương quan trung bình giữa SNP $x_j$ với các SNP đã có trong $S$.
- **Bản chất:** "Không bỏ tất cả trứng vào một giỏ". Nếu một SNP có thông tin phân loại rất cao nhưng lại tương quan mạnh với một SNP đã có trong tập (cùng khối LD), nó sẽ bị trừ điểm dư thừa rất nặng.
- **Ưu điểm:** Chủ động chống chọn trùng marker liên kết di truyền, tăng độ bao phủ đều trên toàn hệ gen.
- **Nhược điểm:** Là thuật toán tham lam (greedy forward selection), chọn từng bước một mà không tối ưu trực tiếp trên mô hình dự đoán.

---

#### (3) Lasso $L_1$-Regularization
- **Phân loại:** Phương pháp Nhúng Đa biến (Embedded Method).
- **Hàm mục tiêu tối ưu:**
  $$\min_{W} \left\{ \underbrace{-\sum_{i=1}^N \sum_{c=1}^K y_{ic} \ln \left(\frac{e^{w_c^T x_i}}{\sum_{m} e^{w_m^T x_i}}\right)}_{\text{Hàm mất mát Cross-Entropy } \mathcal{L}(W)} + \underbrace{\lambda \sum_{c=1}^K \sum_{j=1}^M |w_{cj}|}_{\text{Số hạng phạt chuẩn } L_1} \right\}$$
- **Cơ chế Hình học (Tại sao $L_1$ ép trọng số về 0 còn $L_2$ thì không?):**
  - Chuẩn $L_2$ (Ridge, $\sum w^2 \le t$) tạo ra vùng ràng buộc là một **hình cầu tròn trơn**. Đường đồng mức hàm mất mát tiếp xúc tại các điểm cong bất kỳ $\to$ Trọng số chỉ bị thu nhỏ chứ hầu như **không bao giờ bằng đúng 0**.
  - Chuẩn $L_1$ (Lasso, $\sum |w| \le t$) tạo ra vùng ràng buộc là một **khối đa diện (polytope) có các "đỉnh nhọn" (corners) nằm ngay trên các trục tọa độ** (nơi một hoặc nhiều $w = 0$). Khi đường đồng mức bung rộng, xác suất chạm vào đỉnh nhọn trên trục tọa độ là cực lớn $\to$ Ép hàng loạt trọng số của marker dư thừa về **chính xác bằng 0**.
- **Ưu điểm:** Loại bỏ triệt để hiện tượng đa cộng tuyến (multicollinearity), chọn ra tập marker độc lập đa chiều chỉ trong 1 lần huấn luyện; hiệu năng đứng đầu ở các mốc siêu tinh gọn ($k \le 25$).
- **Nhược điểm:** Cần tìm siêu tham số phạt $\lambda$ tối ưu qua kiểm chuẩn chéo (5-Fold CV).

---

#### (4) Recursive Feature Elimination (RFE)
- **Phân loại:** Phương pháp Vỏ bọc Đa biến (Wrapper Method).
- **Chu trình Đệ quy 4 Bước:**
  1. **Bước 1 (Huấn luyện):** Huấn luyện mô hình Logistic Regression đa thức trên tập marker hiện tại.
  2. **Bước 2 (Xếp hạng):** Tính độ lớn vector trọng số của từng marker:
     $$\text{Score}(j) = \|w_j\|_2^2 = \sum_{c=1}^5 w_{cj}^2$$
  3. **Bước 3 (Cắt tỉa):** Loại bỏ marker có điểm số thấp nhất ($j_{\min}$).
  4. **Bước 4 (Tái thích nghi):** Huấn luyện lại mô hình từ đầu với tập marker còn lại $\to$ Lặp lại đệ quy cho đến khi còn đúng $k$ SNPs.
- **Bản chất "Bổ trợ Thông tin Đa biến" (Multivariate Synergy):**
  - Khác với xếp hạng 1 lần rồi cắt thẳng, RFE **huấn luyện lại sau mỗi lần cắt**. Khi 1 marker bị loại bỏ, các marker còn lại sẽ tự động điều chỉnh trọng số để "bù đắp" lượng thông tin vừa mất.
  - Nhờ đó, RFE tìm được những tổ hợp marker khi đứng riêng lẻ thì bình thường, nhưng khi kết hợp lại thì bù trừ góc khuất cho nhau cực tốt.
- **Ưu điểm:** Tối ưu hóa trực tiếp trên mô hình backbone, hiệu năng dẫn đầu tuyệt đối ở mốc $k=30$ và $k=40$.
- **Nhược điểm:** Chi phí tính toán cao hơn do phải huấn luyện lặp đi lặp lại hàng trăm lần.

---

### 2.2 Ba Thuật Toán Mở Rộng (Trong Benchmark 7 Thuật Toán)

#### (5) TreeSHAP (SHapley Additive exPlanations)
- **Phân loại:** Phương pháp Nhúng giải thích được (Explainable AI - XAI).
- **Nguyên lý:** Dựa trên **Lý thuyết Trò chơi Hợp tác (Cooperative Game Theory)** của Lloyd Shapley (giải Nobel Kinh tế). Mỗi SNP được xem như một "người chơi" trong một đội bóng. Giá trị Shapley ($\phi_j$) đo lường sự đóng góp biên (marginal contribution) trung bình của SNP $x_j$ khi nó được thêm vào tất cả các liên minh con có thể có của các marker khác trên cấu trúc cây của LightGBM.
- **Kết quả:** Hiệu năng rất tốt ($97.60\%$ Acc ở $k=25$), nhưng AMR Recall thấp hơn Lasso một chút ($86.96\%$ vs $91.30\%$).

#### (6) Random Forest MDI (Mean Decrease in Impurity)
- **Phân loại:** Phương pháp Nhúng dựa trên Cây (Tree-based Embedded).
- **Nguyên lý:** Xếp hạng marker dựa trên tổng mức giảm độ bất thuần Gini (Gini impurity reduction) mà marker đó mang lại trên toàn bộ các nút phân chia của rừng cây ngẫu nhiên (Random Forest).
- **Nhược điểm:** MDI có thiên lệch tự nhiên đối với các biến thể có tính đa hình cao hoặc độ biến thiên lớn, không tính toán được mức độ tương quan liên kết LD một cách tối ưu.

#### (7) Wright's Fixation Index ($F_{ST}$)
- **Phân loại:** Bộ lọc Thống kê Sinh học Đơn biến (Univariate Population Genetics Filter).
- **Công thức:**
  $$F_{ST} = \frac{H_T - H_S}{H_T}$$
  *Trong đó $H_T$ là độ dị hợp tử kỳ vọng của toàn bộ loài người, $H_S$ là độ dị hợp tử kỳ vọng trung bình bên trong các đại lục.*
- **Kết quả:** Tương tự như $I_n$, $F_{ST}$ là bộ lọc đơn biến nên sụp đổ độ nhạy AMR Recall ở mốc nhỏ ($59.42\%$ ở $k=10$), khẳng định rằng các bộ lọc thống kê đơn biến cổ điển không thể dùng để thiết kế panel siêu tinh gọn dưới 30 SNPs.

---

## 3. GIẢI MÃ HIỆU NĂNG: VÌ SAO THUẬT TOÁN ĐA BIẾN VƯỢT TRỘI HƠN ĐƠN BIẾN?

| Tiêu chí So sánh | Nhóm Lọc Đơn biến ($I_n, F_{ST}$) | Nhóm Học máy Đa biến (Lasso, RFE) |
| :--- | :--- | :--- |
| **Góc nhìn (Perspective)** | **Cục bộ (Local):** Đánh giá từng SNP hoàn toàn tách biệt, không biết các SNP khác mang thông tin gì. | **Toàn cục (Global):** Đánh giá đồng thời toàn bộ ma trận 168 marker trong mối quan hệ đa chiều. |
| **Hiện tượng Thiên lệch Quần thể (Out-of-Africa Bias)** | Do loài người bắt nguồn từ Châu Phi, đa dạng di truyền lớn nhất nằm ở Châu Phi. Bộ lọc đơn biến chọn hầu hết các marker đo sự khác biệt giữa Châu Phi và phần còn lại, **bỏ quên các marker của các nhánh non trẻ (như người Mỹ bản địa)**. | Sau khi đã có 1 marker phân hóa Châu Phi tốt (như *DARC*), thuật toán tự động bão hòa và nhường trọng số cho các marker phân hóa Đông Á (*EDAR*), Châu Âu (*SLC24A5*) và Châu Mỹ bản địa. |
| **Xử lý Trùng lặp (Redundancy)** | Gom nhiều SNP nằm trong cùng một khối liên kết di truyền (LD), gây lãng phí số lượng marker. | Tự động loại bỏ các marker liên kết chặt; chỉ giữ lại 1 đại diện tốt nhất cho mỗi vùng gen. |
| **Khả năng Bổ trợ Lẫn nhau (Synergy)** | Không có (từng marker đơn độc). | Tận dụng sự bù trừ và hỗ trợ thông tin giữa các marker để tối đa hóa độ chính xác tổng thể. |
| **Hậu quả trên nhóm hỗn huyết (AMR Recall)** | **Sụp đổ thảm hại:** $k=5$ chỉ đạt **52.17%**, $k=10$ chỉ đạt **59.42%**. | **Giữ vững an toàn:** $k=20$ đạt **86.96%**, $k=25$ đạt **91.30%**, $k=30$ đạt **95.65%**. |

---

## 4. HỆ THỐNG 6 THƯỚC ĐO ĐÁNH GIÁ ĐA CHIỀU

Trong nghiên cứu này, việc chỉ sử dụng một thước đo duy nhất là **Test Accuracy** sẽ gây ra sự đánh lừa nguy hiểm do dữ liệu có sự mất cân bằng giữa các nhóm dân số (AFR chiếm 661 mẫu, trong khi AMR chỉ có 347 mẫu). Do đó, một hệ thống 6 thước đo đã được áp dụng:

1. **Test Accuracy (\%):** Tỷ lệ dự đoán đúng trên toàn bộ 501 mẫu tập kiểm tra độc lập (Holdout Test 20%). Nhược điểm: Bị chi phối bởi nhóm đông (AFR).
2. **Test Balanced Accuracy (\%):** Trung bình cộng độ nhạy (Recall) của 5 đại lục. Giúp phản ánh độ chính xác khi các lớp được coi là có quy mô ngang nhau.
3. **Test Macro-F1 (\%):** Trung bình cộng không trọng số F1-Score của 5 đại lục ($\text{Macro-F1} = \frac{1}{5}\sum_{c=1}^5 \text{F1}_c$). Mỗi đại lục có quyền lực đúng $20\%$. Nếu nhóm Châu Mỹ bị đoán sai, Macro-F1 sẽ sụt giảm lập tức.
4. **Test Micro-F1 (\%):** F1 tính gộp toàn cục (trong bài toán phân loại đa lớp đơn nhãn, Micro-F1 tương đương với Test Accuracy).
5. **Test MCC (Matthews Correlation Coefficient):** Thước đo tương quan chặt chẽ nhất trong học máy (thang đo từ -1 đến +1). MCC chỉ đạt điểm cao khi toàn bộ ma trận nhầm lẫn 5 lớp (cả True Positive, True Negative, False Positive, False Negative) đều được tối ưu đồng đều.
6. **AMR Recall (\%):** Độ nhạy nhận diện nhóm Châu Mỹ (Admixed Americans). Đây là nhóm hỗn huyết 3 dòng máu (Bản địa Châu Mỹ + Châu Âu + Châu Phi), đóng vai trò như *"con chim hoàng yến trong mỏ than"* để kiểm chứng chất lượng của tập marker tinh gọn.
7. **CV 5-Fold Accuracy (Mean $\pm$ Std):** Kiểm chuẩn chéo 5 phần phân tầng trên tập huấn luyện (2.003 mẫu) để kiểm tra tính ổn định và chống quá khớp (overfitting).

---

## 5. KẾT QUẢ THỰC NGHIỆM & BẢNG BENCHMARK CHI TIẾT

### 5.1 Bảng Benchmark Đa Thước Đo tại các Mốc Tinh Gọn Trọng Yếu

| Thuật toán (k SNPs) | Test Acc | Macro-F1 | Micro-F1 | Test MCC | CV 5-Fold Acc | AMR Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Combined-170 (Baseline 168 SNPs)** | **99.00%** | **98.80%** | **99.00%** | **0.9875** | **98.80 $\pm$ 0.46%** | **92.75%** |
| **Mốc k = 20 SNPs (Cắt giảm 88% SNPs)** | | | | | | |
| -- Rosenberg's $I_n$ | 95.81% | 94.90% | 95.81% | 0.9472 | 94.25 $\pm$ 0.54% | 81.16% |
| -- Lasso $L_1$-Regularization | **97.41%** | **96.87%** | **97.41%** | **0.9673** | **96.96 $\pm$ 0.46%** | **86.96%** |
| -- RFE | 96.81% | 96.29% | 96.81% | 0.9599 | 96.61 $\pm$ 0.33% | **86.96%** |
| -- mRMR | 96.01% | 94.95% | 96.01% | 0.9500 | 94.53 $\pm$ 0.37% | 76.81% |
| **Mốc k = 25 SNPs (Điểm gãy Tối ưu Tinh gọn)** | | | | | | |
| -- Rosenberg's $I_n$ | 96.21% | 95.32% | 96.21% | 0.9523 | 94.73 $\pm$ 0.73% | 81.16% |
| -- **Lasso $L_1$-Regularization** | **98.00%** | **97.71%** | **98.00%** | **0.9749** | **97.72 $\pm$ 0.37%** | **91.30%** |
| -- RFE | 97.60% | 97.26% | 97.60% | 0.9698 | 97.16 $\pm$ 0.66% | **92.75%** |
| -- mRMR | 97.01% | 96.33% | 97.01% | 0.9623 | 96.09 $\pm$ 0.64% | 85.51% |
| **Mốc k = 30 SNPs (Điểm Cân bằng Hoàn hảo)** | | | | | | |
| -- Rosenberg's $I_n$ | 96.41% | 95.52% | 96.41% | 0.9548 | 95.37 $\pm$ 0.59% | 81.16% |
| -- Lasso $L_1$-Regularization | 98.00% | 97.75% | 98.00\% | 0.9749 | 98.04 $\pm$ 0.50% | 91.30% |
| -- **RFE** | **98.60%** | **98.40%** | **98.60%** | **0.9824** | **97.60 $\pm$ 0.59%** | **95.65%** |
| -- mRMR | 97.21% | 96.64% | 97.21% | 0.9647 | 96.49 $\pm$ 0.41% | 89.86% |
| **Mốc k = 50 SNPs (Thanh lọc Nhiễu - Vượt Panel Gốc)** | | | | | | |
| -- Rosenberg's $I_n$ | 97.41% | 96.82% | 97.41% | 0.9673 | 97.28 $\pm$ 0.59% | 89.86% |
| -- **Lasso $L_1$-Regularization** | **99.40%** | **99.40%** | **99.40%** | **0.9925** | **98.80 $\pm$ 0.46%** | **98.55%** |
| -- RFE | 99.20% | 99.04% | 99.20% | 0.9899 | 98.84 $\pm$ 0.56% | 95.65% |
| -- mRMR | 98.40% | 98.20% | 98.40% | 0.9799 | 97.60 $\pm$ 0.56% | 94.20% |

---

### 5.2 Khảo sát Toàn diện Động học Suy giảm qua 11 Mốc ($k = 5 \to 168$)

| Chỉ số \& Thuật toán | $k=5$ | $k=10$ | $k=15$ | $k=20$ | $k=25$ | $k=30$ | $k=40$ | $k=50$ | $k=75$ | $k=100$ | $k=168$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Test Accuracy (%)** | | | | | | | | | | | |
| -- $I_n$ | 89.82 | 91.82 | 93.61 | 95.81 | 96.21 | 96.41 | 97.21 | 97.41 | 98.00 | 98.40 | 99.00 |
| -- **Lasso $L_1$** | **91.82** | **95.01** | 96.41 | **97.41** | **98.00** | 98.00 | 98.40 | **99.40** | 99.00 | 99.20 | 99.00 |
| -- **RFE** | 90.42 | 94.21 | **96.61** | 96.81 | 97.60 | **98.60** | **99.20** | 99.20 | **99.40** | 99.40 | 99.00 |
| -- mRMR | 90.22 | 93.81 | 96.01 | 96.01 | 97.01 | 97.21 | 98.20 | 98.40 | 98.40 | 98.80 | 99.00 |
| **2. Test Macro-F1 (%)** | | | | | | | | | | | |
| -- $I_n$ | 86.93 | 89.47 | 92.28 | 94.90 | 95.32 | 95.52 | 96.56 | 96.82 | 97.57 | 98.08 | 98.80 |
| -- **Lasso $L_1$** | **89.77** | **94.03** | 95.82 | **96.87** | **97.71** | 97.75 | 98.19 | **99.40** | 98.86 | 99.05 | 98.80 |
| -- **RFE** | 87.57 | 93.17 | **95.88** | 96.29 | 97.26 | **98.40** | **99.03** | 99.04 | **99.28** | 99.28 | 98.80 |
| -- mRMR | 87.47 | 92.65 | 94.99 | 94.95 | 96.33 | 96.64 | 97.91 | 98.20 | 98.09 | 98.57 | 98.80 |
| **3. AMR Recall (%)** | | | | | | | | | | | |
| -- $I_n$ | 52.17 | 59.42 | 73.91 | 81.16 | 81.16 | 81.16 | 86.96 | 89.86 | 91.30 | 92.75 | 92.75 |
| -- **Lasso $L_1$** | **62.32** | **79.71** | **88.41** | **86.96** | **91.30** | 91.30 | **94.20** | **98.55** | 95.65 | 95.65 | 92.75 |
| -- **RFE** | 52.17 | 76.81 | 82.61 | **86.96** | **92.75** | **95.65** | **94.20** | 95.65 | 95.65 | 95.65 | 92.75 |
| -- mRMR | 53.62 | 73.91 | 76.81 | 76.81 | 85.51 | 89.86 | 91.30 | 94.20 | 94.20 | 94.20 | 92.75 |

---

## 6. HAI TẬP CON ĐỀ XUẤT TỐI ƯU & HIỆN TƯỢNG THANH LỌC NHIỄU

### 6.1 Panel Siêu Tinh Gọn (25 SNPs - Lasso $L_1$)
- **Hiệu năng:** Test Accuracy **98.00%**, Macro-F1 **97.71%**, MCC **0.9749**, AMR Recall **91.30%**.
- **Ý nghĩa:**
  - Cắt giảm tới **85% số lượng marker** so với panel gốc 168 SNPs.
  - Hiệu năng phân loại tương đương với panel chuẩn pháp y Kidd-55 dù số lượng marker giảm hơn một nửa.
  - Phù hợp nhất cho các trường hợp xét nghiệm nhanh hiện trường hoặc mẫu ADN cổ/suy thoái nặng.

### 6.2 Panel Cân Bằng Toàn Diện (30 SNPs - RFE)
- **Hiệu năng:** Test Accuracy **98.60%**, Macro-F1 **98.40%**, MCC **0.9824**, AMR Recall **95.65%**.
- **Ý nghĩa:**
  - Cắt giảm **82% số lượng marker** so với panel gốc.
  - **Độ nhạy AMR Recall (95.65%) vượt qua cả panel gốc 168 SNPs (92.75%)**.
  - Đảm bảo tỷ lệ nhận diện $>95\%$ cho tất cả 5 nhóm đại lục, đáp ứng các tiêu chuẩn pháp lý khắt khe nhất của giám định pháp y.

### 6.3 Giải mã Hiện tượng: Vì sao 50 SNPs Lasso (99.40%) lại Vượt cả 168 SNPs Gốc (99.00%)?
- Trong Học máy, đây là hiện tượng **Thanh lọc Nhiễu (Denoising)** và **Giải trừ Đa cộng tuyến (Multicollinearity Resolution)**:
  1. Trong panel gốc 168 SNPs có các marker nằm trong cùng một khối liên kết di truyền (LD block) mang thông tin dư thừa, hoặc các biến thể có tính đa hình yếu hoạt động như nhiễu ngẫu nhiên.
  2. Quá nhiều marker dư thừa khiến mô hình bị phân tán trọng số và có xu hướng quá khớp nhẹ (slight overfitting) trên tập huấn luyện.
  3. Khi Lasso cắt giảm 118 marker dư thừa, tỷ lệ tín hiệu trên nhiễu (Signal-to-Noise Ratio - SNR) tăng vọt, giúp mô hình dự đoán khái quát hóa tốt hơn trên tập kiểm tra độc lập Holdout.

---

## 7. LUẬN CỨ SINH HỌC QUẦN THỂ CỦA CÁC LOCUS TRỤ CỘT

Các locus được Lasso và RFE giữ lại không phải ngẫu nhiên mà là các gen chịu áp lực chọn lọc tự nhiên mạnh mẽ trong lịch sử loài người:

1. **Nhóm Châu Phi (AFR) - Gene *DARC* (rs2814778):**
   - Đột biến Duffy-null kháng ký sinh trùng sốt rét *Plasmodium vivax*.
   - Tần số alen gần $100\%$ ở người Châu Phi hạ Sahara nhưng xấp xỉ $0\%$ ở các đại lục khác. Đây là marker phân hóa đơn cực mạnh nhất trong hệ gen người.
2. **Nhóm Châu Âu (EUR) - Gene *SLC24A5* (rs1426654) & *SLC45A2* (rs16891982):**
   - Gen quy định sắc tố da sáng màu ở vĩ độ cao nhằm tổng hợp đủ Vitamin D.
   - Gene *HERC2/OCA2* (rs1800414): Đột biến quy định màu mắt xanh và sắc tố đặc trưng của người Châu Âu.
3. **Nhóm Đông Á (EAS) - Gene *EDAR* (rs3827760) & *ADH1B* (rs1229984):**
   - *EDAR* (V370A): Đột biến xuất hiện cách đây ~35.000 năm quy định sợi tóc dày, hình thái răng xẻng và mật độ tuyến mồ hôi đặc thù của người Đông Á.
   - *ADH1B*: Đột biến chuyển hóa cồn (enzym alcohol dehydrogenase) đặc trưng cho Đông Á.
4. **Nhóm Châu Mỹ Bản địa (AMR) - Các marker rs4833103, rs3823159, rs13400937:**
   - Các alen mang dấu ấn tổ tiên Amerindian cổ xưa, giúp mô hình bóc tách thành phần bản địa ra khỏi thành phần hỗn huyết gốc Âu và Phi trong quần thể người Mỹ Latinh.

---

## 8. HƯỚNG PHÁT TRIỂN TIẾP THEO: MÔ HÌNH PHÂN TẦNG (HIERARCHICAL BGA)

Sau khi hoàn thành tối thiểu hóa đặc trưng ở cấp độ đại lục, hướng phát triển trực tiếp nhất là xây dựng **Mô hình Suy luận Phân tầng (Hierarchical BGA Architecture)**:

```mermaid
flowchart TD
    INPUT["Mẫu ADN Hiện trường Cần Giám định"] --> TIER1["TẦNG 1: Phân loại Đại lục (Global Tier)<br/>Sử dụng 25 - 30 SNPs tối ưu (Lasso / RFE)"]
    
    TIER1 -->|"Xác định: Châu Phi (AFR)"| OUT_AFR["AFR Sub-populations"]
    TIER1 -->|"Xác định: Châu Âu (EUR)"| OUT_EUR["EUR Sub-populations"]
    TIER1 -->|"Xác định: Nam Á (SAS)"| OUT_SAS["SAS Sub-populations"]
    TIER1 -->|"Xác định: Châu Mỹ (AMR)"| OUT_AMR["AMR Sub-populations"]
    TIER1 -->|"Xác định: Đông Á (EAS)"| TIER2_EAS["TẦNG 2: Phân loại Tiểu quần thể Đông Á (Regional Tier)<br/>Thử nghiệm ưu tiên trước tiên"]
    
    TIER2_EAS --> P1["Việt Nam (Kinh - KHV)"]
    TIER2_EAS --> P2["Trung Quốc (Hán miền Nam - CHS / Hán Bắc Kinh - CHB)"]
    TIER2_EAS --> P3["Nhật Bản (Tokyo - JPT)"]
    TIER2_EAS --> P4["Trung Quốc (Người Đới - CDX)"]
```

### Chiến lược Triển khai:
- **Tầng 1 (Toàn cầu):** Sử dụng bộ **25–30 SNPs** đã tối ưu ở nghiên cứu này làm "bộ lọc cửa ngõ" nhẹ và chính xác để xác định mẫu vật thuộc đại lục nào trong 5 đại lục lớn.
- **Tầng 2 (Chuyên sâu - Thử nghiệm trước cho Đông Á - EAS):**
  - Không cần dùng quá nhiều marker cho toàn cầu ngay từ đầu.
  - Khi Tầng 1 xác định mẫu thuộc Đông Á, hệ thống sẽ kích hoạt tiếp Tầng 2 với một tập marker chuyên biệt để phân loại sâu giữa các quốc gia/dân tộc lân cận (Việt Nam, Trung Quốc, Nhật Bản).
  - Cách tiếp cận phân tầng này giải quyết triệt để bài toán: **Vừa tiết kiệm số lượng marker, vừa đạt độ phân giải cực sâu.**

---

## 9. TỪ ĐIỂN THUẬT NGỮ CỐT LÕI (GLOSSARY)

| Thuật ngữ | Tên tiếng Anh | Giải thích Ngắn gọn, Dễ hiểu |
| :--- | :--- | :--- |
| **AISNP** | Ancestry-Informative SNP | Đa hình đơn nucleotide mang thông tin phân hóa mạnh về nguồn gốc địa lý/tổ tiên của các nhóm dân số. |
| **BGA** | Biogeographical Ancestry | Nguồn gốc địa lý sinh học của một cá thể được suy luận từ dữ liệu di truyền ADN. |
| **Allele Dosage** | Liều Alen Cộng gộp | Mã hóa kiểu gen thành số nguyên: $0$ (đồng hợp alen tham chiếu), $1$ (dị hợp), $2$ (đồng hợp alen đột biến). |
| **LD** | Linkage Disequilibrium | Hiện tượng hai hoặc nhiều locus gen nằm gần nhau trên nhiễm sắc thể có xu hướng di truyền cùng nhau qua các thế hệ thay vì phân ly độc lập. |
| **Admixture** | Hỗn huyết / Pha trộn di truyền | Hiện tượng một cá thể có bộ gen được thừa hưởng từ nhiều nguồn tổ tiên địa lý khác nhau (ví dụ: người Mỹ Latinh mang gen Bản địa + Châu Âu + Châu Phi). |
| **Out-of-Africa** | Thuyết Nguồn gốc Châu Phi | Giả thuyết nhân chủng học khẳng định loài người hiện đại bắt nguồn từ Châu Phi và di cư ra khắp thế giới, khiến mức độ đa dạng di truyền cao nhất tập trung ở Châu Phi. |
| **Multicollinearity** | Đa cộng tuyến | Hiện tượng trong mô hình hồi quy khi hai hay nhiều biến độc lập tương quan rất chặt chẽ với nhau, gây nhiễu loạn ước lượng trọng số. |
| **Denoising** | Thanh lọc Nhiễu | Việc loại bỏ các biến số dư thừa hoặc mang tín hiệu yếu, giúp mô hình học máy tăng tỷ lệ tín hiệu/nhiễu và tổng quát hóa tốt hơn. |
| **Macro-F1** | Unweighted Mean F1 | Trung bình cộng F1 của các lớp không phụ thuộc vào số lượng mẫu, giúp đối xử bình đẳng giữa các nhóm dân số. |
| **MCC** | Matthews Correlation Coeff. | Hệ số tương quan toàn diện trên ma trận nhầm lẫn từ -1 đến +1, là tiêu chuẩn vàng khắt khe nhất để đánh giá mô hình phân loại đa lớp. |
| **Holdout Test** | Tập Kiểm tra Giữ lại | Phần dữ liệu độc lập (20%, 501 mẫu) hoàn toàn không được dùng trong quá trình huấn luyện hay chọn lọc đặc trưng, dùng để thẩm định khách quan hiệu năng mô hình. |
