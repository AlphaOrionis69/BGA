# Hướng dẫn trực quan về Explainable AI (TreeSHAP) trong định danh nguồn gốc di truyền (BGA)

Tài liệu này giải thích chi tiết, trực quan và dễ hiểu về kỹ thuật **Trí tuệ nhân tạo có thể giải thích (Explainable AI - XAI)** sử dụng thuật toán **TreeSHAP**, đồng thời cung cấp liên kết trực tiếp đến các biểu đồ thực nghiệm (**Waterfall plot** và **Beeswarm plot**) đã được xuất ra trong nghiên cứu.

---

## 1. Vấn đề "Hộp đen" và giải pháp TreeSHAP

### 1.1. Vấn đề "Hộp đen" (Black-Box Problem) trong học máy
* Khi sử dụng các mô hình học máy phức tạp (như Random Forest, XGBoost hay Gradient Boosting) để phân loại nguồn gốc di truyền:
  * **Đầu vào:** Kiểu gen của hàng trăm marker SNP của một cá thể.
  * **Đầu ra:** Dự đoán xác suất cá thể đó thuộc về một quần thể (ví dụ: $98\%$ là người Yoruba, Nigeria).
* **Điểm nghẽn:** Mô hình chỉ đưa ra một con số xác suất nhưng không thể trả lời câu hỏi cốt lõi: *"Dựa vào cơ sở nào? Marker nào chịu trách nhiệm chính cho kết luận này và marker nào phản đối?"*.
* Trong giám định khoa học và tư pháp, kết quả "hộp đen" không có căn cứ giải trình rõ ràng rất khó thuyết phục hội đồng thẩm định.

### 1.2. Giải pháp TreeSHAP (Tree-based SHapley Additive exPlanations)
* **Xuất xứ:** Thuật toán SHAP bắt nguồn từ **Lý thuyết trò chơi hợp tác** (*Cooperative Game Theory*) của nhà kinh tế học đoạt giải Nobel **Lloyd Shapley** (1953).
  * *Ý tưởng:* Khi một nhóm người chơi cùng hợp tác để đem lại một phần thưởng chung, giá trị **Shapley value** là cách phân chia phần thưởng công bằng nhất cho từng người chơi dựa trên mức độ đóng góp thực tế của họ.
  * *Áp dụng vào di truyền học:* Mỗi locus SNP được coi là một "người chơi", phần thưởng là "xác suất phân loại chính xác". Giá trị SHAP đo lường chính xác mức độ đóng góp định lượng của từng marker.
* **TreeSHAP:** Là thuật toán chuyên biệt của tác giả Scott Lundberg (Đại học Washington, công bố trên tạp chí *Nature Machine Intelligence* năm 2020), cho phép tính toán chính xác giá trị Shapley cho các mô hình dạng cây quyết định với tốc độ cực nhanh (thời gian đa thức thay vì hàm mũ).
* **Vị trí trong quy trình (Pipeline):** Đặt ở **pha giải trình hậu phân loại (Post-hoc Interpretation Layer)**. TreeSHAP nhận đầu vào là mô hình đã huấn luyện cùng dữ liệu kiểu gen của mẫu thử để giải trình mà không làm thay đổi hay ảnh hưởng đến mô hình dự đoán.

---

## 2. Waterfall Plot (Biểu đồ thác nước) -- Giải thích cho từng cá nhân

### 2.1. Bản chất & Cách đọc biểu đồ
* **Mục tiêu:** Soi kính lúp giải thích chi tiết cho **ĐÚNG 1 CÁ THỂ CỤ THỂ**.
* **Cách đọc biểu đồ:**
  * Biểu đồ bắt đầu từ dưới cùng với giá trị kỳ vọng nền $E[f(x)]$ (mức xác suất trung bình của cả tập dữ liệu).
  * Từng hàng ngang từ dưới lên trên tương ứng với **1 locus SNP**:
    * **Thanh màu ĐỎ (mũi tên hướng sang phải, mang dấu $+$):** Locus này mang kiểu gen làm **tăng xác suất** cá thể thuộc về quần thể dự đoán.
    * **Thanh màu XANH (mũi tên hướng sang trái, mang dấu $-$):** Locus này mang kiểu gen làm **giảm xác suất** (kéo ngược về phía quần thể khác).
  * Đỉnh của dòng thác $f(x)$ chính là xác suất dự đoán cuối cùng của mô hình.

```
Mức xác suất cuối cùng: f(x) = 0.959 (95.9% Đông Á EAS)
    ↑
    ├── [ĐỎ] rs1800414 (+0.115)  <-- Đóng góp lớn nhất kéo về EAS
    ├── [ĐỎ] rs3827760 (+0.064)  <-- Đóng góp kéo về EAS
    ├── [ĐỎ] rs1229984 (+0.054)
    ├── [XANH] rs2593595 (-0.027) <-- Kéo giảm xác suất (nghiêng về quần thể khác)
    ↑
Mức xác suất nền ban đầu: E[f(x)] = 0.200 (20.0%)
```

---

### 2.2. Các ca nghiên cứu thực tế & Liên kết hình ảnh

Dưới đây là các hình ảnh Waterfall plot thực nghiệm đã được tạo ra từ dữ liệu 1000 Genomes:

#### Ca 1: Người Kinh Việt Nam (Mã mẫu `HG02136` - Quần thể KHV)
* **Kết quả dự đoán:** Mô hình phân loại chính xác vào nhóm **Đông Á (EAS)** với độ tin cậy **$95.93\%$**.
* **Biểu đồ trực quan:** Nhấp vào liên kết để xem biểu đồ: [xai_shap_waterfall_HG02136_KHV_EAS.png](file:///home/geuse/Documents/BGA/results/figures/xai_shap_waterfall_HG02136_KHV_EAS.png)
* **Giải trình từ TreeSHAP:**
  * Locus `rs1800414` (Chr 5, kiểu gen dị hợp 1): Đóng góp lớn nhất, cộng $+11.5\%$ vào xác suất.
  * Locus `rs3827760` (Chr 2, gen *EDAR* đặc trưng người Đông Á, kiểu gen đồng hợp 2): Cộng $+6.4\%$.
  * Locus `rs1229984` (gen *ADH1B* chuyển hóa cồn, kiểu gen 1): Cộng $+5.4\%$.
  * Locus `rs2593595` (kiểu gen 2): Kéo giảm nhẹ $-2.7\%$.

#### Ca 2: Người Yoruba Nigeria (Mã mẫu `NA19225` - Quần thể YRI)
* **Kết quả dự đoán:** Mô hình phân loại chính xác vào nhóm **Châu Phi (AFR)** với độ tin cậy **$98.00\%$**.
* **Biểu đồ trực quan:** Nhấp vào liên kết để xem biểu đồ: [xai_shap_waterfall_NA19225_YRI_AFR.png](file:///home/geuse/Documents/BGA/results/figures/xai_shap_waterfall_NA19225_YRI_AFR.png)
* **Giải trình từ TreeSHAP:**
  * Locus `rs2814778` (gen nhóm máu Duffy kháng sốt rét *DARC*, kiểu gen đồng hợp 2): Đóng góp $+8.7\%$ kéo về Châu Phi.
  * Locus `rs7326934` (kiểu gen đồng hợp 2): Đóng góp $+5.8\%$.
  * Locus `rs1462906` (kiểu gen 2): Kéo giảm nhẹ $-1.7\%$.

#### Ca 3: Người Anh (Mã mẫu `HG02215` - Quần thể GBR)
* **Kết quả dự đoán:** Phân loại vào nhóm **Châu Âu (EUR)** với độ tin cậy **$94.39\%$**.
* **Biểu đồ trực quan:** [xai_shap_waterfall_HG02215_GBR_EUR.png](file:///home/geuse/Documents/BGA/results/figures/xai_shap_waterfall_HG02215_GBR_EUR.png)
* **Marker chủ chốt:** `rs16891982` (gen sắc tố da *SLC45A2*, kiểu gen 2) đóng góp $+9.8\%$ kéo về Châu Âu.

#### Ca 4: Người bản địa Peru (Mã mẫu `HG01571` - Quần thể PEL)
* **Kết quả dự đoán:** Phân loại vào nhóm **Châu Mỹ (AMR)** với độ tin cậy **$70.27\%$**.
* **Biểu đồ trực quan:** [xai_shap_waterfall_HG01571_PEL_AMR.png](file:///home/geuse/Documents/BGA/results/figures/xai_shap_waterfall_HG01571_PEL_AMR.png)
* **Marker chủ chốt:** `rs3827760` đóng góp $+8.5\%$, `rs2042762` đóng góp $+3.3\%$.

#### Ca 5: Người Gujarati Ấn Độ (Mã mẫu `NA20882` - Quần thể GIH)
* **Kết quả dự đoán:** Phân loại vào nhóm **Nam Á (SAS)** với độ tin cậy **$67.21\%$**.
* **Biểu đồ trực quan:** [xai_shap_waterfall_NA20882_GIH_SAS.png](file:///home/geuse/Documents/BGA/results/figures/xai_shap_waterfall_NA20882_GIH_SAS.png)

---

## 3. Beeswarm Plot (Biểu đồ bầy ong) -- Đánh giá toàn cục trên toàn bộ quần thể

### 3.1. Bản chất & Cách đọc biểu đồ
* **Mục tiêu:** Cung cấp cái nhìn **toàn cảnh trên hàng trăm cá thể cùng lúc**, giúp xác định marker nào quan trọng nhất trên toàn bộ tập dữ liệu.
* **Cách đọc biểu đồ:**
  * **Trục tung (Y):** Danh sách các locus SNP, xếp theo thứ tự giảm dần về tầm quan trọng (marker quan trọng nhất nằm trên cùng).
  * **Trục hoành (X - SHAP value):** Mức độ ảnh hưởng đến dự đoán:
    * Điểm nằm **bên phải số 0**: Tăng xác suất thuộc về nhóm quần thể đó.
    * Điểm nằm **bên trái số 0**: Giảm xác suất thuộc về nhóm quần thể đó.
  * **Mỗi dấu chấm:** Là **1 cá thể** trong tập dữ liệu. Khi nhiều người có cùng giá trị, các chấm sẽ xếp chồng lên nhau thành các dải phồng to như **đàn ong (beeswarm)**.
  * **Màu sắc của dấu chấm:** Thể hiện giá trị kiểu gen thực tế:
    * **Màu đỏ:** Giá trị cao (kiểu gen mang 2 alen đột biến: genotype = 2).
    * **Màu xanh:** Giá trị thấp (kiểu gen không mang alen đột biến: genotype = 0).

```
Marker quan trọng nhất:
rs2814778  ───(xanh)───(xanh)───|───(đỏ)───(đỏ)──(đỏ)──>
                                0 (Ngưỡng trung hòa)
(Bên trái: Kéo khỏi nhóm)           (Bên phải: Kéo mạnh vào nhóm)
```

---

### 3.2. Các biểu đồ Beeswarm thực nghiệm trong nghiên cứu

Bạn có thể mở trực tiếp các tệp hình ảnh Beeswarm đã được tính toán trong dự án:

1. **Biểu đồ tầm quan trọng toàn cục Top 20 SNPs toàn cầu:**
   * [xai_shap_global_importance_top20.png](file:///home/geuse/Documents/BGA/results/figures/xai_shap_global_importance_top20.png)
   * *Ý nghĩa:* Xếp hạng 20 chỉ thị SNP có sức mạnh phân loại lớn nhất trên toàn bộ hệ gen người toàn cầu (dẫn đầu là các gen nổi tiếng như *SLC45A2*, *DARC*, *EDAR*).

2. **Biểu đồ phân bố tác động cho Châu Phi (AFR):**
   * [xai_shap_beeswarm_AFR.png](file:///home/geuse/Documents/BGA/results/figures/xai_shap_beeswarm_AFR.png)
   * *Ý nghĩa:* Thể hiện rõ các chấm đỏ lệch mạnh sang phải đối với các marker đặc trưng gốc Phi (`rs2814778`).

3. **Biểu đồ phân bố tác động cho Đông Á (EAS):**
   * [xai_shap_beeswarm_EAS.png](file:///home/geuse/Documents/BGA/results/figures/xai_shap_beeswarm_EAS.png)
   * *Ý nghĩa:* Các cá thể mang alen đỏ ở `rs3827760` và `rs1800414` bị kéo dồn mạnh sang phía Đông Á.

4. **Biểu đồ phân bố tác động cho Châu Âu (EUR):**
   * [xai_shap_beeswarm_EUR.png](file:///home/geuse/Documents/BGA/results/figures/xai_shap_beeswarm_EUR.png)

5. **Biểu đồ phân bố tác động cho Nam Á (SAS):**
   * [xai_shap_beeswarm_SAS.png](file:///home/geuse/Documents/BGA/results/figures/xai_shap_beeswarm_SAS.png)

6. **Biểu đồ phân bố tác động cho Châu Mỹ (AMR):**
   * [xai_shap_beeswarm_AMR.png](file:///home/geuse/Documents/BGA/results/figures/xai_shap_beeswarm_AMR.png)

---

## 4. Bảng tóm tắt so sánh để trả lời khi thuyết trình

| Tiêu chí | Waterfall Plot (Thác nước) | Beeswarm Plot (Bầy ong) |
| :--- | :--- | :--- |
| **Phạm vi phân tích** | **Cục bộ (Local):** Đúng 1 cá thể cụ thể. | **Toàn cục (Global):** Toàn bộ tập dữ liệu. |
| **Mỗi dòng biểu diễn** | 1 locus SNP đóng góp bao nhiêu điểm cho cá thể đó. | 1 locus SNP và sự phân bố của tất cả mọi người. |
| **Câu hỏi trả lời** | *"Vì sao cá thể này lại được phân loại là người Yoruba?"* | *"Marker nào quan trọng nhất trên toàn bộ tập dữ liệu?"* |
| **Hình thức trực quan** | Các bậc thang cộng dồn xanh/đỏ từ mức nền đến xác suất cuối. | Các cụm chấm màu phồng lên như đàn ong theo trục giá trị SHAP. |
| **Ứng dụng chính** | Bóc tách chi tiết từng ca giám định mẫu ADN cụ thể. | Thẩm định và kiểm tra chất lượng của bộ panel marker. |

---

## 5. Bảng số liệu chi tiết các ca thử nghiệm (Case Studies Table)

Tệp số liệu nguồn: [results/tables/xai_shap_case_studies.csv](file:///home/geuse/Documents/BGA/results/tables/xai_shap_case_studies.csv)

| Mã mẫu | Quần thể con | Đại lục thực tế | Dự đoán | Độ tin cậy | Top marker kéo điểm dương ($+$) | Top marker kéo điểm âm ($-$) |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **HG02136** | KHV (Kinh) | EAS | EAS | **95.93\%** | rs1800414 ($+0.115$), rs3827760 ($+0.064$), rs1229984 ($+0.054$) | rs2593595 ($-0.027$), rs7226659 ($-0.007$) |
| **NA19225** | YRI (Yoruba) | AFR | AFR | **98.00\%** | rs2814778 ($+0.087$), rs7326934 ($+0.058$), rs3916235 ($+0.044$) | rs1462906 ($-0.017$), rs10497191 ($-0.014$) |
| **HG02215** | GBR (Anh) | EUR | EUR | **94.39\%** | rs16891982 ($+0.098$), rs4833103 ($+0.044$), rs1426654 ($+0.041$) | rs2033111 ($-0.009$), rs1500127 ($-0.006$) |
| **HG01571** | PEL (Peru) | AMR | AMR | **70.27\%** | rs3827760 ($+0.085$), rs2042762 ($+0.033$), rs1800414 ($+0.031$) | rs11227699 ($-0.013$), rs12629908 ($-0.010$) |
| **NA20882** | GIH (Gujarati)| SAS | SAS | **67.21\%** | rs16891982 ($+0.103$), rs4833103 ($+0.037$), rs3827760 ($+0.036$) | rs9522149 ($-0.054$), rs9809104 ($-0.015$) |
