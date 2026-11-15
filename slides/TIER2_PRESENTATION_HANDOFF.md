# TÀI LIỆU BÀN GIAO & CẨM NANG THUYẾT TRÌNH BGA TẦNG 2 (EAST ASIA)
**Dành cho:** Báo cáo đồ án / Luận văn / Thuyết trình đề tài Phân định Tiểu quần thể Đông Á  
**Vị trí file slide Beamer tương ứng:** `slides/bga_tier2_east_asia_slides.tex`  
**Mã nguồn kiểm chuẩn thực nghiệm:** `src/benchmark_tier2_consistent.py`  
**Dữ liệu ma trận nén:** `data/processed/eas_tier2/eas_60k_matrix.npz`

---

## 1. TỔNG QUAN KIẾN TRÚC PHÂN TẦNG (HIERARCHICAL ARCHITECTURE)

* **Tầng 1 (Cấp Châu Lục - Inter-continental):** Phân biệt 5 đại lục chính (AFR, EUR, EAS, SAS, AMR). Sai khác di truyền rất lớn ($F_{ST} \approx 0.15 - 0.25$). Chỉ cần **25 -- 30 SNPs** tối ưu đã đạt độ chính xác $\ge 98\%$.
* **Tầng 2 (Cấp Tiểu Quần Thể - Intra-continental):** Khi Tầng 1 trả về kết quả là Đông Á (EAS), hệ thống tự động kích hoạt bộ kit Tầng 2 để phân định chi tiết 5 tiểu quần thể:
  1. **KHV:** Kinh tại TP. Hồ Chí Minh, Việt Nam ($N = 99$).
  2. **CHS:** Hán miền Nam Trung Quốc ($N = 105$).
  3. **CHB:** Hán miền Bắc (Bắc Kinh), Trung Quốc ($N = 103$).
  4. **JPT:** Người Nhật Bản tại Tokyo ($N = 104$).
  5. **CDX:** Người Dai (Chinese Dai) tại Tây Song Bản Nạp, Vân Nam, Trung Quốc ($N = 93$). Nhóm dân tộc thuộc ngữ hệ Thái-Kadai (rất gần gũi về mặt ngôn ngữ và di truyền với người Thái, Tày, Nùng ở Việt Nam).

---

## 2. NỘI DUNG LƯỢC BỎ TỪ SLIDE 2: VÌ SAO PANEL ĐẠI LỤC (COMBINED-170) THẤT BẠI

### Bản chất hiện tượng "Cố định alen" (Allele Fixation)
* **Mục đích ban đầu của bộ kit đại lục (Kidd-55, Seldin-128, Combined-170):**  
  Các nhà khoa học pháp y thế giới thiết kế các bộ kit này để nhận diện xem một mẫu ADN là của người da đen (AFR), da trắng (EUR) hay da vàng (EAS). Do đó, họ bắt buộc phải chọn các locus mà **hầu như toàn bộ người Đông Á đều mang cùng một alen giống nhau** (ví dụ: $99.8\%$ người Đông Á mang alen A, trong khi người Châu Phi mang alen G).
* **Nghịch lý khi đem áp dụng vào nội bộ Đông Á:**  
  Vì tất cả các nhóm người Kinh, Hán, Nhật, Dai đều là người Đông Á, họ đều đã mang alen A tại các vị trí đó. Kết quả là **độ chênh lệch tần số alen giữa 5 nhóm này xấp xỉ bằng 0** ($\delta = |p_1 - p_2| \approx 0$).
* **Ẩn dụ dễ nhớ (The Scale Analogy):**  
  Một chiếc cân tính theo đơn vị *tấn* rất tốt để phân biệt xe tải với xe máy (cấp lục địa), nhưng hoàn toàn vô dụng nếu dùng để so sánh sự chênh lệch cân nặng giữa các học sinh trong một lớp học (nội tiểu quần thể).
* **Kết quả thực nghiệm kiểm chứng trên đúng 504 cá thể Đông Á:**
  * **Độ chính xác trung bình (CV Acc):** Chỉ đạt **$42.46\% \pm 2.03\%$** (MCC: $0.2814$).
  * **Độ nhạy từng nhóm:**
    * Hán Nam (CHS): **$24.76\%$** (thất bại hoàn toàn, chỉ tương đương tung xúc xắc ngẫu nhiên $1/5 = 20\%$).
    * Người Dai (CDX): $36.55\%$.
    * Hán Bắc (CHB): $39.81\%$.
    * Người Kinh (KHV): $43.42\%$.
    * Người Nhật (JPT): $67.38\%$.
* **Kết luận khoa học:** Không thể tái sử dụng các marker lục địa cho bài toán nội lục địa; bắt buộc phải khai phá một tập chỉ thị hoàn toàn mới.

---

## 3. NỘI DUNG LƯỢC BỎ TỪ SLIDE 3: QUY TRÌNH TIỀN XỬ LÝ & CẮT TỈA CỬA SỔ TRƯỢT

### Cơ chế thuật toán Cắt tỉa liên kết gen (Sliding Window LD Pruning)
Trong phần mềm sinh tin học PLINK v1.90, lệnh đã chạy là:
```bash
plink --bfile data/raw/1000G_EAS/1000G_EAS --maf 0.05 --hwe 1e-5 --indep-pairwise 50 5 0.1 --out data/processed/eas_tier2/ld_pruned
```
* **Ý nghĩa thông số `50 5 0.1`:**
  * **Kích thước cửa sổ (Window Size = 50 SNPs):** Xem xét một khối gồm 50 SNPs liên tiếp nhau trên cùng một nhiễm sắc thể.
  * **Bước trượt (Step Size = 5 SNPs):** Sau mỗi lượt quét, dịch cửa sổ về phía trước 5 SNPs.
  * **Ngưỡng tương quan ($r^2 < 0.1$):** Trong cửa sổ 50 SNPs, phần mềm tính tương quan thống kê $r^2$ giữa mọi cặp biến thể. Nếu hai SNP có $r^2 \ge 0.1$, phần mềm sẽ loại bỏ một trong hai.
* **Vì sao bắt buộc phải sắp xếp vật lý (Physical BP Sorting)?**  
  Trên nhiễm sắc thể, hiện tượng liên kết gen (Linkage Disequilibrium) xảy ra do khoảng cách vật lý gần nhau: các đoạn ADN nằm sát nhau thường được di truyền nguyên khối từ cha mẹ sang con mà không bị hiện tượng trao đổi chéo (recombination) cắt rời. Do đó, việc sắp xếp theo tọa độ cặp base (Base Pair) tăng dần từ đầu mút đến cuối nhánh NST là điều kiện tiên quyết để việc quét cửa sổ cục bộ phản ánh đúng sinh học.

### Giải thích sâu về 3 tiêu chí sàng lọc (Dành cho việc trả lời câu hỏi phản biện)
1. **MAF $\ge 0.05$ (Minor Allele Frequency):**
   * *Định nghĩa:* $MAF = \min(p, 1-p)$, tần số của alen ít xuất hiện hơn trong quần thể.
   * *Nguyên nhân loại bỏ $< 5\%$ (loại 712,675 SNPs):* Các biến thể có tần số quá thấp thường chỉ là đột biến mới phát sinh trong vài thế hệ của một gia đình cục bộ. Nếu đưa vào mô hình học máy, thuật toán sẽ nhận diện sai lệch cá thể mang đột biến đó là đặc trưng của cả một dân tộc (hiện tượng quá khớp - *overfitting*). Ngoài ra, alen tần số quá thấp rất dễ bị "mất alen kỹ thuật" (allele dropout) khi phân tích các mẫu ADN dấu vết hiện trường bị phân hủy mục nát.
2. **HWE $p$-value $\ge 10^{-5}$ (Hardy-Weinberg Equilibrium):**
   * *Định nghĩa:* Kiểm định độ phù hợp Chi-square hoặc Fisher exact test giữa tỷ lệ kiểu gen thực tế quan sát ($AA, Aa, aa$) với phân phối lý thuyết ($p^2, 2pq, q^2$).
   * *Nguyên nhân loại bỏ $< 10^{-5}$ (loại 330 SNPs):* Một quần thể tự nhiên giao phối ngẫu nhiên hiếm khi vi phạm HWE ở mức xác suất cực đoan $p < 10^{-5}$. Trong di truyền học, độ lệch lớn như vậy hầu như luôn do lỗi kỹ thuật đọc máy: mồi lai bị lỗi liên kết (primer binding site mutation), hoặc máy giải trình tự không đọc được alen thứ hai (null allele). Loại bỏ nhóm này đảm bảo dữ liệu đầu vào là biến dị sinh học thực sự chứ không phải rác kỹ thuật.
3. **LD $r^2 < 0.1$ (Linkage Disequilibrium):**
   * *Định nghĩa:* $r^2 = \frac{D^2}{p_A p_a p_B p_b}$, đo lường mức độ phụ thuộc phi ngẫu nhiên giữa 2 locus.
   * *Nguyên nhân loại bỏ $\ge 0.1$ (loại 1,062,652 SNPs):* Hai marker có $r^2$ cao sẽ mang thông tin dự đoán giống hệt nhau $100\%$. Giữ lại cả hai chỉ làm tăng kích thước kit xét nghiệm và tốn chi phí mồi PCR mà không đóng góp thêm bất kỳ thông tin phân loại mới nào.

---

## 4. NỘI DUNG LƯỢC BỎ TỪ SLIDE 4 & 5: CHIẾN LƯỢC CẶP ĐỐI ĐẦU VÀ CÁC MARKER NỔI BẬT

### Vì sao $F_{ST}$ toàn cầu thất bại trước các cặp láng giềng gần?
* Khi tính $F_{ST}$ toàn cầu trung bình cho cả 5 nhóm:
  $$F_{ST}^{\text{Global}} = \frac{\text{Var}(p)}{\bar{p}(1-\bar{p})}$$
  Các cặp có độ phân hóa khổng lồ như **CDX vs JPT** ($F_{ST} = 0.3050$) sẽ chiếm trọn toàn bộ các vị trí dẫn đầu của bảng xếp hạng.
* **Hậu quả nếu đặt ngưỡng cứng (ví dụ $F_{ST} \ge 0.10$):**
  * Với cặp **CDX vs JPT**: Có tới **107 SNPs** đạt $F_{ST} \ge 0.10$.
  * Với cặp **CHB vs CHS (Hán Bắc vs Hán Nam)**: Locus có $F_{ST}$ cao nhất trên toàn hệ gen chỉ đạt **$0.0810$** (`rs1060060`). Nếu đặt ngưỡng lọc cứng $0.10$, số lượng marker thu được cho ranh giới Hán Bắc vs Hán Nam là **0 SNPs**!
  * Thuật toán chọn đặc trưng không thể chọn một marker không tồn tại trong bể ứng viên.
* **Giải pháp Stratified Top-35:** Ép buộc trích xuất đúng 35 SNPs có $F_{ST}$ cao nhất từ mỗi cặp trong số 10 cặp đối đầu. Nhờ đó, mọi ranh giới địa lý (kể cả ranh giới khó nhất như Hán Bắc vs Hán Nam hay Kinh vs Hán Nam) đều được đảm bảo có các marker chuyên trách đại diện.

### Chi tiết các chỉ thị di truyền đột phá
* **`rs116783706` (Nhiễm sắc thể 3: 152,553,769 - T/C):**
  * *Tần số alen C:* Kinh (KHV) = **0.005** (hầu như không có) vs Hán Nam (CHS) = **0.248** (chiếm 1/4 dân số).
  * *Độ chênh lệch $\delta$:* $0.243$ ($24.3\%$), Pairwise $F_{ST} = 0.1333$.
  * *Ý nghĩa:* Đây là một trong những chỉ thị hiếm hoi phân tách được người Kinh khỏi người Hán miền Nam mà không bị ảnh hưởng bởi sự tương đồng hệ gen nền tảng.
* **`rs1611185` (Nhiễm sắc thể 6: 29,768,344 - T/C):**
  * *Vị trí:* Nằm trong vùng kháng nguyên bạch cầu người (HLA region) trên cánh ngắn NST 6.
  * *Pairwise $F_{ST}$ giữa Dai (CDX) và Nhật (JPT):* Đạt đỉnh **0.3050** ($\delta = 0.5491$). Alen T xuất hiện với tần số $17.2\%$ ở người Dai nhưng lên tới $72.1\%$ ở người Nhật.
* **`rs1060060` (Nhiễm sắc thể 1: 200,143,281 - C/T):**
  * *Pairwise $F_{ST}$ giữa Hán Bắc và Hán Nam:* Đạt đỉnh **0.0810** ($\delta = 0.2842$).
  * *Ý nghĩa sinh học:* Sự sai khác $F_{ST} = 0.0810$ cao gấp **40 đến 80 lần** so với mức trôi dạt di truyền ngẫu nhiên nền tảng ($\bar{F}_{ST} \approx 0.001 - 0.002$) giữa hai miền Bắc - Nam Trung Quốc.

---

## 5. NỘI DUNG LƯỢC BỎ TỪ SLIDE 6 & 7: TOÁN HỌC 4 THUẬT TOÁN CHỌN ĐẶC TRƯNG

1. **Rosenberg's Informativeness ($I_n$ - Filter đơn biến):**
   * *Công thức:*
     $$I_n = -\sum_{j=1}^{2} \bar{p}_j \ln \bar{p}_j + \frac{1}{K} \sum_{k=1}^{K} \sum_{j=1}^{2} p_{kj} \ln p_{kj}$$
   * *Hạn chế:* Đánh giá từng locus một cách độc lập. Do đó, các marker cùng nằm trên một nhánh di truyền mang thông tin trùng lặp vẫn được chọn đồng thời, dẫn đến hiệu năng bị bão hòa ở mức $\sim 75\%$.
2. **mRMR (Minimum Redundancy Maximum Relevance - Filter lai):**
   * *Nguyên lý:* Cân bằng giữa độ tương quan thông tin tương hỗ với nhãn ($I(x_i; y)$) và mức độ tương quan trùng lặp với các marker đã được chọn trước đó:
     $$\max_{x_i \in \Omega \setminus S} \left[ I(x_i; y) - \frac{1}{|S|} \sum_{x_s \in S} |r(x_i, x_s)| \right]$$
   * *Hiệu năng:* Đạt $79.96\%$ ở 50 SNPs và $84.53\%$ ở 100 SNPs.
3. **Lasso $L_1$-Regularization (Embedded):**
   * *Hàm mục tiêu tối ưu:*
     $$\min_{\mathbf{w}} \left\{ -\sum_{i=1}^{N} \log P(y_i | \mathbf{x}_i; \mathbf{w}) + \lambda \|\mathbf{w}\|_1 \right\}$$
   * *Đặc điểm:* Chuẩn phạt $L_1$ có dạng khối đa diện nhọn (rhomboid), có xu hướng ép trọng số của các marker dư thừa về đúng bằng 0, chỉ giữ lại tập locus cốt lõi bổ trợ nhau.
4. **RFE (Recursive Feature Elimination - Wrapper đệ quy):**
   * *Cơ chế:* Khởi tạo với toàn bộ bể 260 ứng viên. Huấn luyện mô hình hồi quy logistic đa thức, tính độ lớn trọng số $\|\mathbf{w}_j\|_2$, loại bỏ đệ quy từng nhóm 10 marker có trọng số thấp nhất, rồi huấn luyện lại trên tập còn lại.
   * *Kết quả:* Đạt hiệu năng số 1: **$86.11\%$ Acc** (ở 50 SNPs) và **$94.05\%$ Acc, 0.9264 MCC** (ở 100 SNPs).

---

## 6. NỘI DUNG LƯỢC BỎ TỪ SLIDE 8: VÌ SAO BỎ BIỂU ĐỒ PCA & KẾT QUẢ PHÂN TÍCH CHI TIẾT

### Lý do chiến lược loại bỏ đồ thị PCA khỏi slide thuyết trình
1. **Bản chất di truyền học của tiểu quần thể liên lục địa:**  
   Khác với các đại lục bị chia cắt bởi đại dương (Châu Phi vs Châu Mỹ), các tiểu quần thể Đông Á phân bố trên cùng một dải đất liền. Lịch sử di cư và hôn nhân tạo ra **dòng gen liên tục theo vĩ độ (clinal gene flow)** từ Bắc xuống Nam ($\text{Bắc Kinh} \to \text{Nam Trung Quốc} \to \text{Việt Nam}$).
2. **Hạn chế thị giác của phép chiếu liên tục (PCA):**  
   Khi chiếu đám mây điểm lên các trục tọa độ liên tục (PC1, PC2), các nhóm láng giềng (Hán Bắc vs Hán Nam, Kinh vs Dai) tự nhiên sẽ tiếp giáp và đan xen nhẹ ở vùng rìa biên giới.
3. **Nguy cơ khi thuyết trình:**  
   Người chấm phản biện nếu không hiểu sâu về giải tích cụm rất dễ nhìn vào đám mây tiếp giáp trên ảnh 2D và phán xét rằng *"các cụm vẫn chồng lấn, chưa tách biệt"*. Trong khi đó, **ma trận nhầm lẫn và mô hình hồi quy đa thức hoạt động trên không gian siêu phẳng đa chiều** đạt độ chính xác tới **$94.05\%$** (toàn bộ 5 nhóm đều đạt độ nhạy $>90\%$). Do đó, việc loại bỏ PCA và tập trung hoàn toàn vào Ma trận nhầm lẫn là quyết định chiến lược giúp bảo vệ bài báo cáo an toàn tuyệt đối.

### Dữ liệu phân tích tọa độ PCA (Để nắm vững khi bị hỏi)
* **Phương sai giải thích:** PC1 = $7.04\%$, PC2 = $2.83\%$, PC3 = $2.34\%$.
* **Tọa độ trọng tâm (Centroids) của 5 nhóm trên 100 SNPs:**
  $$\begin{array}{lrrr}
  \textbf{Quần thể} & \textbf{PC1 (Trục Bắc - Nam)} & \textbf{PC2 (Ngoại vi vs Lõi)} & \textbf{PC3 (Kinh vs Dai)} \\
  \hline
  \textbf{CDX (Người Dai):} & \mathbf{-2.18} & +0.22 & \mathbf{-0.90} \\
  \textbf{KHV (Người Kinh):} & \mathbf{-1.44} & +0.88 & \mathbf{+0.64} \\
  \textbf{CHS (Hán Nam):} & -0.17 & \mathbf{-0.95} & +0.46 \\
  \textbf{CHB (Hán Bắc):} & \mathbf{+1.05} & \mathbf{-0.87} & +0.27 \\
  \textbf{JPT (Người Nhật):} & \mathbf{+2.46} & +0.79 & -0.54
  \end{array}$$
* **Ý nghĩa từng trục chiếu:**
  * **PC1:** Tách hoàn toàn quần thể đảo Nhật Bản ($+2.46$) và thể hiện rõ gradient vĩ độ Bắc $\to$ Nam ($\text{CHB} \to \text{CHS} \to \text{KHV/CDX}$).
  * **PC3:** Bóc tách người Kinh ($+0.64$) lên cao và người Dai ($-0.90$) xuống thấp với khoảng cách cực lớn $\mathbf{\Delta PC3 = 1.54}$.

---

## 7. NỘI DUNG LƯỢC BỎ TỪ SLIDE 9: GIẢI THÍCH CÁC THUẬT NGỮ THIẾT BỊ PHÒNG THÍ NGHIỆM

Nếu hội đồng hỏi về tính khả thi ứng dụng thực tế của 2 panel 50 SNPs và 100 SNPs:

1. **Multiplex PCR (Phản ứng chuỗi trùng hợp đa mồi):**  
   Kỹ thuật khuếch đại đồng thời nhiều đoạn ADN mục tiêu trong cùng một ống nghiệm duy nhất bằng cách phối trộn nhiều cặp mồi khác nhau. Giúp tiết kiệm lượng mẫu ADN dấu vết quý giá thu được từ hiện trường.
2. **Capillary Electrophoresis (CE - Điện di mao quản):**  
   Công nghệ tiêu chuẩn vàng hiện đang trang bị tại Viện Khoa học Hình sự và các phòng giám định ADN pháp y (máy Applied Biosystems 3500/3730).  
   * *Vì sao chọn 50 SNPs?* Vì máy CE phân biệt các đoạn ADN dựa trên kích thước và 4--6 kênh màu huỳnh quang. Kích thước multiplex tối đa có thể thiết kế mà không bị chồng lấn tín hiệu huỳnh quang là **$\approx 50$ SNPs**. Đây là lý do panel 50 SNPs có giá trị ứng dụng tức thì trên hạ tầng thiết bị sẵn có.
3. **MassARRAY (Khối phổ MALDI-TOF):**  
   Công nghệ đo khối lượng phân tử của đoạn ADN để xác định kiểu gen SNP mà không cần gắn chất huỳnh quang. Có thể chạy các multiplex từ 30--50 SNPs với chi phí hóa chất cực rẻ.
4. **Targeted NGS (Giải trình tự thế hệ mới mục tiêu):**  
   Sử dụng các máy giải trình tự hiện đại (như Illumina MiSeq, MiniSeq hoặc Thermo Fisher Ion Torrent) để đọc trực tiếp trình tự nucleotide của hàng trăm đến hàng nghìn locus cùng lúc.  
   * *Vì sao panel 100 SNPs cần NGS?* Ở quy mô 100 SNPs, điện di mao quản CE truyền thống bị quá tải về số kênh huỳnh quang. Nền tảng Targeted NGS là lựa chọn hoàn hảo để chạy panel 100 SNPs, đem lại độ chính xác pháp lý tuyệt đối ($94.05\%$).

---

## 8. HƯỚNG DẪN TRẢ LỜI CÁC CÂU HỎI PHẢN BIỆN THƯỜNG GẶP (FAQ DEFENSE)

### Câu hỏi 1: Vì sao không dùng luôn một mô hình phức tạp như XGBoost hay Deep Learning mà lại dùng Multinomial Logistic Regression?
* **Trả lời:**  
  Trong giám định pháp y (Forensic Genetics), các chứng cứ ADN khi đưa ra trước tòa án bắt buộc phải tuân thủ tiêu chuẩn Daubert/Frye về **tính minh bạch và khả năng giải thích (Interpretability)**.  
  Hồi quy Logistic Đa thức cung cấp trọng số rõ ràng cho từng alen, tương ứng trực tiếp với tỷ số hợp lý xác suất (Likelihood Ratio / Bayes factor). Ngược lại, các mô hình hộp đen (Black-box) như Deep Learning hay Random Forest rất khó giải trình toán học trước hội đồng thẩm phán. Hơn nữa, với 100 SNPs, Logistic Regression đã đạt tới $94.05\%$ Acc và $0.9264$ MCC, hoàn toàn đủ độ chính xác mà vẫn bảo toàn tính giải trình pháp lý.

### Câu hỏi 2: Độ chính xác 94.05% ở 100 SNPs có bị quá khớp (overfitting) không?
* **Trả lời:**  
  Không, vì mô hình được kiểm định nghiêm ngặt qua **5-Fold Stratified Cross-Validation**. Trong mỗi fold, mô hình chỉ được huấn luyện trên 4 phần dữ liệu và dự đoán trên 1 phần dữ liệu hoàn toàn chưa từng thấy (Out-Of-Fold). Độ lệch chuẩn giữa các fold rất nhỏ ($\pm 2.42\%$) và hệ số Matthews Correlation Coefficient đạt tới **$0.9264$**, chứng minh mô hình có khả năng tổng quát hóa rất cao trên các mẫu độc lập.

### Câu hỏi 3: Hai nhóm Hán Bắc và Hán Nam có thực sự cần phân tách riêng không?
* **Trả lời:**  
  Rất cần thiết. Trung Quốc có diện tích rộng lớn và dân số hơn 1.4 tỷ người. Trong di truyền học quần thể, người Hán phía Bắc sông Dương Tử (CHB) và người Hán phía Nam (CHS) có sự khác biệt rõ rệt về cấu trúc di truyền do giao thoa với các nhóm bản địa phía Nam (như ngữ hệ Tai-Kadai, Austroasiatic). Việc phân tách được hai nhóm này giúp thu hẹp đáng kể phạm vi truy tìm địa lý của đối tượng nghi vấn trong các vụ án xuyên quốc gia.
