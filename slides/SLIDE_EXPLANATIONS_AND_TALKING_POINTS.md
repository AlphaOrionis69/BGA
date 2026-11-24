# Danh mục giải thích chuyên sâu & tài liệu thuyết minh BGA Tầng 2
*(Dành cho diễn giả tra cứu, chuẩn bị bài nói và lựa chọn nội dung đưa vào slide)*

Tài liệu này tổng hợp cơ sở lý thuyết, công thức toán học, bản chất di truyền quần thể và các luận điểm giải thích cho từng slide trong bộ trình chiếu [bga_tier2_all_continents_slides.tex](file:///home/geuse/Documents/BGA/slides/bga_tier2_all_continents_slides.tex). Diễn giả có thể tra cứu nhanh các thông tin kỹ thuật, tên gọi đầy đủ và số liệu cụ thể để chủ động giải trình khi thuyết trình.

---

## Bảng quy ước ký hiệu $F_{ST}$ thống nhất toàn bộ bài báo cáo

Để đảm bảo tính nhất quán và không gây nhầm lẫn khi trình bày, báo cáo phân biệt rõ 3 khái niệm $F_{ST}$:

1. **$\bar{F}_{ST}^{\text{genome}}$ (Chỉ số $F_{ST}$ trung bình toàn hệ gen):**
   * *Định nghĩa:* Giá trị $F_{ST}$ trung bình cộng trên toàn bộ hàng triệu biến dị SNP khắp 22 nhiễm sắc thể thường giữa 2 quần thể.
   * *Ý nghĩa:* Đo lường **mức độ phân hóa di truyền tổng thể** tích lũy qua toàn bộ lịch sử tiến hóa và dòng gen (gene flow). Giá trị càng nhỏ thể hiện 2 quần thể càng đồng nhất về bộ gen.
   * *Ví dụ:* Cặp ESN vs YRI có $\bar{F}_{ST}^{\text{genome}} = 0.00280$ (thấp nhất toàn cầu trong dự án 1000 Genomes).

2. **$F_{ST}^{\text{locus}}$ (Chỉ số $F_{ST}$ của từng marker đơn lẻ):**
   * *Định nghĩa:* Giá trị $F_{ST}$ được tính độc lập tại một vị trí locus SNP cụ thể giữa 2 quần thể dựa trên công thức Weir \& Cockerham (1984):
     $$F_{ST}^{\text{locus}} = \frac{s^2}{\bar{p}(1-\bar{p}) + \frac{s^2}{r}}$$
   * *Ý nghĩa:* Đo lường **sức mạnh phân loại của từng marker đơn lẻ**. Giá trị càng cao thì marker đó càng hữu hiệu để tách biệt 2 quần thể.
   * *Ví dụ:* Locus `rs488758` có $\text{Max } F_{ST}^{\text{locus}} = 0.3137$ giúp tách người Peru (PEL) khỏi người Puerto Rico (PUR).

3. **$\bar{F}_{ST}^{\text{top50}}$ (Chỉ số $F_{ST}$ trung bình của Top 50 marker mạnh nhất):**
   * *Định nghĩa:* Sau khi xếp hạng toàn bộ các locus theo $F_{ST}^{\text{locus}}$ từ cao xuống thấp cho một cặp đối kháng, chọn ra 50 SNP có giá trị cao nhất và tính trung bình cộng.
   * *Ý nghĩa:* Đo lường **chất lượng ứng viên tốt nhất** đưa vào kho ứng viên trước khi chạy thuật toán chọn lọc đặc trưng.
   * *Ví dụ:* Cặp ESN vs YRI có $\bar{F}_{ST}^{\text{top50}} = 0.0572$ (gấp ~20 lần so với trung bình toàn hệ gen $0.00280$).

---

## Slide 1: Quy trình chuẩn hóa Tầng 2 & Khảo sát quy mô kho ứng viên $M_{\text{pair}}$

### 1. Chi tiết 4 tham số tiền xử lý dữ liệu sinh học (Bước 1)

Trong Bước 1, dữ liệu biến dị di truyền từ dự án 1000 Genomes (gồm hàng chục triệu SNP thô) được chuẩn hóa qua 4 bước lọc sinh học nghiêm ngặt:

1. **Tần số alen phụ (Minor Allele Frequency): $MAF \ge 0.05$ (5%)**
   * *Bản chất sinh học:* MAF là tần số của alen ít phổ biến thứ hai tại một locus trong quần thể.
   * *Mục đích lọc:* Loại bỏ các biến dị cực kỳ hiếm ($MAF < 0.05$). Trong bài toán nhận diện nguồn gốc địa lý (BGA), các biến dị hiếm thường là đột biến mới phát sinh gần đây (de novo), chỉ mang tính gia đình hoặc cá biệt, thậm chí có thể do lỗi đọc của máy giải trình tự (sequencing artifact). Các biến dị này không đại diện cho toàn bộ quần thể và rất dễ khiến mô hình máy học bị quá khớp (overfitting). Lọc $MAF \ge 0.05$ chỉ giữ lại các biến dị đa hình phổ biến (common variants), có tính ổn định cao qua nhiều thế hệ.

2. **Tỷ lệ đọc kiểu gen thành công (Call Rate): $\text{Call Rate} > 99\%$ (Missing rate $< 1\%$)**
   * *Bản chất kỹ thuật:* Là tỷ lệ phần trăm số mẫu thử mà máy giải trình tự đọc và xác định được kiểu gen chính xác (không bị mất tín hiệu hoặc không đọc được dữ liệu):
     $$\text{Call Rate} = \frac{\text{Số mẫu xác định được kiểu gen hợp lệ}}{\text{Tổng số mẫu khảo sát}} \times 100\%$$
   * *Mục đích lọc:* Đảm bảo chất lượng kỹ thuật cao nhất của dữ liệu. Nếu một locus có Call rate $< 99\%$, nghĩa là có trên 1% số cá thể bị khuyết dữ liệu. Việc loại bỏ các vị trí này giúp tránh sai số hệ thống khi huấn luyện mô hình, đồng thời không phải dùng đến các giải thuật gán ghép dữ liệu khuyết (imputation) vốn tiềm ẩn sai lệch.

3. **Kiểm định cân bằng Hardy-Weinberg (Hardy-Weinberg Equilibrium): $p_{\text{HWE}} > 10^{-5}$**
   * *Bản chất sinh học:* Định luật HWE phát biểu rằng trong một quần thể ngẫu phối lý tưởng, tần số alen và tần số kiểu gen duy trì trạng thái cân bằng ổn định qua các thế hệ ($p^2 + 2pq + q^2 = 1$). Giá trị $p$-value đo độ lệch giữa tần số kiểu gen thực tế so với kỳ vọng lý thuyết.
   * *Mục đích lọc:* Loại bỏ các locus có $p_{\text{HWE}} \le 10^{-5}$. Trong giải trình tự hệ gen người, một locus bị lệch nghiêm trọng khỏi cân bằng HWE hầu như chắc chắn là do **lỗi kỹ thuật giải trình tự** (genotyping errors, lỗi bắt cặp chéo của mồi PCR, hoặc hiện tượng bắt sai thể dị hợp / heterozygote calling bias). Ngưỡng $10^{-5}$ là chuẩn kiểm định quốc tế khắt khe để loại bỏ sai hỏng kỹ thuật.

4. **Cắt tỉa mất cân bằng liên kết gen (LD Pruning): $r^2 < 0.1$, khoảng cách vật lý $> 500\text{ kb}$**
   * *Bản chất sinh học:* Mất cân bằng liên kết gen (Linkage Disequilibrium - LD) là hiện tượng các locus nằm gần nhau trên cùng một nhiễm sắc thể có xu hướng di truyền cùng nhau qua các thế hệ thay vì phân ly độc lập. Hệ số $r^2$ đo mức độ tương quan giữa 2 locus ($r^2=0$: hoàn toàn độc lập; $r^2=1$: liên kết hoàn toàn, trùng lặp thông tin 100%).
   * *Mục đích lọc:* 
     * Loại bỏ hiện tượng đa cộng tuyến (multicollinearity) và dư thừa thông tin: Giúp mô hình máy học không bị chi phối bởi các cụm locus liên kết chặt.
     * Thuận lợi cho thiết kế sinh học phân tử: Các marker cách nhau $> 500\text{ kb}$ giúp việc thiết kế mồi PCR đa mồi (multiplex PCR) không bị tranh chấp hoặc can nhiễu vật lý.
   * *Kết quả:* Sau Bước 1, từ hàng triệu biến dị thô thu được một tập dữ liệu sạch gồm **~60.000 -- 66.000 SNPs độc lập hoàn toàn**.

### 2. Ý nghĩa của Bước 2 và Bước 3
* **Bước 2 (Lọc cặp thô $M_{\text{pair}}$):**
  * Với mỗi cặp đối kháng song phương $\binom{K}{2}$, tính chỉ số phân hóa từng locus $F_{ST}^{\text{locus}}$ trên ~60.000 SNPs đã lọc, sau đó trích top $M_{\text{pair}}$ SNPs có $F_{ST}^{\text{locus}}$ cao nhất để gom hợp thành kho ứng viên theo dải $[20, 30, 40, 50]$.
* **Bước 3 (Chọn lọc đặc trưng):**
  * Sử dụng 4 thuật toán chuẩn hóa (SVM-RFE, L1-Lasso, mRMR, Rosenberg's $I_n$) để giảm chiều từ kho ứng viên xuống kích thước panel mục tiêu $k \in [20, 100]$ SNPs.

### 3. Khảo sát cùng dải $M_{\text{pair}} \in [20, 30, 40, 50]$ cho cả 5 siêu quần thể
* Khảo sát đồng bộ trên cùng một lưới tham số giúp so sánh khách quan tác động của số cặp quần thể $\binom{K}{2}$ đến dung lượng kho ứng viên:
  * AMR có 4 quần thể $\implies \binom{4}{2} = 6\text{ cặp} \implies$ kho đạt 136 -- 222 SNPs.
  * EUR, SAS, EAS có 5 quần thể $\implies \binom{5}{2} = 10\text{ cặp} \implies$ kho đạt 180 -- 380 SNPs.
  * AFR có 7 quần thể $\implies \binom{7}{2} = 21\text{ cặp} \implies$ kho đạt 332 -- 816 SNPs.
* Tại AFR, do có 21 cặp đối kháng nên kho phình to rất nhanh ($332 \to 816$ SNPs), dẫn đến nguy cơ quá tải nhiễu nếu dùng kho đồng đều lớn ($M_{\text{base}}=50 \implies 816\text{ SNPs} > N=652\text{ mẫu}$), đòi hỏi phải có chiến lược tăng cường mục tiêu.

---

## Slide 2: Hiệu năng 4 thuật toán chọn lọc đặc trưng theo panel $k$ (AMR, EUR, SAS, EAS)

### 1. Bố cục tích hợp 4 đại lục & Tuyển chọn $M_{\text{pair}}^*$ tối ưu theo $k$
* Bảng số liệu tích hợp cả 4 đại lục trên cùng một slide (2x2 khối), hiển thị cấu hình $M_{\text{pair}}^*$ tối ưu thực nghiệm cho từng mức $k$:
  * Ở $k$ nhỏ ($20 - 40$ SNPs), $M_{\text{pair}}^* = 20 - 30$ giúp tập trung tín hiệu phân biệt rõ nhất, tránh đưa vào các marker nhiễu bậc thấp.
  * Ở $k$ lớn ($75 - 100$ SNPs), $M_{\text{pair}}^* = 40 - 50$ mở rộng không gian ứng viên, cung cấp đủ số lượng marker vi sai cho các cặp quần thể có độ trôi dạt nhỏ.

### 2. Trật tự thứ bậc hiệu năng: SVM-RFE > L1-Lasso > mRMR > Rosenberg's $I_n$
Trên toàn bộ các lục địa và ở mọi mức $k$, thứ bậc hiệu năng của 4 thuật toán tuân theo một quy luật nhất quán:

| Thứ hạng | Thuật toán | Loại mô hình | Hiệu năng tại $k=100$ | Cơ chế toán học tạo nên sự khác biệt |
| :---: | :--- | :--- | :---: | :--- |
| **#1** | **SVM-RFE** | Wrapper | 92.8% -- 99.7% | Tối ưu hóa trực tiếp khoảng cách biên phân tách (margin) đa biến; loại bỏ đệ quy các chiều thừa. |
| **#2** | **L1-Lasso** | Embedded | 86.9% -- 97.7% | Phạt chuẩn $L_1$ đưa các trọng số không quan trọng về đúng 0, giữ lại tập đặc trưng thưa tối ưu. |
| **#3** | **mRMR** | Filter đa biến | 79.9% -- 92.5% | Tối đa thông tin tương hỗ $MI$ và trừ trùng lặp Pearson, nhưng không tối ưu trực tiếp hàm mất mát phân loại. |
| **#4** | **Rosenberg's $I_n$** | Filter đơn biến | 62.6% -- 72.1% | Đánh giá từng locus độc lập; không nắm bắt được tương tác phối hợp giữa các locus. |

### 3. Bản chất di truyền Tầng 2: Trôi dạt di truyền cộng gộp tuyến tính (Additive Genetic Drift)
* Sự phân hóa giữa các quần thể con trong cùng một đại lục xảy ra trong thời gian tiến hóa gần (vài ngàn đến vài chục ngàn năm). Độ sai biệt tần số alen $\Delta p$ ở từng locus là nhỏ.
* Phân định một cá thể đòi hỏi sự cộng gộp đồng thời của hàng chục biến thiên tần số alen nhỏ trên không gian vector đa chiều:
  $$\mathbf{w}^T \mathbf{x} + b = \sum_{j=1}^k w_j x_j + b$$
* Siêu phẳng của Linear SVM phù hợp với bản chất cộng gộp trôi dạt di truyền này, giúp SVM-RFE tìm ra tổ hợp locus tương hỗ lẫn nhau, mang lại hiệu năng cao hơn so với các phương pháp lọc đơn biến $I_n$ hay mRMR.

---

## Slide 3: Điểm ngưỡng tối thiểu $k^*$ đạt chuẩn pháp y $\ge 90\%$ trên các đại lục

### 1. Bảng ngưỡng $k^*$ và thứ bậc phân hóa toàn cầu
* Bảng ngưỡng xác định quy mô panel tối thiểu cần thiết để từng lục địa đạt độ chính xác $\ge 90\%$:
  * **AMR:** $k^* = 30$ SNPs (Độ chính xác 90.50\%)
  * **EAS:** $k^* = 70$ SNPs (Độ chính xác 91.87\%)
  * **SAS:** $k^* = 75$ SNPs (Độ chính xác 91.12\%)
  * **EUR:** $k^* = 80$ SNPs (Độ chính xác 91.44\%)
  * **AFR:** $k^* = 90$ SNPs (Độ chính xác 91.26\%)
* Thứ bậc phân hóa:
  $$\mathbf{AMR \, (k^*=30) \;<\; EAS \, (k^*=70) \;<\; SAS \, (k^*=75) \;<\; EUR \, (k^*=80) \;<\; AFR \, (k^*=90)}$$

---

## Slide 4: Cơ chế nhân khẩu học & di truyền quần thể giải thích ngưỡng $k^*$

### 1. Nhóm phân hóa nhanh: Châu Mỹ, Đông Á & Nam Á ($k^* = 30 - 75$ SNPs)
* **Châu Mỹ (AMR -- $k^*=30$ SNPs):** Cần ít marker nhất nhờ cấu trúc pha trộn ba dòng máu (bản địa châu Mỹ + châu Âu + châu Phi) diễn ra trong 500 năm qua. Độ lệch tần số alen giữa các nhóm con (như PEL vs PUR có $F_{ST}^{\text{locus}}$ đạt tới 0.3137) là rất lớn, nên chỉ cần $k=30$ SNPs là đạt 90.5%, và đạt 99.7% ở $k=100$.
* **Đông Á (EAS -- $k^*=70$ SNPs) & Nam Á (SAS -- $k^*=75$ SNPs):** Phân hóa rõ theo các dòng ngữ hệ và địa lý (Hán Bắc CHB vs Hán Nam CDX/CHS, Nhật Bản JPT và Kinh Việt Nam KHV; Gujarati Ấn-Âu vs Tamil Dravidian ITU/STU). Panel 70--75 SNPs đạt $\ge 91\%$, phù hợp cho các xét nghiệm CE/PCR.

### 2. Nhóm phân hóa phức tạp: Châu Âu & Châu Phi ($k^* = 80 - 90$ SNPs)
* **Châu Âu (EUR -- $k^*=80$ SNPs):** Lịch sử di cư, hôn nhân và luân chuyển dòng gen tự do giữa các quốc gia Tây Bắc Âu (CEU, GBR) và Nam Âu (TSI, IBS) diễn ra liên tục qua hàng nghìn năm khiến sai biệt di truyền nội bộ Tây Âu nhỏ ($\bar{F}_{ST}^{\text{genome}} < 0.01$). Riêng Phần Lan (FIN) tách biệt sớm do hiệu ứng thắt cổ chai di truyền (bottleneck).
* **Châu Phi (AFR -- $k^*=90 - 100$ SNPs):** Độ đa dạng alen cao nhất thế giới và kích thước khối liên kết gen ngắn. Có 21 cặp đối kháng; trong đó cặp ESN và YRI có sai biệt $\bar{F}_{ST}^{\text{genome}} = 0.0028$ rất nhỏ, đòi hỏi kỹ thuật tăng cường cặp khó.

---

## Slide 5: Thách thức di truyền học đặc thù tại châu Phi (AFR)

### 1. Danh tính & Giá trị $\bar{F}_{ST}^{\text{genome}}$ của 5 cặp đối kháng khó nhất ($\bar{F}_{ST}^{\text{genome}} < 0.005$)
1. **ESN vs YRI ($\bar{F}_{ST}^{\text{genome}} = \mathbf{0.00280}$, $\bar{F}_{ST}^{\text{top50}} = 0.0572$):**
   * *ESN:* Esan in Nigeria (Người Esan, bang Edo, miền Nam Nigeria).
   * *YRI:* Yoruba in Ibadan, Nigeria (Người Yoruba, thành phố Ibadan, Tây Nam Nigeria).
   * *Đặc điểm:* Cận kề địa lý miền Nam Nigeria, cùng ngữ hệ Niger-Congo, $\bar{F}_{ST}^{\text{genome}}$ thấp nhất toàn cầu trong dự án 1000 Genomes.
2. **ACB vs YRI ($\bar{F}_{ST}^{\text{genome}} = \mathbf{0.00385}$, $\bar{F}_{ST}^{\text{top50}} = 0.0564$):**
   * *ACB:* African Caribbeans in Barbados (Người gốc Phi ở đảo quốc Barbados, Caribe).
   * *Đặc điểm:* Tổ tiên người gốc Phi tại Barbados chủ yếu đến từ vịnh Benin (quê hương người Yoruba).
3. **GWD vs MSL ($\bar{F}_{ST}^{\text{genome}} = \mathbf{0.00439}$, $\bar{F}_{ST}^{\text{top50}} = 0.0618$):**
   * *GWD:* Gambian in Western Divisions (Gambia, Tây Phi).
   * *MSL:* Mende in Sierra Leone (Sierra Leone, Tây Phi).
   * *Đặc điểm:* Cùng thuộc dải văn hóa duyên hải Thượng Guinea ở Tây Phi.
4. **ACB vs ESN ($\bar{F}_{ST}^{\text{genome}} = \mathbf{0.00439}$, $\bar{F}_{ST}^{\text{top50}} = 0.0633$):**
   * *Đặc điểm:* Dòng máu tổ tiên Tây Phi chung giữa nhóm di cư hải ngoại và người Esan Nigeria.
5. **ACB vs ASW ($\bar{F}_{ST}^{\text{genome}} = \mathbf{0.00463}$, $\bar{F}_{ST}^{\text{top50}} = 0.0675$):**
   * *ASW:* Americans of African Ancestry in SW USA (Người Mỹ gốc Phi ở Tây Nam Hoa Kỳ).
   * *Đặc điểm:* Cả hai đều là quần thể người gốc Phi hải ngoại mang cấu trúc pha trộn (75--85% gốc Phi + 15--25% gốc Châu Âu).

### 2. Hạn chế của kho đồng đều ($M_{\text{base}}=20$)
* Trong kho đồng đều, 21 cặp đối kháng đều nhận số lượng ứng viên ngang nhau.
* Các cặp phân hóa mạnh (như Luhya Kenya LWK ở Đông Phi so với Tây Phi, $\bar{F}_{ST}^{\text{genome}} > 0.015$) có tín hiệu mạnh, chiếm các vị trí ưu tiên của mô hình.
* Các locus phân biệt ESN vs YRI có tín hiệu yếu hơn, dễ bị mô hình bỏ sót, khiến độ nhạy ESN--YRI chỉ đạt ~73% ở các panel nhỏ.

---

## Slide 6: Chiến lược tăng cường cho cặp khó (Hard-Pair Boosting) tại châu Phi

### 1. Cơ sở lý thuyết của kỹ thuật cấp bù bất đối xứng
* **Nguyên lý:** Thay vì đối xử cào bằng 21 cặp, áp dụng cơ chế cấp bù thông tin có trọng số:
  $$M_{\text{pair}} = \begin{cases} M_{\text{base}}, & \text{với 16 cặp thường} \\ \lambda \times M_{\text{base}}, & \text{với 5 cặp khó nhất } (\bar{F}_{ST}^{\text{genome}} < 0.005) \end{cases}$$
* **Hệ số tăng cường $\lambda \in [1, 2, 3, 4]$:** Lấy thêm gấp 2 đến 4 lần số lượng locus ứng viên cho 5 cặp khó đưa vào kho chung.
* **Cơ chế hoạt động:** Bằng cách tăng mật độ ứng viên đặc hiệu cho ranh giới ESN vs YRI và duyên hải Tây Phi, thuật toán SVM-RFE có đủ dữ liệu để tìm ra siêu phẳng phân tách tối ưu.

---

## Slide 7: So sánh trực tiếp cấu hình tốt nhất giữa kho đồng đều & tăng cường (AFR)

### 1. So sánh công bằng giữa hai cấu hình tối ưu nhất ở cùng panel $k$
Bảng số liệu so sánh đối đầu giữa **Cấu hình tối ưu của Kho đồng đều** ($M_b \in [20..50], \lambda=1$) và **Cấu hình tối ưu của Tăng cường** ($\lambda \ge 2$) tại từng mức $k$:
* **Tại $k = 75$ SNPs:**
  * Đồng đều tốt nhất ($M_b=20$): Acc 85.12%, F1 0.8506, ESN 85.7%, YRI 84.3%.
  * Tăng cường tốt nhất ($M_b=20, \lambda=2$): Acc 85.90%, F1 0.8552, ESN 85.8%, YRI 87.9% (+3.6%).
* **Tại $k = 100$ SNPs:**
  * Đồng đều tốt nhất ($M_b=50$): Acc 90.64%, F1 0.9047, ESN 92.9%, YRI 86.0%.
  * Tăng cường tốt nhất ($M_b=30, \lambda=2$): Acc 91.56% (+0.92%), F1 0.9096, ESN 97.0% (+4.1%), YRI 90.8% (+4.8%). *(Lưu ý: Tăng cường chỉ cần kho cơ sở $M_b=30$ nhỏ hơn nhưng hiệu năng cao hơn kho đồng đều phình to $M_b=50$).*
* **Tại $k = 120$ SNPs:**
  * Đồng đều tốt nhất ($M_b=20$): Acc 94.32%, F1 0.9433, ESN 92.9%, YRI 94.5%.
  * Tăng cường tốt nhất ($M_b=20, \lambda=4$): Acc 95.40% (+1.08%), F1 0.9545, ESN 93.9%, YRI 97.3% (+2.8%).
* **Tại $k = 140$ SNPs:**
  * Đồng đều tốt nhất ($M_b=40$): Acc 96.32%, F1 0.9599, ESN 99.0%, YRI 97.2%.
  * Tăng cường tốt nhất ($M_b=30, \lambda=2$): Acc 97.54% (+1.22%), F1 0.9741, ESN 97.9%, YRI 99.0% (+1.8%).
* **Tại $k = 150$ SNPs:**
  * Đồng đều tốt nhất ($M_b=40$): Acc 97.70%, F1 0.9739, ESN 100.0%, YRI 96.2%, ASW 92.7%, ACB 93.7%.
  * Tăng cường tốt nhất ($M_b=30, \lambda=2$): Acc 97.85%, F1 0.9783, ESN 97.9%, YRI 98.1% (+1.9%), ASW 96.4% (+3.7%), ACB 94.7% (+1.0%).

---

## Slide 8: Phân tích kết quả chiến lược tăng cường AFR

### 1. Các luận điểm phân tích cốt lõi
* **Hiệu năng cao hơn ở cùng kích thước panel $k$:** Ngay cả khi so sánh với cấu hình đồng đều tốt nhất, tăng cường vẫn đạt độ chính xác cao hơn từ +0.15% đến +1.22%, đạt đỉnh 97.85% tại $k=150$ (Macro F1 = 0.9783).
* **Cải thiện độ nhạy cho cặp ESN vs YRI ($\bar{F}_{ST}^{\text{genome}}=0.0028$):** Tại $k=100$, độ nhạy của ESN đạt 97.0% (so với 92.9% của đồng đều tốt nhất $M_b=50$); tại $k=150$, cả hai nhóm đạt trên 97.9% -- 98.1%.
* **Độ nhạy phân bố cân bằng:** Toàn bộ 7 quần thể con đều đạt độ nhạy từ 94.7% đến 100.0% tại $k=150$, không có nhóm nào bị giảm sút do việc bù thêm marker cho cặp khó.
* **Điểm dừng thực tế tại $k=150$ SNPs:** Ở mức $k=140 - 150$, độ chính xác đã đạt trên 97.5%, không cần mở rộng lên 200 SNPs để tiết kiệm chi phí và đơn giản hóa thiết kế thí nghiệm.

---

## Slide 9: Các chỉ thị SNP phân hóa hữu ích nhất đại diện cho các cặp quần thể

### 1. Ý nghĩa sinh học & di truyền của các locus Rank 1 tiêu biểu
* **AMR (`rs488758`, Chr 8):** Max $F_{ST}^{\text{locus}}=0.3137$, phân biệt người bản địa Peru PEL khỏi quần thể lai Puerto Rico PUR.
* **EAS (`rs4939526`, Chr 11):** Max $F_{ST}^{\text{locus}}=0.1167$, phân biệt người Hán Bắc Kinh CHB ($f=0.005$) khỏi Nhật Bản JPT ($f=0.212$).
* **SAS (`rs13001192`, Chr 2):** Max $F_{ST}^{\text{locus}}=0.1451$, phân biệt người Gujarati GIH khỏi Punjabi PJL.
* **EUR (`rs1033302`, Chr 2):** Max $F_{ST}^{\text{locus}}=0.1644$, phản ánh nguồn gốc di truyền biệt lập Phần Lan FIN so với Nam Âu Tây Ban Nha IBS.
* **AFR (`rs4559962`, Chr 17):** Max $F_{ST}^{\text{locus}}=0.1362$, phân tách Tây Phi Gambia GWD với Nigeria YRI.
* **AFR (`rs2284843`, Chr 3):** Max $F_{ST}^{\text{locus}}=0.0955$, chỉ thị tăng cường phân biệt cặp Nigeria khó nhất ESN vs YRI.

---

## Slide 10: Khuyến nghị thực hành & quy mô panel tối ưu cho từng đại lục

### 1. Bảng quy mô khuyến nghị theo đại lục
* **Châu Mỹ (AMR):** 30 -- 50 SNPs, đạt độ chính xác 90.50% -- 96.55%.
* **Đông Á (EAS):** 70 -- 100 SNPs, đạt độ chính xác 91.87% -- 96.82%.
* **Nam Á (SAS):** 75 -- 100 SNPs, đạt độ chính xác 91.12% -- 95.87%.
* **Châu Âu (EUR):** 80 -- 100 SNPs, đạt độ chính xác 91.44% -- 93.64%.
* **Châu Phi (AFR):** 140 -- 150 SNPs, đạt độ chính xác 97.54% -- 97.85%.

### 2. Thiết kế Bộ kit tích hợp toàn cầu (Master 500-SNP Panel)
* **Cấu trúc:** Tuyển chọn 100 SNPs đại diện tối ưu nhất từ mỗi siêu quần thể $\to$ tổng hợp thành bộ kit chuẩn gồm **500 SNPs độc lập toàn cầu**.
* **Khả năng tương thích công nghệ:** 500 SNPs hoàn toàn nằm trong giới hạn công suất phân tích của các hệ thống giải trình tự thế hệ mới (NGS/MPS) chuyên dụng cho pháp y như **Illumina MiSeq FGx** hoặc **Thermo Fisher Ion GeneStudio S5**.
* **Chiến lược phân tầng một lần chạy:** Dữ liệu giải trình tự của 500 SNPs được phân tích qua thuật toán phân loại 2 tầng: Tầng 1 gán nhãn siêu quần thể (độ chính xác > 99%), Tầng 2 kích hoạt mô hình chuyên biệt để bóc tách tiểu quần thể chi tiết.

---

## Slide 11: Định hướng nghiên cứu tiếp theo & ứng dụng thực tế

### 1. Trí tuệ nhân tạo có thể giải thích (Explainable AI -- TreeSHAP)
* **Giải trình minh bạch từng ca giám định (Local Attribution):**
  * Trong ứng dụng pháp y, cơ quan tố tụng không thể chấp nhận kết luận phân loại dạng "hộp đen" (black-box model).
  * Ứng dụng thuật toán **TreeSHAP** (Shapley Additive exPlanations) cho phép phân rã dự đoán của mô hình thành đóng góp định lượng cụ thể của từng alen.
  * Xuất biểu đồ thác nước (**Waterfall plot**) cho từng cá thể: hiển thị rõ alen tại locus nào kéo xác suất về phía phân quần thể nào, giúp giám định viên giải trình mạch lạc cơ sở kết luận trước hội đồng khoa học và tòa án.
* **Đánh giá tầm quan trọng đặc trưng toàn cục (Global Feature Importance):**
  * Sử dụng biểu đồ **Beeswarm plot** để khảo sát trên toàn bộ quần thể xem marker nào có trọng số đóng góp lớn nhất, đồng thời phát hiện các tương tác alen phi tuyến phức tạp (epistasis).

### 2. Kiểm chứng thực nghiệm sinh học phân tử & Mở rộng ứng dụng
* **Thử nghiệm trên mẫu ADN hiện trường (Degraded / Low-template DNA):**
  * Mẫu ADN thu thập tại hiện trường vụ án hoặc mẫu hài cốt thường bị thoái hóa nặng, phân mảnh ngắn ($< 200\text{ bp}$) hoặc hàm lượng cực thấp.
  * Cần tiến hành thực nghiệm khuếch đại đa mồi (multiplex PCR) với các đoạn khuếch đại ngắn (short amplicons) để kiểm tra độ nhạy và giới hạn phát hiện (LOD) thực tế của panel.
* **Mở rộng sang Microhaplotypes:**
  * Ghép các cụm gồm 2 đến 4 SNP nằm liền kề nhau trong phạm vi $< 200\text{ bp}$ thành các locus **microhaplotype**.
  * Microhaplotype không có hiện tượng vạch phụ (stutter) như STR, lại có đa alen (multiallelic), giúp tăng vọt sức mạnh phân biệt và hỗ trợ cực tốt cho bài toán tách nguồn mẫu ADN hỗn hợp (DNA mixtures).
* **Mở rộng sang các quần thể chưa có trong 1000 Genomes:**
  * Đánh giá và tinh chỉnh mô hình trên các tập dữ liệu hệ gen người Việt Nam (người Kinh và các dân tộc thiểu số) nhằm phục vụ trực tiếp cho công tác pháp y và nhân chủng học trong nước.
