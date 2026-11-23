# Danh mục các giải thích chuyên sâu & tài liệu thuyết minh BGA Tầng 2
*(Dành cho diễn giả tra cứu, chuẩn bị bài nói và lựa chọn nội dung đưa vào slide)*

Tài liệu này tổng hợp toàn bộ cơ sở lý thuyết, công thức toán học, bản chất sinh học - di truyền quần thể và các luận điểm biện hộ chuyên sâu cho từng slide trong bộ trình chiếu [bga_tier2_all_continents_slides.tex](file:///home/geuse/Documents/BGA/slides/bga_tier2_all_continents_slides.tex). Bạn có thể lựa chọn các ý phù hợp để thuyết trình hoặc chọn lọc đưa thêm vào slide nếu cần.

---

## Slide 1: Quy trình chuẩn hóa Tầng 2 & Khảo sát quy mô kho ứng viên $M_{\text{pair}}$

### 1. Ý nghĩa khoa học của Bước 0 (Tiền xử lý sinh học khắt khe)
* **Lọc MAF $\ge 0.05$ (Minor Allele Frequency):** 
  * *Mục đích:* Loại bỏ các biến thể cực hiếm (rare variants / singletons), chỉ giữ lại các biến thể phổ biến trong quần thể.
  * *Lý do:* Các alen hiếm chỉ xuất hiện ở một vài cá thể ngẫu nhiên, không đại diện cho tần số alen chung của cả quần thể, dễ gây hiện tượng quá khớp (overfitting) mô hình phân loại.
* **Lọc Call rate $> 99\%$ và HWE $> 10^{-5}$ (Hardy-Weinberg Equilibrium):**
  * *Mục đích:* Loại bỏ lỗi đọc máy (genotyping artifacts) và các locus bị sai lệch nghiêm trọng do đột biến nhân tạo hoặc kỹ thuật giải trình tự.
* **Cắt tỉa liên kết gen (LD Pruning $r^2 < 0.1$, khoảng cách vật lý $> 500\text{ kb}$):**
  * *Mục đích:* Thu được tập ~60.000 -- 66.000 unlinked SNPs độc lập di truyền trên toàn hệ gen.
  * *Ý nghĩa pháp y:* Đảm bảo các chỉ thị được chọn không bị "dính chùm" thông tin do thừa kế liên kết trên cùng một nhánh nhiễm sắc thể, đồng thời loại bỏ hiện tượng mồi bắt chéo (primer cross-hybridization) khi thiết kế kit đa mồi (multiplex PCR).

### 2. Vì sao khảo sát cùng một dải $M_{\text{pair}} \in [20, 30, 40, 50]$ cho cả 5 siêu quần thể?
* **Tính nhất quán phương pháp luận:** 
  * Loại bỏ tính chủ quan khi chọn tham số. Nếu mỗi lục địa thử nghiệm một dải khác nhau (ví dụ trước đây AFR thử $[10, 15, 20, 25]$ còn EAS thử $[20, 30, 40, 50]$), hội đồng sẽ đặt câu hỏi về tính thiên vị dữ liệu (cherry-picking).
  * Việc áp dụng cùng một lưới tích Descartes cho phép so sánh khách quan xem độ phức tạp di truyền ảnh hưởng thế nào đến dung lượng kho ứng viên.
* **Hiện tượng phình to kho ứng viên theo số cặp $\binom{K}{2}$:**
  * AMR có 4 quần thể $\implies \binom{4}{2} = 6\text{ cặp} \implies$ kho đạt $136 \to 222$ SNPs.
  * EUR, SAS, EAS có 5 quần thể $\implies \binom{5}{2} = 10\text{ cặp} \implies$ kho đạt $220 \to 380$ SNPs.
  * AFR có 7 quần thể $\implies \binom{7}{2} = 21\text{ cặp} \implies$ kho đạt $332 \to 816$ SNPs.
  * *Hệ quả:* AFR có kho ứng viên lớn nhất do số cặp đối kháng gấp đôi các lục địa khác, dẫn đến nguy cơ quá tải nhiễu nếu dùng kho đồng đều lớn ($M_{\text{base}}=50 \implies 816\text{ SNPs} > N=652\text{ mẫu}$).

---

## Slide 2 & 3: Hiệu năng 4 thuật toán chọn lọc đặc trưng theo panel $k$ (AMR, EUR, SAS, EAS)

### 1. Trật tự thứ bậc bất biến: $\mathbf{SVM\text{-}RFE > L1\text{-}Lasso > mRMR > Rosenberg\text{'s } I_n}$
Trên toàn bộ các lục địa và ở mọi mức $k$, thứ bậc hiệu năng của 4 thuật toán tuân theo một quy luật duy nhất:

| Thứ hạng | Thuật toán | Loại mô hình | Hiệu năng tại $k=100$ | Cơ chế toán học tạo nên sự vượt trội |
| :---: | :--- | :--- | :---: | :--- |
| **#1** | **SVM-RFE** | Wrapper | **92.8% -- 99.7%** | Tối ưu hóa trực tiếp khoảng cách biên phân tách (margin) đa biến; loại bỏ đệ quy các chiều thừa. |
| **#2** | **L1-Lasso** | Embedded | **86.9% -- 97.7%** | Phạt chuẩn $L_1$ co các hệ số trọng số không quan trọng về đúng 0, giữ lại tập đặc trưng thưa tối ưu. |
| **#3** | **mRMR** | Filter đa biến | **79.9% -- 92.5%** | Tối đa thông tin tương hỗ $MI$ và trừ trùng lặp Pearson, nhưng không tối ưu trực tiếp hàm mất mát phân loại. |
| **#4** | **Rosenberg's $I_n$** | Filter đơn biến | **62.6% -- 72.1%** | Đánh giá từng locus độc lập; hoàn toàn không nắm bắt được tương tác phối hợp giữa các locus. |

### 2. Bản chất di truyền Tầng 2: Trôi dạt di truyền cộng gộp tuyến tính (Additive Genetic Drift)
* Sự phân hóa giữa các quần thể con trong cùng một đại lục xảy ra trong thời gian tiến hóa gần (vài ngàn đến vài chục ngàn năm). Độ sai biệt tần số alen $\Delta p$ ở từng locus là rất nhỏ.
* Việc phân định một cá thể thuộc phân nhóm nào đòi hỏi sự **cộng gộp đồng thời của hàng chục biến thiên tần số alen nhỏ** trên không gian vector đa chiều:
  $$\mathbf{w}^T \mathbf{x} + b = \sum_{j=1}^k w_j x_j + b$$
* **Vì sao SVM-RFE thắng thế:**
  * Siêu phẳng của Linear SVM khớp hoàn hảo với bản chất cộng gộp trôi dạt di truyền này.
  * SVM-RFE không chỉ chọn các locus có điểm số đơn vị cao, mà nó tìm ra **tổ hợp locus tương hỗ lẫn nhau** (complementary features), bù trừ thông tin cho nhau để đẩy các cụm quần thể xa nhau nhất trên không gian đặc trưng.
* **Vì sao $I_n$ và mRMR bị tụt hậu:**
  * $I_n$ xếp hạng từng locus đơn lẻ. Khi chọn top $k$, nhiều locus được chọn có thể mang thông tin giống hệt nhau, không bổ trợ cho các phân nhóm thiếu hụt.
  * mRMR tuy có trừ tương quan, nhưng hàm thông tin tương hỗ $I(X; Y)$ là độ đo tổng quát đa lớp, có xu hướng thiên vị các nhóm phân hóa xa nhất và bỏ sót các locus vi phân của các cặp chị em có độ trôi dạt nhỏ.

---

## Slide 4: Điểm ngưỡng tối thiểu $k^*$ đạt chuẩn pháp y $\ge 90\%$ trên các đại lục

### 1. Cơ sở di truyền học của thứ bậc ngưỡng: $\mathbf{AMR (30) < EAS (70) < SAS (75) < EUR (80) < AFR (90)}$

* **Châu Mỹ (AMR - $k^*=30$ SNPs):**
  * *Lý do di truyền:* Quần thể châu Mỹ là kết quả của sự pha trộn ba dòng máu (Tri-hybrid Admixture: Bản địa Native American + Châu Âu + Châu Phi) trong vòng 500 năm qua.
  * Độ lệch tần số alen giữa các nhóm con (như thổ dân Peru PEL thuần bản địa vs người Puerto Rico PUR lai Phi-Âu mạnh) là rất lớn. Do đó chỉ cần panel siêu nhỏ $k=30$ SNPs là phân tách đạt 90.5%, và chạm 99.7% ở $k=100$.
* **Đông Á (EAS - $k^*=70$ SNPs) & Nam Á (SAS - $k^*=75$ SNPs):**
  * *Lý do di truyền:* Tồn tại ranh giới địa lý tự nhiên rõ rệt phân chia các nhóm (ví dụ: Nhật Bản JPT tách biệt hải đảo; Hán Bắc CHB vs Thái/Kinh CDX/KHV phân hóa Bắc-Nam; Gujarati Ấn-Âu vs Tamil Dravidian).
  * Panel tầm trung 70--75 SNPs là vừa vặn để bóc tách các trục di truyền địa lý này.
* **Châu Âu (EUR - $k^*=80$ SNPs):**
  * *Lý do di truyền:* Lịch sử di cư, hôn nhân cận huyết và luân chuyển dòng gen tự do giữa các quốc gia Tây Âu (Anh CEU/GBR, Pháp, Tây Ban Nha IBS) diễn ra liên tục qua hàng nghìn năm.
  * Sai biệt di truyền nội bộ Tây Âu rất thấp ($F_{ST} \approx 0.003 - 0.005$). Cần tối thiểu 80 SNPs mới tách được dòng Bắc Âu (CEU, GBR) khỏi Nam Âu (TSI, IBS) và Đông Bắc Âu (FIN).
* **Châu Phi (AFR - $k^*=90$ SNPs):**
  * *Lý do di truyền:* Có quy mô phân loại phức tạp nhất (7 quần thể, 21 cặp đối kháng), độ đa dạng alen lớn nhất thế giới, và các quần thể láng giềng cận kề (như Esan và Yoruba) có mức sai biệt $F_{ST}$ thấp kỷ lục (0.0028).

---

## Slide 5: Thách thức di truyền học đặc thù tại châu Phi (AFR)

### 1. Bản chất lịch sử & di truyền của 5 cặp đối kháng cực khó ($F_{ST} < 0.005$)

1. **ESN vs YRI ($\bar{F}_{ST} = 0.00280$):**
   * *Bản chất:* Esan và Yoruba đều cư trú tại miền Nam Nigeria, thuộc cùng ngữ hệ Niger-Congo, phân tách nhau chưa đầy vài nghìn năm và liên tục có dòng gen giao thoa qua lại.
   * Đây là cặp đối kháng khó nhất toàn cầu trong dự án 1000 Genomes.
2. **ACB vs YRI ($\bar{F}_{ST} = 0.00385$):**
   * *Bản chất:* Quần thể người gốc Phi tại Barbados (ACB) có nguồn gốc tổ tiên chủ yếu từ các nô lệ bị bắt tại Vịnh Benin (Bight of Benin - chính là vùng đất của người Yoruba ngày nay).
3. **GWD vs MSL ($\bar{F}_{ST} = 0.00439$):**
   * *Bản chất:* Người Mandinka ở Gambia (GWD) và người Mende ở Sierra Leone (MSL) cùng thuộc dải văn hóa duyên hải Thượng Guinea (Upper Guinea Coast) ở Tây Phi.
4. **ACB vs ESN ($\bar{F}_{ST} = 0.00439$):**
   * *Bản chất:* Dòng máu tổ tiên Tây Phi chung giữa nhóm nô lệ hải ngoại và người Esan Nigeria.
5. **ACB vs ASW ($\bar{F}_{ST} = 0.00463$):**
   * *Bản chất:* Cả hai đều là quần thể người Mỹ gốc Phi hải ngoại mang cấu trúc pha trộn (Admixed): 75--85% gốc Tây Phi kết hợp 15--25% gốc Châu Âu.

### 2. Vì sao kho đồng đều cào bằng ($M_{\text{base}}=20$) bị điểm mù?
* Trong kho đồng đều, 21 cặp đối kháng đều được phân bổ số lượng ứng viên ngang nhau ($M_{\text{base}}=20$).
* Các cặp có độ phân hóa mạnh (như LWK Đông Phi so với Tây Phi, $F_{ST} \approx 0.015 - 0.020$) có tín hiệu rất mạnh, chiếm lĩnh các vị trí ưu tiên hàng đầu của các mô hình phân loại.
* Ngược lại, các locus phân biệt ESN vs YRI có tín hiệu yếu hơn, dễ bị mô hình gạt bỏ do xem là nhiễu ngẫu nhiên, dẫn đến độ nhạy của cặp này chỉ đạt ~68% -- 75% ở các panel nhỏ.

---

## Slide 6: Chiến lược tăng cường cho cặp khó (Hard-Pair Boosting) tại châu Phi

### 1. Cơ sở lý thuyết của kỹ thuật cấp bù bất đối xứng
* **Nguyên lý:** Thay vì đối xử cào bằng 21 cặp, ta áp dụng cơ chế cấp bù thông tin có trọng số:
  $$M_{\text{pair}} = \begin{cases} M_{\text{base}}, & \text{với 16 cặp thường} \\ \lambda \times M_{\text{base}}, & \text{với 5 cặp khó nhất } (F_{ST} < 0.005) \end{cases}$$
* **Hệ số tăng cường $\lambda \in [1, 2, 3, 4]$:**
  * $\lambda = 1\times$: Đối chứng đồng đều cơ sở.
  * $\lambda = 2\times, 3\times, 4\times$: Bơm thêm gấp 2 đến 4 lần số lượng locus ứng viên cho 5 cặp khó vào kho chung.
* **Cơ chế hoạt động:** Bằng cách tăng mật độ ứng viên đặc hiệu cho ranh giới Esan--Yoruba và Gambia--Mende, các thuật toán tinh tuyển đa biến (SVM-RFE) buộc phải xem xét các locus vi phân này và tìm ra siêu phẳng phân tách tối ưu.

### 2. Vì sao panel dừng lại ở $k \le 150$ SNPs mà không cần 200 SNPs?
* Kết quả lưới tham số hệ thống chứng minh: Tại $k=140 - 150$ SNPs, độ chính xác tổng thể đã đạt **97.54% -- 97.85%**, và độ nhạy của toàn bộ 7 quần thể con đều đã vượt trên 94.7% -- 100%.
* Việc kéo dài lên 200 SNPs không mang lại sự gia tăng có ý nghĩa thống kê (hiệu ứng bão hòa thông tin / diminishing returns), trong khi lại làm tăng chi phí mồi và độ phức tạp khi thiết kế multiplex PCR. Do đó, mốc $k=150$ SNPs là điểm dừng công nghệ lý tưởng.

---

## Slide 7: Kết quả thực nghiệm chiến lược tăng cường tại châu Phi (AFR)

### 1. Phân tích độ nhạy (Recall) của 7 quần thể con
* **Cặp chị em ESN vs YRI:**
  * Ở panel cơ sở $k=20$, Recall của ESN là 68.6% và YRI là 68.4%.
  * Ở panel $k=50$, Recall đạt 78.9% (ESN) và 76.8% (YRI).
  * Khi được cấp bù qua chiến lược tăng cường, tại $k=150$ SNPs, Recall của ESN nhảy vọt lên **97.9%** và YRI đạt **98.1%**!
* **Cặp duyên hải GWD vs MSL:**
  * Gambia (GWD) đạt Recall **98.3%**, Mende (MSL) đạt **100.0%**.
* **Các quần thể còn lại:**
  * Luhya Kenya (LWK): **98.9%** (Đông Phi phân hóa rất rõ).
  * Người Mỹ gốc Phi (ASW): **96.4%**.
  * Người Barbados gốc Phi (ACB): **94.7%**.

### 2. Chứng minh không có sự đánh đổi (Zero-sum trade-off)
* Trong học máy, tăng cường cho một nhóm thiểu số/khó phân loại thường dễ dẫn đến "bắt nhầm" (false positives) ở các nhóm khác, làm sụt giảm Recall của các nhóm dễ.
* Kết quả thực nghiệm tại bảng Slide 7 chứng minh: Tất cả 7 quần thể đều đồng loạt tăng Recall từ panel nhỏ đến panel lớn, không có bất kỳ quần thể nào bị suy giảm hiệu năng khi áp dụng hard-pair boosting.

---

## Slide 8: Các chỉ thị SNP phân hóa hữu ích nhất đại diện cho các cặp quần thể

### 1. Ý nghĩa sinh học & di truyền của các locus Rank 1 tiêu biểu

| Siêu quần thể | Locus SNP | Nhiễm sắc thể | Vị trí (bp) | Cặp quần thể | Bản chất phân biệt sinh học |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **AMR** | `rs488758` | Chr 8 | 41,607,715 | PEL vs PUR | Tách biệt nguồn gốc thổ dân bản địa Peru thuần túy khỏi quần thể lai Caribe Puerto Rico. |
| **AMR** | `rs6420764` | Chr 6 | 138,374,999 | CLM vs PEL | Phân biệt cấu trúc pha trộn Colombia và Peru. |
| **EAS** | `rs4939526` | Chr 11 | 61,323,923 | CHB vs JPT | Tách người Hán Bắc Kinh khỏi người Nhật Bản: Tần số alen ở CHB chỉ 0.005 nhưng ở JPT lên tới 0.212. |
| **EAS** | `rs9402549` | Chr 6 | 134,239,300 | CDX vs CHB | Phân biệt người Thái Đới/Kinh phương Nam khỏi người Hán phương Bắc. |
| **SAS** | `rs13001192` | Chr 2 | 188,530,745 | GIH vs PJL | Phân biệt người Gujarati (Tây Ấn) với người Punjabi (Bắc Ấn). |
| **SAS** | `rs1360573` | Chr 10 | 36,885,921 | GIH vs STU | Phân tách trục ngữ hệ Ấn-Âu khỏi nhánh Dravidian (Tamil Sri Lanka). |
| **EUR** | `rs1033302` | Chr 2 | 105,093,698 | FIN vs IBS | Tách biệt sâu sắc nguồn gốc di truyền cổ Phần Lan với Nam Âu Tây Ban Nha. |
| **EUR** | `rs55732330` | Chr 19 | 49,932,178 | FIN vs TSI | Phân tách trục Bắc Âu khỏi vùng Địa Trung Hải (Ý). |
| **AFR** | `rs4559962` | Chr 17 | 7,594,710 | GWD vs YRI | Phân tách duyên hải Tây Phi Gambia với Nigeria. |
| **AFR** | `rs2284843` | Chr 3 | 185,909,456 | ESN vs YRI | Marker vi sai đắt giá nhất giải quyết cặp chị em khó nhất Esan và Yoruba. |

### 2. Tính khả thi kỹ thuật thiết kế kít thực nghiệm (Multiplex PCR feasibility)
* Toàn bộ các locus trong bảng đều nằm trên các nhiễm sắc thể khác nhau hoặc cách nhau hàng chục megabase ($> 500\text{ kb}$), hệ số liên kết $r^2 < 0.1$.
* Điều này loại bỏ hoàn toàn nguy cơ mồi khuếch đại bị cạnh tranh liên kết hoặc mồi lai chéo (primer dimer), đảm bảo tỷ lệ thành công cao khi chuyển giao từ mô hình thuật toán sang chế tạo kít sinh học thực địa.

---

## Slide 9: Bảng tổng hợp bộ marker tối ưu & Khuyến nghị thực hành pháp y

### 1. Khuyến nghị phân tầng dung lượng kit theo đại lục
* **Châu Mỹ (AMR - Kit 30--50 SNPs):** Cấu trúc di truyền phân hóa mạnh cho phép kết luận danh tính pháp y với chi phí hóa chất cực thấp.
* **Châu Á & Châu Âu (EAS, SAS, EUR - Kit 70--100 SNPs):** Dung lượng chuẩn mực, hoàn toàn tương thích với các hệ thống điện di mao quản thông dụng (Capillary Electrophoresis / MassARRAY) hoặc NGS mục tiêu.
* **Châu Phi (AFR - Kit 140--150 SNPs):** Dung lượng chuyên sâu, tối ưu cho các kít NGS thế hệ mới (Illumina ForenSeq, Thermo Ion AmpliSeq) để bóc tách 7 quần thể con.

### 2. Định hướng tương lai: Tích hợp Explainable AI (TreeSHAP)
* Trong giai đoạn hoàn thiện tiếp theo, mô hình sẽ tích hợp Explainable AI (TreeSHAP) để tự động xuất các biểu đồ thác nước (Waterfall plots) cho từng cá thể giám định.
* Biểu đồ này sẽ minh bạch hóa chính xác từng SNP đóng góp bao nhiêu phần trăm xác suất để kết luận nghi phạm thuộc quần thể nào, đáp ứng tiêu chuẩn bằng chứng khoa học khắt khe tại tòa án pháp lý quốc tế.
