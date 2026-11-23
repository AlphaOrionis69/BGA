# Danh mục các giải thích chuyên sâu & tài liệu thuyết minh BGA Tầng 2
*(Dành cho diễn giả tra cứu, chuẩn bị bài nói và lựa chọn nội dung đưa vào slide)*

Tài liệu này tổng hợp toàn bộ cơ sở lý thuyết, công thức toán học, bản chất sinh học - di truyền quần thể và các luận điểm biện hộ chuyên sâu cho từng slide trong bộ trình chiếu [bga_tier2_all_continents_slides.tex](file:///home/geuse/Documents/BGA/slides/bga_tier2_all_continents_slides.tex). Bạn có thể lựa chọn các ý phù hợp để thuyết trình hoặc chọn lọc đưa thêm vào slide nếu cần.

---

## Slide 1: Quy trình chuẩn hóa Tầng 2 & Khảo sát quy mô kho ứng viên $M_{\text{pair}}$

### 1. Ý nghĩa khoa học của Quy trình 3 bước chuẩn hóa toàn hệ gen
* **Bước 1 (Lọc sinh học khắt khe):**
  * *Lọc MAF $\ge 0.05$ (Minor Allele Frequency):* Loại bỏ các biến thể cực hiếm (rare variants / singletons), chỉ giữ lại các biến thể phổ biến trong quần thể. Các alen hiếm chỉ xuất hiện ở một vài cá thể ngẫu nhiên, không đại diện cho tần số alen chung của cả quần thể, dễ gây hiện tượng quá khớp (overfitting) mô hình phân loại.
  * *Lọc Call rate $> 99\%$ và HWE $> 10^{-5}$ (Hardy-Weinberg Equilibrium):* Loại bỏ lỗi đọc máy (genotyping artifacts) và các locus bị sai lệch nghiêm trọng do đột biến nhân tạo hoặc kỹ thuật giải trình tự.
  * *Cắt tỉa liên kết gen (LD Pruning $r^2 < 0.1$, khoảng cách vật lý $> 500\text{ kb}$):* Thu được tập ~60.000 -- 66.000 unlinked SNPs độc lập di truyền trên toàn hệ gen. Đảm bảo các chỉ thị được chọn không bị "dính chùm" thông tin do thừa kế liên kết trên cùng một nhánh nhiễm sắc thể, đồng thời loại bỏ hiện tượng mồi bắt chéo (primer cross-hybridization) khi thiết kế kit đa mồi (multiplex PCR).
* **Bước 2 (Lọc cặp thô $M_{\text{pair}}$):**
  * Với mỗi cặp đối kháng song phương $\binom{K}{2}$, tính $F_{ST}$ toàn hệ gen và trích top $M_{\text{pair}}$ SNPs gom hợp thành kho ứng viên (Candidate Pool) theo dải đồng nhất $[20, 30, 40, 50]$.
* **Bước 3 (Giảm chiều tinh tuyển):**
  * Đồng bộ với Tầng 1 bằng 4 thuật toán chuẩn hóa: SVM-RFE, L1-Lasso, mRMR, và Rosenberg's $I_n$ để tinh tuyển xuống panel $k \in [20, 100]$ SNPs.

### 2. Vì sao khảo sát cùng một dải $M_{\text{pair}} \in [20, 30, 40, 50]$ cho cả 5 siêu quần thể?
* **Tính nhất quán phương pháp luận:** 
  * Loại bỏ tính chủ quan khi chọn tham số. Nếu mỗi lục địa thử nghiệm một dải khác nhau, hội đồng sẽ đặt câu hỏi về tính thiên vị dữ liệu (cherry-picking).
  * Việc áp dụng cùng một lưới tích Descartes cho phép so sánh khách quan xem độ phức tạp di truyền ảnh hưởng thế nào đến dung lượng kho ứng viên.
* **Hiện tượng phình to kho ứng viên theo số cặp $\binom{K}{2}$:**
  * AMR có 4 quần thể $\implies \binom{4}{2} = 6\text{ cặp} \implies$ kho đạt $136 \to 222$ SNPs.
  * EUR, SAS, EAS có 5 quần thể $\implies \binom{5}{2} = 10\text{ cặp} \implies$ kho đạt $180 \to 380$ SNPs.
  * AFR có 7 quần thể $\implies \binom{7}{2} = 21\text{ cặp} \implies$ kho đạt $332 \to 816$ SNPs.
  * *Hệ quả:* AFR có kho ứng viên lớn nhất do số cặp đối kháng gấp đôi các lục địa khác, dẫn đến nguy cơ quá tải nhiễu nếu dùng kho đồng đều lớn ($M_{\text{base}}=50 \implies 816\text{ SNPs} > N=652\text{ mẫu}$).

---

## Slide 2 & 3: Hiệu năng 4 thuật toán chọn lọc đặc trưng theo panel $k$ (AMR, EUR, SAS, EAS)

### 1. Tuyển chọn $M_{\text{pair}}^*$ tối ưu cho từng $k$ thay vì cố định một mức duy nhất
* Thay vì cố định một giá trị $M_{\text{pair}}$ chủ quan cho từng lục địa, bảng số liệu trình bày cấu hình $M_{\text{pair}}^*$ tối ưu thực nghiệm cho từng mức kích thước panel $k$ (được khai phá tự động từ toàn bộ không gian ma trận thực nghiệm):
  * Tại $k$ nhỏ ($20 - 40$ SNPs), $M_{\text{pair}}^* = 20 - 30$ giúp tập trung tín hiệu sắc nét nhất, tránh đưa vào các marker nhiễu bậc thấp.
  * Tại $k$ lớn ($75 - 100$ SNPs), $M_{\text{pair}}^* = 40 - 50$ mở rộng không gian ứng viên, cung cấp đủ số lượng marker vi sai cho các cặp quần thể có độ trôi dạt nhỏ.

### 2. Trật tự thứ bậc bất biến: $\mathbf{SVM\text{-}RFE > L1\text{-}Lasso > mRMR > Rosenberg\text{'s } I_n}$
Trên toàn bộ các lục địa và ở mọi mức $k$, thứ bậc hiệu năng của 4 thuật toán tuân theo một quy luật duy nhất:

| Thứ hạng | Thuật toán | Loại mô hình | Hiệu năng tại $k=100$ | Cơ chế toán học tạo nên sự vượt trội |
| :---: | :--- | :--- | :---: | :--- |
| **#1** | **SVM-RFE** | Wrapper | **92.8% -- 99.7%** | Tối ưu hóa trực tiếp khoảng cách biên phân tách (margin) đa biến; loại bỏ đệ quy các chiều thừa. |
| **#2** | **L1-Lasso** | Embedded | **86.9% -- 97.7%** | Phạt chuẩn $L_1$ co các hệ số trọng số không quan trọng về đúng 0, giữ lại tập đặc trưng thưa tối ưu. |
| **#3** | **mRMR** | Filter đa biến | **79.9% -- 92.5%** | Tối đa thông tin tương hỗ $MI$ và trừ trùng lặp Pearson, nhưng không tối ưu trực tiếp hàm mất mát phân loại. |
| **#4** | **Rosenberg's $I_n$** | Filter đơn biến | **62.6% -- 72.1%** | Đánh giá từng locus độc lập; hoàn toàn không nắm bắt được tương tác phối hợp giữa các locus. |

### 3. Bản chất di truyền Tầng 2: Trôi dạt di truyền cộng gộp tuyến tính (Additive Genetic Drift)
* Sự phân hóa giữa các quần thể con trong cùng một đại lục xảy ra trong thời gian tiến hóa gần (vài ngàn đến vài chục ngàn năm). Độ sai biệt tần số alen $\Delta p$ ở từng locus là rất nhỏ.
* Việc phân định một cá thể thuộc phân nhóm nào đòi hỏi sự **cộng gộp đồng thời của hàng chục biến thiên tần số alen nhỏ** trên không gian vector đa chiều:
  $$\mathbf{w}^T \mathbf{x} + b = \sum_{j=1}^k w_j x_j + b$$
* Siêu phẳng của Linear SVM khớp hoàn hảo với bản chất cộng gộp trôi dạt di truyền này, giúp SVM-RFE tìm ra tổ hợp locus tương hỗ lẫn nhau (complementary features), áp đảo các phương pháp lọc đơn biến $I_n$ hay thống kê mRMR.

---

## Slide 4: Điểm ngưỡng tối thiểu $k^*$ đạt chuẩn pháp y $\ge 90\%$ trên các đại lục

### 1. Bảng ngưỡng $k^*$ và thứ bậc phân hóa toàn cầu
* Bảng ngưỡng xác định chính xác quy mô panel tối thiểu cần thiết để từng lục địa vượt qua mốc chuẩn pháp y quốc tế ($\ge 90\%$):
  * **AMR:** $k^* = 30$ SNPs (Độ chính xác 90.50\%)
  * **EAS:** $k^* = 70$ SNPs (Độ chính xác 91.87\%)
  * **SAS:** $k^* = 75$ SNPs (Độ chính xác 91.12\%)
  * **EUR:** $k^* = 80$ SNPs (Độ chính xác 91.44\%)
  * **AFR:** $k^* = 90$ SNPs (Độ chính xác 91.26\%)
* Thứ bậc phân hóa:
  $$\mathbf{AMR \, (k^*=30) \;<\; EAS \, (k^*=70) \;<\; SAS \, (k^*=75) \;<\; EUR \, (k^*=80) \;<\; AFR \, (k^*=90)}$$

---

## Slide 5: Cơ chế nhân khẩu học & di truyền quần thể giải thích ngưỡng $k^*$

### 1. Bố cục ngăn xếp khối (Box Stack) làm rõ 2 nhóm tiến hóa
* **Nhóm phân hóa nhanh: Châu Mỹ, Đông Á & Nam Á ($k^* = 30 - 75$ SNPs):**
  * *Châu Mỹ (AMR - $k^*=30$ SNPs):* Cần ít marker nhất nhờ cấu trúc pha trộn ba dòng máu (Tri-hybrid Admixture: Bản địa Native American + Châu Âu + Châu Phi) trong vòng 500 năm qua. Độ lệch tần số alen giữa các nhóm con (PEL vs PUR $F_{ST}=0.3137$) là rất lớn, nên chỉ cần $k=30$ SNPs là đạt 90.5%, chạm 99.7% ở $k=100$.
  * *Đông Á (EAS - $k^*=70$ SNPs) & Nam Á (SAS - $k^*=75$ SNPs):* Tồn tại ranh giới địa lý tự nhiên rõ rệt phân chia các nhóm (Hán Bắc CHB vs Hán Nam CDX/CHS, Nhật Bản JPT và Kinh Việt Nam KHV; Gujarati Ấn-Âu vs Tamil Dravidian ITU/STU). Panel 70--75 SNPs đạt $\ge 91\%$, lý tưởng cho các xét nghiệm CE/PCR.
* **Nhóm phân hóa phức tạp: Châu Âu & Châu Phi ($k^* = 80 - 90$ SNPs):**
  * *Châu Âu (EUR - $k^*=80$ SNPs):* Lịch sử di cư, hôn nhân cận huyết và luân chuyển dòng gen tự do giữa các quốc gia Tây Bắc Âu (Anh CEU/GBR, Pháp, Tây Ban Nha IBS) diễn ra liên tục qua hàng nghìn năm khiến sai biệt di truyền nội bộ Tây Âu rất mỏng ($F_{ST} < 0.01$). Riêng Phần Lan (FIN) tách biệt sớm do hiệu ứng thắt cổ chai di truyền (bottleneck).
  * *Châu Phi (AFR - $k^*=90 - 100$ SNPs):* Là nôi nguồn gốc loài người, mang độ đa dạng alen lớn nhất và khối LD ngắn nhất hành tinh. Có 21 cặp đối kháng; các cặp láng giềng cận kề (như Esan và Yoruba tại Nam Nigeria) có $F_{ST} = 0.0028$, đòi hỏi panel lớn hơn và chiến lược tăng cường mục tiêu.

---

## Slide 6: Thách thức di truyền học đặc thù tại châu Phi (AFR)

### 1. Bản chất lịch sử & di truyền của 5 cặp đối kháng cực khó ($F_{ST} < 0.005$)
1. **ESN vs YRI ($\bar{F}_{ST} = 0.00280$):** Cận kề Nam Nigeria, cùng ngữ hệ Niger-Congo, phân tách chưa đầy vài nghìn năm và liên tục có dòng gen giao thoa qua lại. Cặp đối kháng khó nhất toàn cầu trong 1000 Genomes.
2. **ACB vs YRI ($\bar{F}_{ST} = 0.00385$):** Người gốc Phi tại Barbados (ACB) có nguồn gốc tổ tiên chủ yếu từ các nô lệ bị bắt tại Vịnh Benin (Bight of Benin - quê hương người Yoruba).
3. **GWD vs MSL ($\bar{F}_{ST} = 0.00439$):** Cùng thuộc dải văn hóa duyên hải Thượng Guinea (Upper Guinea Coast) ở Tây Phi.
4. **ACB vs ESN ($\bar{F}_{ST} = 0.00439$):** Dòng máu tổ tiên Tây Phi chung giữa nhóm nô lệ hải ngoại và người Esan Nigeria.
5. **ACB vs ASW ($\bar{F}_{ST} = 0.00463$):** Đều là quần thể người Mỹ gốc Phi hải ngoại mang cấu trúc pha trộn (75--85% gốc Phi + 15--25% gốc Châu Âu).

### 2. Vì sao kho đồng đều cào bằng ($M_{\text{base}}=20$) bị điểm mù?
* Trong kho đồng đều, 21 cặp đối kháng đều nhận số lượng ứng viên ngang nhau.
* Các cặp phân hóa mạnh (như LWK Đông Phi so với Tây Phi, $F_{ST} \approx 0.015 - 0.020$) có tín hiệu rất mạnh, chiếm lĩnh các vị trí ưu tiên của mô hình.
* Các locus phân biệt ESN vs YRI có tín hiệu yếu hơn, dễ bị mô hình gạt bỏ xem là nhiễu ngẫu nhiên, khiến độ nhạy ESN--YRI chỉ đạt ~68% -- 75% ở các panel nhỏ.

---

## Slide 7: Chiến lược tăng cường cho cặp khó (Hard-Pair Boosting) tại châu Phi

### 1. Cơ sở lý thuyết của kỹ thuật cấp bù bất đối xứng
* **Nguyên lý:** Thay vì đối xử cào bằng 21 cặp, ta áp dụng cơ chế cấp bù thông tin có trọng số:
  $$M_{\text{pair}} = \begin{cases} M_{\text{base}}, & \text{với 16 cặp thường} \\ \lambda \times M_{\text{base}}, & \text{với 5 cặp khó nhất } (F_{ST} < 0.005) \end{cases}$$
* **Hệ số tăng cường $\lambda \in [1, 2, 3, 4]$:** Bơm thêm gấp 2 đến 4 lần số lượng locus ứng viên cho 5 cặp khó vào kho chung.
* **Cơ chế hoạt động:** Bằng cách tăng mật độ ứng viên đặc hiệu cho ranh giới Esan--Yoruba và duyên hải Tây Phi, các thuật toán tinh tuyển đa biến (SVM-RFE) buộc phải xem xét các locus vi phân này và tìm ra siêu phẳng phân tách tối ưu.

### 2. Vì sao panel dừng lại ở $k \le 150$ SNPs mà không cần 200 SNPs?
* Kết quả lưới tham số hệ thống chứng minh: Tại $k=140 - 150$ SNPs, độ chính xác tổng thể đã đạt **97.54% -- 97.85%**, và độ nhạy của toàn bộ 7 quần thể con đều đã vượt trên 94.7% -- 100%.
* Việc kéo dài lên 200 SNPs không mang lại sự gia tăng có ý nghĩa thống kê (hiệu ứng bão hòa thông tin / diminishing returns), trong khi lại làm tăng chi phí mồi và độ phức tạp khi thiết kế multiplex PCR.

---

## Slide 8: So sánh trực tiếp hiệu quả chiến lược tăng cường tại châu Phi (AFR)

### 1. Luận điểm then chốt: Dưới cùng một quy mô panel $k$, Tăng cường vượt trội Kho đồng đều
* Để chứng minh tính ưu việt của chiến lược tăng cường, bảng số liệu so sánh trực tiếp **Kho đồng đều** vs **Tăng cường** tại các mức $k$ hoàn toàn giống nhau:
  * **Tại $k = 75$ SNPs:** Tăng cường nâng Accuracy từ 85.12% lên **85.90%**, đưa Recall YRI từ 84.3% lên **87.9%** (+3.6%).
  * **Tại $k = 100$ SNPs:** Tăng cường nâng Accuracy từ 89.41% lên **91.56%** (+2.15%), đưa Recall ESN từ 89.8% lên **97.0%** (+7.2%).
  * **Tại $k = 120$ SNPs:** Tăng cường nâng Accuracy từ 94.32% lên **95.40%** (+1.08%), Recall YRI đạt **97.3%** (+2.7%).
  * **Tại $k = 140$ SNPs:** Tăng cường nâng Accuracy từ 96.01% lên **97.54%** (+1.53%), Recall YRI chạm **99.0%**.
  * **Tại $k = 150$ SNPs:** Tăng cường nâng Accuracy từ 95.40% lên **97.85%** (+2.46%), Macro F1 đạt **0.9783**, đưa cả ESN (**97.9%**) và YRI (**98.1%**) lên mức gần như hoàn hảo.
* *Kết luận khoa học:* Hiệu năng nhảy vọt của mô hình không đơn thuần là do tăng số lượng marker ($k$), mà bản chất là do **chất lượng của các locus cấp bù có mục tiêu** đã tái cấu trúc lại không gian phân loại, giải quyết triệt để ranh giới mờ giữa các quần thể láng giềng.

### 2. Chứng minh không có sự đánh đổi (Zero-sum trade-off)
* Toàn bộ 7 quần thể đều đạt độ nhạy trên 94.7% -- 100% tại $k=150$ (MSL đạt 100.0%, LWK đạt 98.9%, GWD đạt 98.3%).
* Cấp bù cho 5 cặp khó không gây suy giảm hay "bắt nhầm" ở các quần thể còn lại.

---

## Slide 9: Các chỉ thị SNP phân hóa hữu ích nhất đại diện cho các cặp quần thể

### 1. Ý nghĩa sinh học & di truyền của các locus Rank 1 tiêu biểu
* **AMR (`rs488758`, Chr 8):** Max $F_{ST}=0.3137$, phân tách người bản địa Peru PEL khỏi quần thể lai Puerto Rico PUR.
* **EAS (`rs4939526`, Chr 11):** Max $F_{ST}=0.1167$, phân tách người Hán Bắc Kinh CHB ($f=0.005$) khỏi Nhật Bản JPT ($f=0.212$).
* **SAS (`rs13001192`, Chr 2):** Max $F_{ST}=0.1451$, phân tách người Gujarati GIH khỏi Punjabi PJL.
* **EUR (`rs1033302`, Chr 2):** Max $F_{ST}=0.1644$, phản ánh nguồn gốc di truyền biệt lập cổ Phần Lan FIN so với Nam Âu Tây Ban Nha IBS.
* **AFR (`rs2284843`, Chr 3):** Max $F_{ST}=0.0955$, chỉ thị tăng cường giải quyết cặp chị em khó nhất Nigeria ESN vs YRI.

---

## Slide 10: Bảng tổng hợp bộ marker tối ưu & Khuyến nghị thực hành pháp y

### 1. Khuyến nghị phân tầng dung lượng kit theo đại lục
* **Châu Mỹ (AMR - Kit 30--50 SNPs):** Cấu trúc di truyền phân hóa mạnh cho phép kết luận danh tính pháp y với chi phí hóa chất cực thấp.
* **Châu Á & Châu Âu (EAS, SAS, EUR - Kit 70--100 SNPs):** Dung lượng chuẩn mực, hoàn toàn tương thích với các hệ thống điện di mao quản thông dụng (Capillary Electrophoresis / MassARRAY) hoặc NGS mục tiêu.
* **Châu Phi (AFR - Kit 140--150 SNPs):** Dung lượng chuyên sâu, tối ưu cho các kít NGS thế hệ mới (Illumina ForenSeq, Thermo Ion AmpliSeq) để bóc tách 7 quần thể con.

### 2. Định hướng tương lai: Tích hợp Explainable AI (TreeSHAP)
* Trong giai đoạn hoàn thiện tiếp theo (Phase 3/tương lai), mô hình sẽ tích hợp Explainable AI (TreeSHAP) để tự động xuất các biểu đồ thác nước (Waterfall plots) cho từng cá thể giám định, giải trình xác suất đóng góp của từng marker tại tòa án pháp lý quốc tế.
