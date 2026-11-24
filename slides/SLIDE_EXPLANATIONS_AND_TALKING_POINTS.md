# Danh mục giải thích chuyên sâu & tài liệu thuyết minh BGA Tầng 2
*(Dành cho diễn giả tra cứu, chuẩn bị bài nói và đối chiếu số liệu)*

Tài liệu này tổng hợp cơ sở lý thuyết, công thức tính toán, đoạn mã nguồn thực thi và các luận điểm giải thích cho từng slide trong bộ trình chiếu [bga_tier2_all_continents_slides.tex](file:///home/geuse/Documents/BGA/slides/bga_tier2_all_continents_slides.tex).

---

## 1. Đoạn mã nguồn Python thực tế tính toán $F_{ST}$ trong nghiên cứu

Các chỉ số $F_{ST}$ (cả giá trị từng locus, giá trị trung bình toàn hệ gen $\bar{F}_{ST}^{\text{genome}}$, và $\bar{F}_{ST}^{\text{top50}}$) được tính toán trực tiếp trong mã nguồn thực nghiệm tại tệp `src/run_afr_harmonized_cartesian.py` (dòng 42 -- 56) và `src/benchmark_all_continents_4algorithms.py`:

```python
# ==============================================================================
# TRÍCH ĐOẠN MÃ NGUỒN THỰC TẾ TÍNH F_ST (src/run_afr_harmonized_cartesian.py)
# ==============================================================================

# 1. Tính tần số alen (f) cho từng phân quần thể trên toàn bộ ~60.000 SNPs đã lọc
freqs = {p: np.mean(X[y == p, :], axis=0) / 2.0 for p in pops}

# 2. Tạo danh sách tất cả các cặp đối kháng song phương (ví dụ AFR có 21 cặp)
pairs = [(pops[i], pops[j]) for i in range(len(pops)) for j in range(i + 1, len(pops))]

pairwise_fst = {}
pairwise_mean_genome = {}
pairwise_top50_mean = {}

for p1, p2 in pairs:
    pair_name = f"{p1}_vs_{p2}"
    f1 = freqs[p1]
    f2 = freqs[p2]
    
    # Tần số alen trung bình giữa 2 quần thể
    p_bar = (f1 + f2) / 2.0
    denom = 4.0 * p_bar * (1.0 - p_bar)
    valid = denom > 1e-5
    
    # Chỉ số F_ST của TỪNG LOCUS (F_ST locus) theo công thức Wright
    fst = np.zeros_like(f1)
    fst[valid] = ((f1[valid] - f2[valid]) ** 2) / denom[valid]
    pairwise_fst[pair_name] = fst

    # A) F_ST TRUNG BÌNH TOÀN HỆ GEN (F_ST toàn hệ gen):
    # Lấy trung bình cộng của F_ST trên toàn bộ các locus hợp lệ (~60.000 SNPs)
    mean_all = np.mean(fst[valid])
    pairwise_mean_genome[pair_name] = mean_all

    # B) TOP 50 F_ST (Trung bình của 50 marker mạnh nhất):
    # Sắp xếp F_ST từ cao xuống thấp và lấy trung bình của 50 giá trị cao nhất
    top50 = np.mean(np.sort(fst)[-50:])
    pairwise_top50_mean[pair_name] = top50
```

### Kết quả tính toán thực nghiệm trên dữ liệu 1000 Genomes (AFR):
* `ESN_vs_YRI`: `mean_all = 0.00280`, `top50 = 0.0572`
* `ACB_vs_YRI`: `mean_all = 0.00385`, `top50 = 0.0564`
* `GWD_vs_MSL`: `mean_all = 0.00439`, `top50 = 0.0618`
* `ACB_vs_ESN`: `mean_all = 0.00439`, `top50 = 0.0633`
* `ACB_vs_ASW`: `mean_all = 0.00463`, `top50 = 0.0675`

---

## 2. Giải thích khoảng cách $500\text{ kb}$ trong Bước 1

* **Định vị đơn vị đo:**
  * $1\text{ kb} = 1.000\text{ cặp base (base pairs - bp)}$.
  * $500\text{ kb} = 500.000\text{ cặp base ADN}$ (nửa triệu bp trên cùng một nhiễm sắc thể).
* **Cơ chế hoạt động khi cắt tỉa liên kết gen (LD Pruning):**
  * Thuật toán sử dụng một cửa sổ trượt (*sliding window*) kích thước $500\text{ kb}$ quét dọc theo từng nhiễm sắc thể.
  * Nếu hai vị trí SNP nằm cách nhau dưới $500\text{ kb}$ (khoảng cách vật lý $< 500.000\text{ bp}$) **và** có hệ số tương quan liên kết $r^2 \ge 0.1$, thuật toán chỉ giữ lại 1 SNP đại diện và loại bỏ SNP còn lại.
* **Ý nghĩa khoa học:**
  1. *Về mặt di truyền học:* Khoảng cách đủ xa ($> 500\text{ kb}$) đảm bảo tần suất tái tổ hợp (recombination rate) đủ lớn để hai marker phân ly độc lập khi giảm phân, không bị dính chùm thành một khối haplotype mang thông tin trùng lặp.
  2. *Về mặt sinh học phân tử (Multiplex PCR / NGS):* Khi thiết kế các đoạn mồi PCR (primers) trong cùng một phản ứng đa mồi, nếu hai vị trí quá gần nhau (vài trăm bp đến vài chục kb), các đoạn mồi sẽ cạnh tranh hóa chất hoặc bắt chéo vật lý. Khoảng cách an toàn $> 500\text{ kb}$ giúp phòng thí nghiệm dễ dàng thiết kế bộ mồi multiplex khuếch đại đồng thời mà không bị can nhiễu.

---

## 3. Nội dung thuyết minh chi tiết theo từng slide (Bộ 9 slide chuẩn)

### Slide 1: Quy trình chuẩn hóa Tầng 2 & Khảo sát quy mô kho ứng viên $M_{\text{pair}}$
* **Bước 1 (Lọc sinh học):** Lọc $MAF \ge 0.05$ (bỏ đột biến hiếm tránh quá khớp), Call rate $> 99\%$ (bỏ locus khuyết dữ liệu), $p_{\text{HWE}} > 10^{-5}$ (loại bỏ lỗi kỹ thuật giải trình tự), và LD pruning ($r^2 < 0.1$, khoảng cách $> 500\text{ kb}$) $\to$ thu được tập biến dị sạch gồm ~60.000 -- 66.000 SNPs độc lập.
* **Bước 2 (Lọc cặp thô $M_{\text{pair}}$):** Với mỗi cặp đối kháng, tính $F_{ST}^{\text{locus}}$ và lấy top $M_{\text{pair}} \in [20, 30, 40, 50]$ SNPs gom vào kho ứng viên.
* **Bước 3 (Chọn lọc đặc trưng):** Rút gọn từ kho ứng viên xuống panel mục tiêu $k \in [20, 100]$ SNPs bằng 4 thuật toán chuẩn hóa: SVM-RFE, L1-Lasso, mRMR, Rosenberg's $I_n$.
* **Quy mô kho ứng viên:** Khảo sát cùng dải $[20, 50]$ cho thấy AMR cần kho nhỏ nhất (136 -- 222 SNPs do chỉ có 6 cặp); trong khi AFR có 21 cặp nên kho phình to đến 332 -- 816 SNPs, đòi hỏi kỹ thuật tăng cường mục tiêu ở panel lớn.

### Slide 2: Hiệu năng 4 thuật toán chọn lọc đặc trưng theo panel $k$ (AMR, EUR, SAS, EAS)
* **Bố cục 4 đại lục:** Cung cấp kết quả trực quan trên 4 đại lục theo các mức $k$ từ 20 đến 100 SNPs kèm giá trị $M_{\text{pair}}^*$ tối ưu thực nghiệm.
* **Thứ bậc hiệu năng nhất quán:** $\text{SVM-RFE} > \text{L1-Lasso} > \text{mRMR} > \text{Rosenberg's } I_n$.
  * SVM-RFE đạt hiệu năng cao nhất nhờ tối ưu trực tiếp khoảng cách lề phân tách (margin) đa biến, rất phù hợp với bản chất trôi dạt di truyền cộng gộp tuyến tính của các phân quần thể cùng châu lục.

### Slide 3: Điểm ngưỡng tối thiểu $k^*$ đạt chuẩn pháp y $\ge 90\%$ trên các đại lục
* **Thứ tự độ khó phân hóa:**
  $$\mathbf{AMR \, (k^*=30) \;<\; EAS \, (k^*=70) \;<\; SAS \, (k^*=75) \;<\; EUR \, (k^*=80) \;<\; AFR \, (k^*=90)}$$
* Quần thể Châu Mỹ (AMR) đạt chuẩn nhanh nhất chỉ với $k=30$ SNPs (đạt 90.50% và chạm đỉnh 99.71% tại $k=100$).
* Các quần thể cựu lục địa (Đông Á, Nam Á, Châu Âu, Châu Phi) đòi hỏi số lượng marker lớn hơn do thời gian phân tách dài và mức độ tương đồng di truyền nội bộ cao hơn.

### Slide 4: Thách thức di truyền học đặc thù tại châu Phi (AFR)
* **Độ phức tạp di truyền:** Là châu lục có độ đa dạng di truyền lớn nhất thế giới, kích thước khối liên kết LD ngắn nhất. Với 7 phân quần thể tạo ra 21 cặp đối kháng.
* **5 cặp khó nhất có $\bar{F}_{ST}^{\text{genome}} < 0.005$:**
  1. `ESN vs YRI`: $\bar{F}_{ST}^{\text{genome}} = 0.00280$ (cặp khó nhất thế giới, cận kề địa lý miền Nam Nigeria).
  2. `ACB vs YRI`: $\bar{F}_{ST}^{\text{genome}} = 0.00385$
  3. `GWD vs MSL`: $\bar{F}_{ST}^{\text{genome}} = 0.00439$ (cùng dải duyên hải Tây Phi).
  4. `ACB vs ESN`: $\bar{F}_{ST}^{\text{genome}} = 0.00439$
  5. `ACB vs ASW`: $\bar{F}_{ST}^{\text{genome}} = 0.00463$
* **Hạn chế của kho đồng đều:** Khi cấp số lượng marker như nhau ($M_{\text{base}}=20$), mô hình bị chi phối bởi các cặp dễ (như LWK ở Đông Phi có $\bar{F}_{ST}^{\text{genome}} > 0.015$), bỏ quên cặp ESN vs YRI khiến độ nhạy phân biệt cặp này chỉ đạt ~73% ở panel nhỏ.

### Slide 5: Chiến lược tăng cường cho cặp khó (Hard-Pair Boosting) tại châu Phi
* **Quy trình 3 bước:**
  * Bước 1: Dùng $\bar{F}_{ST}^{\text{genome}}$ nhận diện 5 cặp khó nhất ($< 0.005$).
  * Bước 2: Cấp bù bất đối xứng: 16 cặp thường lấy $M_{\text{base}}$ SNPs; 5 cặp khó nhân hệ số $\lambda \in [1..4] \implies M_{\text{hard}} = \lambda \times M_{\text{base}}$.
  * Bước 3: Dùng SVM-RFE chọn lọc panel $k \in [20, 150]$ SNPs từ kho tăng cường.
* **Mục tiêu:** Tăng mật độ marker đặc thù cho các cặp khó mà vẫn duy trì độ chính xác cao cho các nhóm còn lại.

### Slide 6: So sánh trực tiếp cấu hình tốt nhất giữa kho đồng đều & tăng cường (AFR)
* So sánh công bằng giữa cấu hình tốt nhất của Kho đồng đều ($M_b \in [20..50], \lambda=1$) và cấu hình tốt nhất của Tăng cường ($\lambda \ge 2$) tại từng mức $k$:
  * $k=75$: Đồng đều (85.12%) vs Tăng cường (85.90%, +0.78%)
  * $k=100$: Đồng đều (90.64%) vs Tăng cường (91.56%, +0.92%, Recall ESN đạt 97.0% so với 92.9%)
  * $k=120$: Đồng đều (94.32%) vs Tăng cường (95.40%, +1.08%)
  * $k=140$: Đồng đều (96.32%) vs Tăng cường (97.54%, +1.22%)
  * $k=150$: Đồng đều (97.70%) vs Tăng cường (97.85%, +0.15%, Macro F1 đạt 0.9783, cân bằng vượt trội ở ASW 96.4% và ACB 94.7%).

### Slide 7: Phân tích kết quả chiến lược tăng cường AFR
* Khung nội dung màu xanh (NavyBlue) phân tích:
  * Hiệu năng cao hơn ổn định trên mọi quy mô panel.
  * Tăng vọt độ nhạy cho cặp khó nhất ESN vs YRI.
  * Đạt điểm dừng thực tế tại $k=150$ SNPs (độ chính xác đạt gần 98%, không cần thiết phải tăng lên 200 SNPs để tiết kiệm chi phí).

### Slide 8: Các chỉ thị SNP phân hóa hữu ích nhất bóc tách các cặp quần thể con
* Liệt kê các locus SNP tiêu biểu có giá trị $\text{Max } F_{ST}^{\text{locus}}$ cao nhất cho từng siêu quần thể:
  * AMR: `rs488758` (Chr 8, Max $F_{ST}^{\text{locus}}=0.3137$, tách PEL khỏi PUR).
  * EAS: `rs4939526` (Chr 11, Max $F_{ST}^{\text{locus}}=0.1167$, tách CHB khỏi JPT).
  * SAS: `rs13001192` (Chr 2, Max $F_{ST}^{\text{locus}}=0.1451$, tách GIH khỏi PJL).
  * EUR: `rs1033302` (Chr 2, Max $F_{ST}^{\text{locus}}=0.1644$, tách FIN khỏi IBS).
  * AFR: `rs4559962` (Chr 17, Max $F_{ST}^{\text{locus}}=0.1362$, tách GWD khỏi YRI) và `rs2284843` (Chr 3, Max $F_{ST}^{\text{locus}}=0.0955$, tách ESN khỏi YRI).

### Slide 9: Khuyến nghị thực hành & định hướng phát triển
* **Bảng tổng hợp khuyến nghị:**
  * AMR: 30 -- 50 SNPs (90.50% -- 96.55%)
  * EAS: 70 -- 100 SNPs (91.87% -- 96.82%)
  * SAS: 75 -- 100 SNPs (91.12% -- 95.87%)
  * EUR: 80 -- 100 SNPs (91.44% -- 93.64%)
  * AFR: 140 -- 150 SNPs (97.54% -- 97.85%)
  * Master Panel: 500 SNPs độc lập toàn cầu.
* **Định hướng: Tích hợp Explainable AI (TreeSHAP):**
  * *Vị trí trong quy trình:* Đặt ở bước giải trình hậu phân loại (post-hoc interpretation layer), ngay sau khi mô hình Tầng 2 dự đoán xong nhãn quần thể. Không làm thay đổi mô hình phân loại đã huấn luyện.
  * *Giải trình từng mẫu (Waterfall plot):* Đo lường định lượng giá trị SHAP của từng alen, giải thích rõ locus nào kéo xác suất về phía phân quần thể dự đoán.
  * *Tầm quan trọng toàn cục (Beeswarm plot):* Xếp hạng mức độ đóng góp của từng marker trên toàn bộ quần thể, giúp minh bạch hóa cơ chế ra quyết định của mô hình.
  * *Tài liệu tra cứu chuyên sâu & Hình ảnh trực quan:* Xem chi tiết tại [EXPLAINABLE_AI_TREESHAP_GUIDE.md](file:///home/geuse/Documents/BGA/slides/EXPLAINABLE_AI_TREESHAP_GUIDE.md).
