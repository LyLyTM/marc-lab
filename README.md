# marc-lab

Mô phỏng cơ chế nén năng lượng sai số dự đoán gradient (residual /
innovation energy) bằng cấu trúc hàng+cột, cảm hứng từ *Marc:
Preserving Adaptive Updates with Limited Optimizer State*
([arXiv:2612.20521](https://arxiv.org/abs/2612.20521), nộp 13/12/2026).
Bài báo: giữ momentum đầy đủ (dense), chỉ nén phần năng lượng của sai
số dự đoán gradient; state cho ma trận tham số m×n còn mn+m+n scalar
thay vì 2mn của Adam. Sai số xấp xỉ bậc đầu do eigenvalue bị bỏ đầu
tiên chi phối (cận minimax khớp); nén residual giảm 15,3% sai số update
tương đối so với nén scale trực tiếp trên 72 cặp matrix–checkpoint;
trên Pythia-1B giảm 22,0% peak GPU memory (17,10 → 13,34 GiB),
perplexity 16,447 so với 16,441 của AdamW.

Đây là mô hình đồ chơi (numpy, không model thật), không tái lập số
liệu huấn luyện của bài báo. Ba lớp: (1) tĩnh — v = μ² + s với μ là
phần dự đoán được (momentum biết chính xác), s là năng lượng
innovation; nén trực tiếp xấp xỉ cả v bằng tái cấu trúc hàng+cột
r_i·c_j/mean, Marc chỉ xấp xỉ s rồi cộng μ² nguyên vẹn; trường
log-scale gồm thành phần hàng+cột + nhiễu mức phần tử (entry_share).
(2) phổ — trong miền log, nén hàng+cột là phép chiếu lên không gian
con m+n−1 chiều. (3) động — Adam / Marc / nén trực tiếp / SGD-momentum
trên quadratic dị thể 48×48 (độ cong và nhiễu gradient log-normal
theo từng phần tử), gồm cả cú permute thang nhiễu giữa chừng (drift).
Baseline "direct" giữ momentum dense như Marc để cô lập đúng biến
đang xét, không phải Adafactor đầy đủ.

## Phát hiện chính

- **Lợi ích của Marc là hàm của độ dự đoán được ρ, không phải hằng
  số.** ρ = phần E[v] do μ² chiếm. Sai số tương đối của v
  (entry_share=0,5): ρ=0,2 → direct 0,651, Marc 0,628 (chỉ hơn 3,6%);
  ρ=0,5 → 0,591 / 0,435 (26%); ρ=0,8 → 0,549 / 0,161 (71%);
  ρ=0,95 → 0,554 / 0,037 (93%). Nén trực tiếp gần như không cải thiện
  theo ρ vì μ² dị thể cũng bị hàng+cột làm phẳng; Marc chuyển toàn bộ
  phần dị thể đã biết ra khỏi đối tượng bị nén. Hệ quả: con số 15,3%
  của bài báo ngầm nói ρ hiệu dụng trong checkpoint thật ở vùng
  thấp–trung, hoặc μ ước lượng từ momentum EMA kém chính xác hơn giả
  định "biết μ" ở đây.
- **Sai số update tha thứ hơn sai số v.** Ở ρ=0,2, gain trên v chỉ
  3,6% nhưng gain trên |update| ∝ μ/√v là 19% (0,316 → 0,256); ở
  ρ=0,8 là 0,287 → 0,116. Căn bậc hai nén sai số tương đối khoảng
  một nửa, nên đánh giá optimizer nén bằng sai số v sẽ bi quan hơn
  thực tế vận hành.
- **Phần tử-level của innovation không giết được Marc khi ρ cao.**
  ρ=0,8, entry_share 0 → 0,9: sai số Marc 0,000 → 0,199, gain vẫn
  64% vì phần bị nén chỉ còn 20% năng lượng. Ngược lại entry_share=0
  cho sai số 0 đúng nghĩa đen (s rank-1 nhân tính) — trường hợp biên
  này là giả định mạnh nhất của mọi phương pháp hàng+cột.
- **Nhiễu mẫu hữu hạn gần như vô hình sau khi gộp hàng+cột.** Nhân
  đối tượng nén với χ²_T/T (T = cửa sổ EMA hiệu dụng): T=10 vẫn chỉ
  đưa sai số Marc 0,119 → 0,122 và gain giữ ~78%. Trung bình theo
  hàng/cột trên 64 phần tử tự nó là bộ khử nhiễu; nút thắt là cấu
  trúc entry-level thật, không phải nhiễu ước lượng EMA — ít nhất ở
  bề rộng ma trận này. Ma trận hẹp (embedding thưa, adapter hạng
  thấp) sẽ khác.
- **Hàng+cột chỉ tốt khi phổ log-scale căn chỉnh với không gian con
  hàng+cột.** Ma trận 16×16, không gian con 31/256 chiều: phổ
  λ_k ∝ k^-1 căn chỉnh bắt 65,8% phương sai, xoay ngẫu nhiên chỉ bắt
  12,0% ≈ k/d = 12,1% bất kể độ dốc phổ; phổ phẳng thì căn chỉnh
  cũng chỉ 12,1%. Sai số chiếu E‖x−Px‖²/amp² = 0,346 khớp khối lượng
  đuôi phổ 0,342. Đây là mặt trái của cận minimax: eigenvalue bị bỏ
  đầu tiên nhỏ chỉ khi năng lượng thật sự nằm trong hướng hàng+cột.
- **Động lực học: Adam < Marc < direct ở mọi cấu hình đã thử.**
  Loss cuối (600 bước, trung bình 8 seed): Adam 0,00232, Marc
  0,00271, direct 0,00360, SGD-momentum 0,00338 — nén trực tiếp thua
  cả không thích ứng. Tỉ lệ Marc/Adam 1,17–1,47 theo learning rate
  (tệ nhất ở lr nhỏ 0,01, nơi Adam khai thác được thang chính xác
  lâu hơn), direct/Adam 1,43–1,65. β2 0,9 → 0,999 cải thiện cả ba
  đơn điệu trong 600 bước này.
- **Drift thang nhiễu: Marc bền nhất trong nhóm thích ứng.** Permute
  hàng/cột của σ ở bước 300: loss tăng ×1,32 (Adam), ×1,20 (Marc),
  ×1,29 (direct), ×1,16 (SGD). State hàng+cột cũ sai có cấu trúc,
  nhưng phần μ² cộng lại nguyên vẹn giữ thang không sụp; Adam dense
  nhớ thang cũ từng phần tử nên hồi phục chậm hơn theo tỉ lệ, dù
  loss tuyệt đối vẫn thấp nhất.
- **Số học bộ nhớ:** state giảm 49,9% (2.097.152 → 1.050.624 scalar
  ở 1024×1024); tiết kiệm peak = 22,0% của bài báo tương ứng
  optimizer state chiếm ~44% peak memory. Cùng một Marc cho 10,0%
  nếu state chỉ chiếm 20% peak — phần trăm headline phụ thuộc chế độ
  huấn luyện (batch, activation checkpointing), không phải thuật
  toán.

## Giới hạn

μ được coi là biết chính xác ở lớp tĩnh; momentum EMA thật có sai số
ước lượng và trễ, làm ρ hiệu dụng thấp hơn. Innovation định nghĩa là
g − momentum bước trước, một lựa chọn hợp lý nhưng có thể khác chi
tiết của bài báo. Quadratic chéo (diagonal) không có tương tác giữa
các tọa độ; ma trận thật có cấu trúc hạng thấp và gradient tương quan
thời gian. Chưa mô phỏng: momentum cũng bị nén (Adafactor đầy đủ),
ma trận hẹp/bất đối xứng, thang nhiễu trôi liên tục thay vì permute
một lần, và hiệu chỉnh innovation gain theo ρ ước lượng online.

## Chạy

```bash
python3 -m unittest discover -s tests   # 15 test
python3 benchmarks/bench_marc.py        # 10 bảng, ~19 giây
```

Cần numpy. Mọi bảng dùng seed cố định, tái lập được.

## English summary

Toy simulation of Marc (arXiv:2612.20521): dense momentum plus
row+column compression of squared gradient-prediction errors, state
mn+m+n instead of Adam's 2mn. Static layer: the gain over direct
scale compression is governed by predictability rho — 3.6% relative
v-error reduction at rho=0.2, 71% at rho=0.8, 93% at rho=0.95 —
while update-magnitude error is roughly twice as forgiving.
Finite-sample EMA noise is nearly invisible after row/column
averaging; entry-level innovation structure is the real bottleneck.
In log domain, row+column compression captures 65.8% of variance for
an aligned k^-1 spectrum but only k/d = 12.1% under random rotation.
On a heterogeneous quadratic, final loss orders Adam < Marc < direct
at every learning rate and beta2 tried (direct even loses to
SGD-momentum), and Marc degrades least under a mid-training noise
permutation (x1.20 vs Adam x1.32). The paper's 22.0% peak-memory
saving implies optimizer state was ~44% of peak.
