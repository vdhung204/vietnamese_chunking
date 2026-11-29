# Review benchmark chia đoạn tiếng Việt ngày 30/11/2026

## Kết luận cho báo cáo Word

Risk Penalty **không đổi vị trí cắt trên 24/24 tài liệu liên mệnh đề tổng hợp và 7/7 đoạn trích tự nhiên**. Unit test có điểm semantic cố định xác nhận hệ số phạt có thể đảo lựa chọn của thuật toán. Hai lần ablation trên corpus chưa cho thấy lợi ích thực nghiệm của R.

Ở XQuAD article, Max–Min nguyên bản đạt **0,00% ở budget 400 theo cả hai chính sách**. Mọi chunk trong index đều vượt 400 token, kể cả chunk ngắn nhất 575 token. Ở budget 800, `skip_overflow` cải thiện Max–Min từ **9,09% lên 11,29%**, đồng thời tăng context trung bình từ **63,5 lên 661,7 token**. Baseline đoạn văn đạt điểm cao hơn Proposed trên XQuAD article ở cả hai budget.

Phạm vi đóng góp nên tập trung vào pipeline chia theo biên ngữ nghĩa, điều tiết độ dài, overlap thích ứng và giao thức đo truy xuất theo budget có tái lập. Trình bày R như heuristic đã được kiểm tra cơ chế, với tác động thực nghiệm chưa quan sát được. Kết quả hiện có cũng chưa cô lập lợi ích của riêng overlap hoặc từng thành phần điểm semantic và size.

## 1. Vì sao R không đổi vị trí cắt

Giữ E5-small 512 token, underthesea và core min/target/max **129/194/259** như giao thức 29/11. So sánh `γ = 0` với `γ = 0,6`, giữ nguyên công thức `0,5 × Semantic Score + 0,3 × Size Score − γ × R`. Bước chọn có trọng số chỉ diễn ra khi phần văn bản còn lại dài hơn 259 token và ứng viên nằm trong [129, 259]. Khi phần còn lại nằm trong [129, 259], nhánh cắt tùy chọn dùng semantic drop thô với ngưỡng 0,30. Dưới 129 token, thuật toán giữ nguyên phần còn lại.

| Kết quả theo lượt xử lý phần văn bản còn lại | Lượt | Giải thích |
|---|---:|---|
| R không khớp cặp câu nào | 26 | Gồm tất cả lượt của 6 tài liệu có hai span nằm trong cùng câu |
| R khớp ở biên ngoài khoảng ứng viên | 9 | 6 lượt ở nhánh chấm có trọng số, tại 113–118 token. 3 lượt ở nhánh chỉ dùng semantic drop, tại 19–22 token |
| R khớp trong khoảng nhưng nhánh bỏ qua R | 0 | Nhánh chỉ dùng semantic drop có thể bỏ qua R. Trong tập này, 3 lượt của nhánh có R đều đồng thời dưới min |
| R được áp dụng, argmax giữ nguyên | 12 | Cả 12 ứng viên bị phạt đã thua ở γ = 0, kém ứng viên được chọn từ 0,1631 đến 0,5870 điểm |
| R đổi quyết định | 0 | Vị trí kết thúc mọi core khớp ở cả hai gamma và khớp với ablation ngày 29/11 |

47 lượt có 335 dòng ứng viên, tính lại ứng viên trên phần văn bản còn lại ở mỗi lần cắt. Dấu vết lưu số thứ tự câu, offset nguồn, chiều dài tích lũy, semantic drop thô, điểm semantic chuẩn hóa, điểm size, R, điểm cuối ở cả hai gamma, tính hợp lệ theo khoảng và theo nhánh, cũng như quyết định cuối. Semantic Score để trống ngoài khoảng được chấm. Final Score `-inf` biểu thị ứng viên bị loại khỏi bộ chấm có trọng số. Ở các nhánh khác, điểm có trọng số được ghi để đối chiếu giả định.

Ví dụ, lượt đầu của `lc-02` có R = 1 ở ứng viên 147 token. Điểm của ứng viên giảm từ 0,5019 xuống −0,0981. Biên 223 token đã dẫn với 0,6650 ở γ = 0 và vẫn được chọn ở γ = 0,6. Ngược lại, biên 117 token của `lc-01` có R = 1 nhưng thấp hơn min 129. Trên 24 câu hỏi của tập này, cả hai gamma đạt 19/24 hit một chunk ở 400 token và 24/24 ở 800 token với cả hai chính sách. [CSV ứng viên](evaluation/results/followup_20261130/risk_candidates.csv) · [JSON theo lượt và tài liệu](evaluation/results/followup_20261130/risk_trace.json) · [Ablation theo nhóm](evaluation/results/followup_20261130/main_checked/stress/ablation.json).

### Unit test có kiểm soát

Test gọi đường chạy thật `create_first_chunk` và luật `nếu–thì`, với semantic drop được cố định bằng mock. Hai ứng viên hợp lệ có điểm 0,50 và 0,00 ở γ = 0. Khi γ = 0,6, R hạ ứng viên đầu xuống −0,10. Lát cắt chuyển từ sau câu 2 sang sau câu 3. Đây là kiểm tra tính chất của hàm điểm. [Mã unit test](tests/test_risk_penalty.py) · [Log toàn bộ suite](evaluation/results/followup_20261130/unit_tests_verified.log).

## 2. Pilot quan hệ tự nhiên

7 đoạn trích từ 4 tác phẩm nguồn gồm học liệu mở VOER về OSI và kinh tế lượng, Hiến pháp 2013 và Bộ luật Dân sự 2015. Annotation lưu URL, vị trí trích, hai span có offset, loại quan hệ, biên câu và lý do cho mẫu âm. Việc chọn nguồn, đoạn và nhãn không dựa vào thắng/thua hoặc độ vừa ngưỡng cắt của Proposed. Trong QA câu hỏi, một câu về OSI được diễn đạt lại để hỏi đúng span đã gán, với nguồn, cặp span, nhãn và ngưỡng giữ nguyên. Số hit của hai phiên bản bằng nhau. [Nguồn và quy trình gán nhãn](data/benchmark/natural_relations/README.md) · [Nhãn có offset](data/benchmark/natural_relations/relations.json).

| Nhãn | Số cặp | R khớp tại biên gán nhãn | Có lát cắt core giữa hai span ở γ = 0 / 0,6 |
|---|---:|---:|---:|
| Dương liên câu | 11 | 0/11 | 0 / 0 |
| Dương nội câu | 11 | — | 0 / 0 |
| Âm liên câu | 8 | 0/8 | 1 / 1 |

Cả hai bản chia 17 chunk, giữ cả hai span trong một chunk ở 22/22 mẫu dương và đạt Recall@5 22/22. Ở budget 400, cả hai đạt 21/22 với mỗi chính sách. Ở budget 800, cả hai đạt 22/22. Cả 17 lượt xử lý đều có R = 0 ở mọi biên. Các quan hệ dương gồm tham chiếu, diễn giải, điều kiện, ngoại lệ và hệ quả. Kết quả 0/8 trên mẫu âm mô tả riêng các cặp đã gán nhãn. [Chẩn đoán biên](evaluation/results/followup_20261130/natural_verified/boundary_diagnostics.json) · [Kết quả theo budget](evaluation/results/followup_20261130/natural_verified/context_budget_results.csv).

## 3. Độ nhạy ngân sách và khoảng tin cậy

Hai chính sách dùng cùng chunk, encoder, truy vấn, ranking toàn corpus và phép đếm toàn bộ văn bản context, có cả overlap lặp, dấu phân cách và special token. `stop_before_overflow` dừng tại ứng viên đầu tiên vượt phần ngân sách còn lại. `skip_overflow` tiếp tục xét các ứng viên dưới nó. Hai chính sách giữ chunk nguyên vẹn. Dữ liệu XQuAD paragraph và article dùng cùng câu hỏi và cùng bài nguồn.

Recall một-chunk tính hit khi một chunk được chọn chứa đầy đủ bằng chứng của câu hỏi trong đúng nguồn. Coverage union cho phép ghép bằng chứng từ nhiều chunk được chọn. Bảng bootstrap đầy đủ báo cả hai định nghĩa.

### Max–Min nguyên bản trên XQuAD article

| Budget | Số chunk vừa budget nếu đứng riêng | Số câu top-1 vượt budget | Stop hit | Skip hit | Stop / skip context rỗng |
|---:|---:|---:|---:|---:|---:|
| 400 | 0/38 | 957/957 | 0/957 | 0/957 | 957 / 957 |
| 800 | 5/38 | 868/957 | 87/957 | 108/957 | 868 / 0 |

Tại 800 token, 11 hit của `skip_overflow` nằm sau hạng 5. Trường hợp 400 cho thấy giới hạn là độ dài chunk của toàn index. Kết quả này mô tả Max–Min nguyên bản dưới ràng buộc nguyên chunk; Max–Min capped là biến thể có bước giới hạn kích thước. [Kết quả từng phương pháp và chính sách](evaluation/results/followup_20261130/main_checked/article/context_budget_results.csv).

### Bootstrap ghép cặp theo bài nguồn

Mỗi lượt lấy mẫu lại các bài nguồn với hoàn lại, mang theo toàn bộ câu hỏi cùng bài cho cả hai phương pháp. Ước lượng là chênh lệch micro theo câu hỏi. CI percentile 95% từ 5.000 lượt, seed 2026. XQuAD nhóm theo `article_id`, MLQA nhóm theo tiêu đề bài gốc ánh xạ bằng ID câu hỏi chính thức. Baseline mạnh nhất được xác định theo từng metric, budget và chính sách quan sát được. Bảng đầy đủ giữ cả các trường hợp đồng hạng. Khoảng 95% mang tính mô tả và chưa hiệu chỉnh việc so sánh nhiều cấu hình.

**Recall một-chunk theo budget.** Chênh lệch Proposed trừ baseline và CI tính theo điểm phần trăm, dùng số liệu chưa làm tròn. Fixed-180 là Fixed-size 180 + sentence overlap. Fixed-matched là Fixed-size matched length.

| Góc nhìn | Budget | Chính sách | Proposed | Baseline mạnh nhất | Chênh lệch [CI 95%] |
|---|---:|---|---:|---:|---:|
| XQuAD article | 400 | Stop | 85,58% | Paragraph 88,92% | −3,34 [−7,24 đến +1,04] |
| XQuAD article | 400 | Skip | 85,58% | Paragraph 89,97% | −4,39 [−8,30 đến +0,10] |
| XQuAD article | 800 | Stop | 92,48% | Paragraph 96,13% | −3,66 [−5,75 đến −1,77] |
| XQuAD article | 800 | Skip | 92,58% | Paragraph 96,55% | −3,97 [−6,06 đến −2,07] |
| XQuAD paragraph | 400 | Stop | 91,95% | Max–Min capped 92,69% | −0,73 [−2,41 đến +1,13] |
| XQuAD paragraph | 400 | Skip | 92,37% | Max–Min capped 93,21% | −0,84 [−2,54 đến +1,04] |
| XQuAD paragraph | 800 | Stop | 96,45% | Fixed-180 96,66% | −0,21 [−0,86 đến +0,52] |
| XQuAD paragraph | 800 | Stop | 96,45% | Fixed-matched 96,66% | −0,21 [−0,88 đến +0,53] |
| XQuAD paragraph | 800 | Skip | 96,76% | Fixed-180 96,87% | −0,10 [−0,74 đến +0,59] |
| MLQA 1.000 context | 400 | Stop | 68,97% | Max–Min capped 70,00% | −1,03 [−2,57 đến +0,43] |
| MLQA 1.000 context | 400 | Skip | 71,90% | Max–Min capped 71,64% | +0,26 [−1,38 đến +1,88] |
| MLQA 1.000 context | 800 | Stop | 77,59% | Max–Min capped 78,10% | −0,52 [−1,93 đến +0,87] |
| MLQA 1.000 context | 800 | Skip | 79,48% | Max–Min capped 79,40% | +0,09 [−1,34 đến +1,51] |
| MLQA held-out | 400 | Stop | 73,82% | Max–Min capped 75,88% | −2,06 [−4,78 đến +0,59] |
| MLQA held-out | 400 | Stop | 73,82% | Fixed-180 75,88% | −2,06 [−4,62 đến +0,30] |
| MLQA held-out | 400 | Skip | 75,88% | Fixed-matched 78,53% | −2,65 [−5,62 đến 0,00] |
| MLQA held-out | 800 | Stop | 79,71% | Max–Min capped 83,24% | −3,53 [−5,85 đến −1,48] |
| MLQA held-out | 800 | Skip | 82,35% | Max–Min capped 84,41% | −2,06 [−4,83 đến +0,61] |

**Evidence Recall@5 không giới hạn context.**

| Góc nhìn | Câu hỏi / bài nguồn | Proposed | Baseline mạnh nhất | Chênh lệch [CI 95%] |
|---|---:|---:|---:|---:|
| XQuAD article | 957 / 38 | 96,13% | Paragraph 98,54% | −2,40 [−3,42 đến −1,45] |
| XQuAD paragraph | 957 / 38 | 97,70% | Paragraph 98,54% | −0,84 [−1,81 đến 0,00] |
| MLQA 1.000 context | 1.160 / 805 | 80,78% | Fixed-matched 80,52% | +0,26 [−0,86 đến +1,40] |
| MLQA held-out | 340 / 273 | 83,24% | Max–Min capped 85,59% | −2,35 [−4,36 đến −0,57] |

`skip_overflow` đổi thứ tự ở MLQA 1.000 context, nơi Proposed dẫn điểm trung bình với chênh lệch dưới 0,3 điểm phần trăm và CI đều chứa 0. Kết quả này chưa lặp lại ở lát MLQA held-out. XQuAD article ở budget 800 vẫn nghiêng về Paragraph dưới cả hai chính sách. [Bảng budget cho tất cả phương pháp](evaluation/results/followup_20261130/budget_sensitivity.csv) · [Bootstrap theo mọi baseline và metric](evaluation/results/followup_20261130/paired_source_bootstrap.csv).

## 4. Encoder overflow và pooling

**Encoder overflow** xảy ra khi token hóa toàn bộ input, gồm prefix theo vai trò và special token, vượt cửa sổ 512. **Actual truncation** đếm input quá dài được đưa vào encoder khi bật `truncate`. Các lượt review dùng `pool` và ghi nhận **0 actual truncation**. Trên XQuAD article, 38/38 chunk của Max–Min nguyên bản dùng pooling, so với 2/190 của Paragraph Chunking và 0/214 của Proposed. Số chunk overflow khi index và số lần kiểm tra input encoder có mẫu số khác nhau.

Với `pool`, mã tách input ở offset tokenizer thành các lát liên tiếp, không chồng lấn, giữ đủ ký tự. Mỗi lát thêm prefix và special token riêng rồi được encode trong cửa sổ. Vector lát được trung bình với trọng số `max(1, số content token)`, bỏ prefix và special token khỏi trọng số, sau đó L2-normalize nếu encoder được yêu cầu. Đây là gộp **vector cấp lát**, với attention trong từng lát. Mỗi chunk gốc giữ một mục index cùng ID, text và span nguồn. Budget dùng toàn bộ text gốc của chunk đã chọn. [Mã encoder](src/encoder.py#L193) · [Mã index](src/rag/rag_pipeline.py) · [Thống kê overflow trên XQuAD article](evaluation/results/followup_20261130/main_checked/article/encoder_overflow_statistics.csv).

## 5. Tái lập và minh chứng

- Khớp cấu hình, checksum dữ liệu chuẩn bị, từng chunk và span nguồn, thứ tự top-5, cùng toàn bộ các lựa chọn và điểm số `stop_before_overflow` của XQuAD article, XQuAD paragraph, stress, MLQA 1.000 context và lát held-out. Điểm cosine top-5 được so trong sai số số thực. 23 tệp của hai archive ngày 29/11 khớp SHA-256 đã lưu. [Đối chiếu lần chạy và checksum](evaluation/results/followup_20261130/reproduction.json).
- Đếm lại **82.304 bản ghi câu hỏi × phương pháp × budget × chính sách** và tính lại hit một-chunk từ các chunk ID đã lưu. Bộ đếm tăng tốc chỉ dùng cho backend có fingerprint đã kiểm tra. Mọi context đầu ra còn được đối chiếu độ dài khi tokenize văn bản ghép. Ba câu cố định ở đầu, giữa và cuối mỗi góc nhìn chạy thêm bộ đếm tham chiếu trên toàn ranking. [Verifier chính](evaluation/results/followup_20261130/main_verification.json) · [Verifier held-out](evaluation/results/followup_20261130/heldout_matched_verification.json) · [Verifier pilot](evaluation/results/followup_20261130/natural_verification.json).
- Toàn bộ **73 unit test** đạt. Test nghiên cứu tham số cũ được sửa phạm vi mock để kết quả độc lập với thứ tự import. Bộ tham số và logic chia đoạn production giữ nguyên. [Log unit test](evaluation/results/followup_20261130/unit_tests_verified.log) · [Lệnh chạy lại](docs/EXPERIMENTS.md#tái-lập-review-512-token).

## 6. Hạn chế còn lại

- Stress set gồm văn bản tổng hợp. Pilot tự nhiên chỉ có 4 tác phẩm nguồn, một lượt gán nhãn và ít hiện tượng thuộc các cặp từ nối của luật hiện tại. Chưa thể suy rộng độ bao phủ, false-positive rate hoặc lợi ích của R trên tiếng Việt tự nhiên.
- Evidence Recall đánh giá truy xuất span đã gán. Chưa có đối chiếu QA Accuracy, EM/F1 hoặc hallucination từ LLM. Evidence XQuAD/MLQA được suy ra tự động từ đáp án nguồn. XQuAD đã được quan sát trong các giai đoạn trước.
- Hai lát MLQA tách theo context. Chúng chia sẻ 81 tiêu đề bài nguồn, nên lát held-out bổ sung không phải phép kiểm tra độc lập theo bài đối với lát 1.000 context.
- Budget 400/800 và chi phí chunk là token E5-small. Tokenizer của LLM, query và hướng dẫn prompt có thể cho chi phí vận hành khác. Hai chính sách có mức sử dụng budget khác nhau; so sánh cùng trần token không đồng nghĩa cùng context thực tế.
- Kết quả Proposed so với baseline đo toàn pipeline. Để đưa ra kết luận riêng về R, cần thêm tập độc lập có ranh giới tự nhiên được gán nhãn nhiều người và báo cáo mức kích hoạt, tính hợp lệ và thay đổi argmax trước khi so sánh hiệu quả retrieval.
