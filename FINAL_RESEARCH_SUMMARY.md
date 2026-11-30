# Tổng hợp nghiên cứu cuối cùng

## 1. Tên đề tài

**Phân đoạn văn bản tiếng Việt theo ngữ nghĩa kết hợp overlap động cho truy xuất trong RAG**

## 2. Phạm vi nghiên cứu

Đánh giá khả năng giữ và truy xuất đầy đủ bằng chứng tiếng Việt khi đổi cách phân đoạn dưới hai mức ngân sách context. Thực nghiệm dùng chung encoder, bộ tách câu, retriever cosine và nhãn bằng chứng. Một phương pháp được so với năm baseline và năm biến thể ablation. Phạm vi đo lường là chunking và retrieval. LLM sinh câu trả lời nằm ngoài giao thức chấm.

## 3. Thuật toán chính thức

1. Tách câu bằng underthesea và giữ offset nguồn. Đếm content token của phần văn bản còn lại sau khi ghép câu.
2. Nếu phần còn lại dưới 129 token, giữ thành một core. Nếu phần còn lại trong [129, 259], xét các biên có ít nhất 129 token ở bên trái và đủ bốn câu lân cận. Cắt ở semantic drop thô lớn nhất nếu đạt 0,30.
3. Nếu phần còn lại trên 259 token, chấm các biên có core bên trái trong [129, 259] và chọn điểm cao nhất. Khi bằng điểm, chọn biên xuất hiện trước. Khi không tìm được biên hợp lệ hoặc drop ở nhánh tùy chọn không đạt ngưỡng, giữ phần còn lại.
4. Sau khi quyết định core, lấy cosine giữa câu cuối core và câu đầu phần chưa xử lý. Thêm 0, 1 hoặc tối đa 2 câu cuối core vào đầu chunk tiếp theo. Vị trí cắt core không phụ thuộc overlap.

## 4. Công thức toán học

Với biên sau câu i, đặt `s(a,b)` là cosine giữa embedding của hai câu. Semantic drop thô dùng quan hệ ở hai phía của biên.

```text
Dᵢ = (s(i−1, i) + s(i+1, i+2)) / 2 − s(i, i+1)
SemanticScoreᵢ = (Dᵢ − Dmin) / (Dmax − Dmin)

SizeScore(L) = round((L − MIN) / (TARGET − MIN), 2)     nếu MIN ≤ L ≤ TARGET
             = round((MAX − L) / (MAX − TARGET), 2)     nếu TARGET < L ≤ MAX

Fᵢ = 0,5 × SemanticScoreᵢ + 0,3 × SizeScore(Lᵢ)
```

`Dmin` và `Dmax` tính trên các drop xác định trong tập ứng viên hợp lệ của lượt. Khi thiếu ngữ cảnh cho một ứng viên, hoặc khi không có biến thiên để chuẩn hóa, Semantic Score liên quan bằng 0. `Lᵢ` là số content token của toàn core ghép đến biên. Size Score là ưu tiên độ dài quanh TARGET.

| Cosine qua biên | Số câu lặp ở đầu chunk tiếp theo |
|---|---:|
| Dưới 0,30 | 0 |
| Từ 0,30 đến dưới 0,55 | 1 |
| Từ 0,55 trở lên | Tối đa 2 |

## 5. Cấu hình thực nghiệm

| Hạng mục | Giá trị |
|---|---|
| Encoder, tokenizer | `intfloat/multilingual-e5-small`, revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`, cửa sổ 512 |
| Tách câu, kích thước core | underthesea 9.5.0, MIN/TARGET/MAX = 129/194/259 content token |
| Trọng số, ngưỡng | Semantic 0,5, Size 0,3, γ = 0, drop tùy chọn 0,30, overlap 0,30/0,55 |
| Retriever | Cosine trên toàn index, tie-break theo thứ tự corpus, một encoder dùng chung theo vai trò |
| Context budget | 400/800 token của văn bản đã ghép bằng hai LF, tính overlap lặp và special token |
| Packing | `stop_before_overflow` dừng ở lần vượt đầu tiên. `skip_overflow` tiếp tục xét chunk xếp hạng thấp hơn |
| Môi trường | Windows, Python 3.13.5, CPU, batch 16 và 5 luồng. Lát held-out dùng batch 12 và 3 luồng theo protocol gốc |

Target **282 token** của Fixed-matched lấy nguyên từ hiệu chuẩn XQuAD dev đã lưu. Protocol xác minh checksum nguồn hiệu chuẩn. Không hiệu chuẩn lại target khi bỏ R. Encoder dùng prefix `query: ` cho câu hỏi và câu so độ tương đồng, `passage: ` cho chunk. Tokenizer đo input đầy đủ có prefix và special token để phát hiện encoder overflow. Policy `pool` tách input quá dài thành các lát theo offset, encode từng lát trong cửa sổ rồi gộp vector theo trọng số content token. Retriever giữ text, ID và span của chunk gốc. Actual truncation là phép đo riêng.

| Baseline | Định nghĩa |
|---|---|
| Fixed-180 | Đóng gói câu tới mục tiêu 180 từ tiếng Việt theo underthesea và lặp một câu |
| Fixed-matched | Đóng gói câu theo target 282 encoder token đã đóng băng và lặp một câu |
| Max–Min | Đối chứng cụm câu Max–Min với cùng encoder và bộ tách câu |
| Max–Min capped | Tái đóng gói các cụm Max–Min theo trần 259 content token, với fallback giữ câu đơn quá dài |
| Paragraph | Tách theo dòng trống có sẵn trong nguồn |

## 6. Dữ liệu

| Góc nhìn | Tài liệu index | Câu hỏi | Bài nguồn |
|---|---:|---:|---:|
| XQuAD Paragraph | 190 | 957 | 38 |
| XQuAD Article | 38 | 957 | 38 |
| MLQA tiếng Việt | 1.000 | 1.160 | 805 |
| MLQA held-out theo context | 300 | 340 | 273 |

Cả hai góc nhìn XQuAD dùng cùng nguồn và câu hỏi. Article ghép các context cùng bài. MLQA lấy các context đủ điều kiện theo thứ tự SHA-256 đã cố định, bỏ 300 context preview cho lát chính và bỏ 1.300 cho lát held-out. Hai lát tách theo context và chia sẻ 81 tiêu đề bài nguồn. Chuẩn bị dữ liệu tái tạo được đúng checksum của corpora và câu hỏi đã dùng ở review. Corpus tự nhiên lịch sử chỉ cung cấp văn bản minh họa. [XQuAD](data/benchmark/xquad_vi/README.md) · [Nguồn MLQA](https://github.com/facebookresearch/MLQA/blob/main/README.md).

## 7. So sánh baseline

Evidence Recall@3/@5 là tỷ lệ câu hỏi có ít nhất một chunk bao phủ đầy đủ bằng chứng đúng nguồn trong top 3/5. MRR@5 lấy nghịch đảo hạng của hit đầu tiên trong top 5. Evidence Preservation đánh giá một chunk chứa bằng chứng có tồn tại trong index hay không, trước khi xếp hạng. Recall theo ngân sách xét những chunk đã chọn. Union coverage cho phép phân bổ bằng chứng qua nhiều chunk.

Paired bootstrap lấy lại toàn bộ nhóm câu hỏi theo bài nguồn, 5.000 lượt, seed 2026. XQuAD dùng article ID và MLQA dùng tiêu đề bài gốc. Ước lượng micro theo câu hỏi, CI percentile 95%, chưa hiệu chỉnh nhiều so sánh. Bảng đầy đủ ghi cả các baseline đồng hạng theo metric.

Bảng dưới so Proposed với baseline cao nhất theo metric tương ứng. Mỗi chênh lệch là Proposed trừ baseline, tính theo điểm phần trăm từ số liệu chưa làm tròn. Dòng Top 5 dùng ranking top-5. Các dòng 400/800 là Evidence Recall một-chunk trong context.

| Góc nhìn | Budget | Chính sách | Proposed | Baseline | Δ [CI 95%] |
|---|---|---|---|---|---|
| XQuAD Article | Top 5 | — | 96,24% | Paragraph 98,54% | −2,30 [−3,37 đến −1,31] |
| XQuAD Article | 400 | Stop | 85,37% | Paragraph 88,92% | −3,55 [−7,50 đến +0,92] |
| XQuAD Article | 400 | Skip | 85,37% | Paragraph 89,97% | −4,60 [−8,52 đến 0,00] |
| XQuAD Article | 800 | Stop | 92,58% | Paragraph 96,13% | −3,55 [−5,66 đến −1,70] |
| XQuAD Article | 800 | Skip | 92,69% | Paragraph 96,55% | −3,87 [−5,99 đến −1,97] |
| XQuAD Paragraph | Top 5 | — | 97,70% | Paragraph 98,54% | −0,84 [−1,81 đến 0,00] |
| XQuAD Paragraph | 400 | Stop | 91,95% | Max–Min capped 92,69% | −0,73 [−2,60 đến +1,21] |
| XQuAD Paragraph | 400 | Skip | 92,48% | Max–Min capped 93,21% | −0,73 [−2,59 đến +1,20] |
| XQuAD Paragraph | 800 | Stop | 96,66% | Fixed-180 96,66% | 0,00 [−0,56 đến +0,62] |
| XQuAD Paragraph | 800 | Stop | 96,66% | Fixed-matched 96,66% | 0,00 [−0,72 đến +0,72] |
| XQuAD Paragraph | 800 | Skip | 96,97% | Fixed-180 96,87% | +0,10 [−0,42 đến +0,68] |
| MLQA tiếng Việt | Top 5 | — | 80,78% | Fixed-matched 80,52% | +0,26 [−0,86 đến +1,40] |
| MLQA tiếng Việt | 400 | Stop | 68,79% | Max–Min capped 70,00% | −1,21 [−2,72 đến +0,26] |
| MLQA tiếng Việt | 400 | Skip | 71,72% | Max–Min capped 71,64% | +0,09 [−1,51 đến +1,68] |
| MLQA tiếng Việt | 800 | Stop | 77,67% | Max–Min capped 78,10% | −0,43 [−1,83 đến +0,95] |
| MLQA tiếng Việt | 800 | Skip | 79,40% | Max–Min capped 79,40% | 0,00 [−1,42 đến +1,43] |
| MLQA held-out | Top 5 | — | 83,24% | Max–Min capped 85,59% | −2,35 [−4,36 đến −0,57] |
| MLQA held-out | 400 | Stop | 73,82% | Max–Min capped 75,88% | −2,06 [−4,78 đến +0,59] |
| MLQA held-out | 400 | Stop | 73,82% | Fixed-180 75,88% | −2,06 [−4,62 đến +0,30] |
| MLQA held-out | 400 | Skip | 75,88% | Fixed-matched 78,53% | −2,65 [−5,62 đến 0,00] |
| MLQA held-out | 800 | Stop | 79,71% | Max–Min capped 83,24% | −3,53 [−5,85 đến −1,48] |
| MLQA held-out | 800 | Skip | 82,35% | Max–Min capped 84,41% | −2,06 [−4,83 đến +0,61] |

Trên XQuAD Article ở 800 token, Paragraph cao hơn Proposed dưới cả hai chính sách. Trên MLQA 1.000 context ở 800 token, Proposed và Max–Min capped hòa về recall khi dùng Skip. Max–Min nguyên bản trên XQuAD Article đạt 0% ở 400 token dưới cả hai chính sách vì chunk ngắn nhất cần 575 token. Ở 800 token, Skip nâng Max–Min từ 9,09% lên 11,29%. [Metric của tất cả các baseline](evaluation/results/final_research_20261130/method_metrics.csv) · [Hai chính sách budget](evaluation/results/final_research_20261130/budget_metrics.csv) · [Bootstrap đầy đủ](evaluation/results/final_research_20261130/paired_source_bootstrap.csv).

## 8. Ablation cuối cùng

| Phương pháp | Thay đổi duy nhất | Cơ chế vẫn hoạt động |
|---|---|---|
| Proposed | Cấu hình tham chiếu | Semantic Score + Size Score + Dynamic Overlap |
| No Semantic Score | Hệ số Semantic Score trong F từ 0,5 xuống 0 | Semantic drop thô ở nhánh cắt tùy chọn, cosine cho overlap và embeddings retrieval |
| No Size Score | Hệ số Size Score trong F từ 0,3 xuống 0 | Bộ lọc ứng viên [129, 259], MIN/MAX của các nhánh, semantic drop tùy chọn và overlap |
| Fixed Overlap 1 | Lặp tối đa một câu của core trước | Giữ toàn bộ quyết định biên |
| Fixed Overlap 2 | Lặp tối đa hai câu của core trước | Giữ toàn bộ quyết định biên |
| No Overlap | Lặp 0 câu | Giữ toàn bộ quyết định biên |

Mọi hàng đều dùng γ = 0. Ablation trọng số đặt hệ số về 0 và giữ đường tính điểm còn lại. Thời gian xử lý là tổng indexing, ranking và chấm hai chính sách ngân sách. Bảng CSV tách thời gian chia đoạn, encode passage, indexing, ranking, xử lý budget và encode query dùng chung. Lần đo dùng cache encoder chung, thứ tự phương pháp cố định và một lần chạy CPU. Thời gian mô tả lượt chạy này.

**Xếp hạng, bảo toàn bằng chứng, kích thước và thời gian.** Token/chunk đo trên toàn chuỗi đã index. Actual truncation bằng 0 cho mọi hàng.

| Góc nhìn | Biến thể | R@3 | R@5 | MRR@5 | Preservation | Số chunk | Token/chunk | Giây |
|---|---|---|---|---|---|---|---|---|
| XQuAD Article | Proposed | 94,88% | 96,24% | 0,899 | 99,27% | 214 | 261,5 | 19,8 |
| XQuAD Article | No Semantic Score | 94,78% | 96,76% | 0,904 | 99,27% | 209 | 264,5 | 20,7 |
| XQuAD Article | No Size Score | 94,57% | 96,13% | 0,891 | 99,27% | 214 | 260,4 | 15,1 |
| XQuAD Article | Fixed Overlap 1 | 94,98% | 96,55% | 0,899 | 99,16% | 214 | 223,7 | 20,1 |
| XQuAD Article | Fixed Overlap 2 | 94,88% | 96,24% | 0,899 | 99,27% | 214 | 261,5 | 9,1 |
| XQuAD Article | No Overlap | 93,63% | 96,34% | 0,892 | 99,16% | 214 | 186,0 | 17,4 |
| XQuAD Paragraph | Proposed | 96,34% | 97,70% | 0,928 | 99,27% | 237 | 188,4 | 10,0 |
| XQuAD Paragraph | No Semantic Score | 96,24% | 97,91% | 0,929 | 99,27% | 237 | 188,5 | 7,5 |
| XQuAD Paragraph | No Size Score | 96,24% | 97,70% | 0,927 | 99,27% | 237 | 188,4 | 4,2 |
| XQuAD Paragraph | Fixed Overlap 1 | 96,03% | 97,60% | 0,927 | 99,16% | 237 | 178,3 | 5,4 |
| XQuAD Paragraph | Fixed Overlap 2 | 96,34% | 97,70% | 0,928 | 99,27% | 237 | 188,4 | 2,8 |
| XQuAD Paragraph | No Overlap | 95,92% | 97,81% | 0,925 | 99,16% | 237 | 168,0 | 5,5 |
| MLQA tiếng Việt | Proposed | 76,55% | 80,78% | 0,714 | 99,74% | 1549 | 187,3 | 107,4 |
| MLQA tiếng Việt | No Semantic Score | 76,21% | 80,26% | 0,709 | 99,74% | 1559 | 186,9 | 65,6 |
| MLQA tiếng Việt | No Size Score | 76,64% | 80,95% | 0,716 | 99,74% | 1545 | 187,5 | 38,6 |
| MLQA tiếng Việt | Fixed Overlap 1 | 76,81% | 80,95% | 0,709 | 99,74% | 1549 | 173,6 | 51,9 |
| MLQA tiếng Việt | Fixed Overlap 2 | 76,55% | 80,78% | 0,714 | 99,74% | 1549 | 187,3 | 31,3 |
| MLQA tiếng Việt | No Overlap | 77,33% | 82,16% | 0,719 | 99,74% | 1549 | 159,5 | 47,9 |
| MLQA held-out | Proposed | 79,41% | 83,24% | 0,745 | 100,00% | 456 | 184,2 | 31,8 |
| MLQA held-out | No Semantic Score | 80,00% | 83,24% | 0,749 | 100,00% | 459 | 183,3 | 20,3 |
| MLQA held-out | No Size Score | 79,41% | 82,65% | 0,745 | 100,00% | 455 | 184,3 | 9,8 |
| MLQA held-out | Fixed Overlap 1 | 80,29% | 84,41% | 0,754 | 100,00% | 456 | 169,6 | 15,1 |
| MLQA held-out | Fixed Overlap 2 | 79,41% | 83,24% | 0,745 | 100,00% | 456 | 184,2 | 5,8 |
| MLQA held-out | No Overlap | 81,76% | 83,82% | 0,763 | 100,00% | 456 | 155,7 | 14,5 |

**Recall và lượng context.** Mỗi ô ghi Stop / Skip. R@400 và R@800 là hit một-chunk.

| Góc nhìn | Biến thể | R@400 | R@800 | Context TB @400 | Context TB @800 |
|---|---|---|---|---|---|
| XQuAD Article | Proposed | 85,37% / 85,37% | 92,58% / 92,69% | 275,1 / 357,0 | 654,4 / 756,3 |
| XQuAD Article | No Semantic Score | 85,58% / 85,68% | 93,52% / 94,04% | 268,5 / 357,8 | 656,4 / 758,9 |
| XQuAD Article | No Size Score | 83,28% / 83,80% | 92,58% / 92,69% | 273,8 / 355,5 | 656,3 / 760,4 |
| XQuAD Article | Fixed Overlap 1 | 85,68% / 86,21% | 95,19% / 95,30% | 259,1 / 372,2 | 686,9 / 768,4 |
| XQuAD Article | Fixed Overlap 2 | 85,37% / 85,37% | 92,58% / 92,69% | 275,1 / 357,0 | 654,4 / 756,3 |
| XQuAD Article | No Overlap | 88,92% / 89,24% | 95,09% / 95,30% | 307,1 / 376,1 | 700,7 / 776,3 |
| XQuAD Paragraph | Proposed | 91,95% / 92,48% | 96,66% / 96,97% | 288,6 / 381,3 | 690,9 / 779,7 |
| XQuAD Paragraph | No Semantic Score | 92,16% / 92,79% | 96,66% / 96,87% | 290,6 / 380,5 | 690,3 / 780,6 |
| XQuAD Paragraph | No Size Score | 91,54% / 91,95% | 96,45% / 96,76% | 287,4 / 381,8 | 690,6 / 780,5 |
| XQuAD Paragraph | Fixed Overlap 1 | 92,79% / 93,00% | 96,66% / 96,87% | 297,2 / 379,7 | 699,3 / 779,2 |
| XQuAD Paragraph | Fixed Overlap 2 | 91,95% / 92,48% | 96,66% / 96,97% | 288,6 / 381,3 | 690,9 / 779,7 |
| XQuAD Paragraph | No Overlap | 93,52% / 93,83% | 96,76% / 97,18% | 309,4 / 380,8 | 703,7 / 780,4 |
| MLQA tiếng Việt | Proposed | 68,79% / 71,72% | 77,67% / 79,40% | 275,7 / 395,5 | 680,2 / 795,5 |
| MLQA tiếng Việt | No Semantic Score | 69,48% / 71,64% | 76,72% / 78,62% | 278,6 / 395,6 | 677,1 / 795,6 |
| MLQA tiếng Việt | No Size Score | 69,05% / 71,81% | 77,33% / 79,22% | 276,6 / 395,5 | 678,7 / 795,5 |
| MLQA tiếng Việt | Fixed Overlap 1 | 69,74% / 72,16% | 78,28% / 80,09% | 291,1 / 395,6 | 687,0 / 795,5 |
| MLQA tiếng Việt | Fixed Overlap 2 | 68,79% / 71,72% | 77,67% / 79,40% | 275,7 / 395,5 | 680,2 / 795,5 |
| MLQA tiếng Việt | No Overlap | 72,24% / 73,88% | 80,17% / 81,03% | 299,6 / 395,4 | 697,8 / 795,7 |
| MLQA held-out | Proposed | 73,82% / 75,88% | 79,71% / 82,35% | 279,2 / 393,2 | 681,0 / 793,2 |
| MLQA held-out | No Semantic Score | 74,12% / 76,76% | 79,71% / 80,88% | 276,6 / 393,6 | 680,0 / 793,5 |
| MLQA held-out | No Size Score | 74,12% / 76,76% | 79,71% / 82,35% | 278,6 / 393,1 | 679,5 / 793,2 |
| MLQA held-out | Fixed Overlap 1 | 75,29% / 78,82% | 81,47% / 82,06% | 289,4 / 393,4 | 697,9 / 793,3 |
| MLQA held-out | Fixed Overlap 2 | 73,82% / 75,88% | 79,71% / 82,35% | 279,2 / 393,2 | 681,0 / 793,2 |
| MLQA held-out | No Overlap | 77,94% / 78,53% | 83,24% / 84,71% | 297,4 / 393,0 | 705,7 / 793,4 |

## 9. Phân tích Dynamic Overlap

Fixed Overlap 1, Fixed Overlap 2 và No Overlap giữ toàn bộ offset kết thúc core của Proposed. **Dynamic Overlap và Fixed Overlap 2 tạo cùng nội dung chunk trên cả bốn góc nhìn.** Proposed lặp hai câu ở 925/928 chunk sau chunk đầu, cộng theo góc nhìn. Cột token lặp tính trung bình trên mọi chunk. Hai cột cuối so Proposed với No Overlap khi dùng Skip, theo điểm phần trăm.

| Góc nhìn | Chunk sau chunk đầu | Lặp 0 | Lặp 1 | Lặp 2 | Token lặp TB | Δ R@400 [CI 95%] | Δ R@800 [CI 95%] |
|---|---|---|---|---|---|---|---|
| XQuAD Article | 176 | 0 | 1 | 175 | 75,4 | −3,87 [−6,97 đến −0,56] | −2,61 [−4,64 đến −0,69] |
| XQuAD Paragraph | 47 | 0 | 0 | 47 | 20,4 | −1,36 [−3,10 đến +0,23] | −0,21 [−0,78 đến +0,34] |
| MLQA tiếng Việt | 549 | 0 | 2 | 547 | 27,8 | −2,16 [−3,81 đến −0,59] | −1,64 [−3,03 đến −0,26] |
| MLQA held-out | 156 | 0 | 0 | 156 | 28,6 | −2,65 [−5,54 đến 0,00] | −2,35 [−4,71 đến −0,29] |

No Overlap có điểm recall ngân sách cao hơn Proposed ở **16/16** cặp góc nhìn × budget × chính sách. Có **11/16** CI của Proposed trừ No Overlap nằm hoàn toàn dưới 0. Trên XQuAD Article, Proposed có Recall@3 và preservation nhỉnh hơn No Overlap, trong khi recall dưới budget thấp hơn. Overlap có thể giữ thêm ngữ cảnh tại biên và tăng chi phí để đưa chunk vào budget. Kết quả cho thấy nhánh động gần như luôn chọn hai câu trong cấu hình này và chưa cho thấy lợi ích về recall dưới giới hạn context. Giao thức chính thức giữ cơ chế đã chốt trước lần chạy để hoàn tất phép so sánh.

## 10. Phân tích Semantic Score và Size Score

Bỏ Semantic Score hoặc Size Score làm một số biên core đổi vị trí. Bảng ghi số tài liệu đổi biên và chênh lệch Proposed trừ ablation, theo điểm phần trăm. Recall budget bên dưới dùng Skip.

| Góc nhìn | Ablation | Tài liệu đổi biên | Δ R@5 [CI 95%] | Δ R@400 [CI 95%] | Δ R@800 [CI 95%] |
|---|---|---|---|---|---|
| XQuAD Article | No Semantic Score | 34 | −0,52 [−1,13 đến +0,10] | −0,31 [−2,13 đến +1,56] | −1,36 [−2,97 đến +0,34] |
| XQuAD Article | No Size Score | 20 | +0,10 [−0,43 đến +0,69] | +1,57 [−0,52 đến +4,18] | 0,00 [−0,91 đến +1,10] |
| XQuAD Paragraph | No Semantic Score | 19 | −0,21 [−0,54 đến 0,00] | −0,31 [−1,01 đến +0,34] | +0,10 [−0,42 đến +0,64] |
| XQuAD Paragraph | No Size Score | 5 | 0,00 [0,00 đến 0,00] | +0,52 [+0,10 đến +1,09] | +0,21 [0,00 đến +0,66] |
| MLQA tiếng Việt | No Semantic Score | 221 | +0,52 [−0,34 đến +1,38] | +0,09 [−1,25 đến +1,39] | +0,78 [−0,50 đến +1,98] |
| MLQA tiếng Việt | No Size Score | 62 | −0,17 [−0,68 đến +0,27] | −0,09 [−0,77 đến +0,59] | +0,17 [−0,52 đến +0,84] |
| MLQA held-out | No Semantic Score | 59 | 0,00 [−1,42 đến +1,47] | −0,88 [−2,99 đến +1,19] | +1,47 [−0,58 đến +3,64] |
| MLQA held-out | No Size Score | 19 | +0,59 [0,00 đến +1,49] | −0,88 [−2,30 đến +0,30] | 0,00 [−0,89 đến +0,87] |

Semantic Score ảnh hưởng biên rõ nhất trên XQuAD Article, nơi 34/38 tài liệu đổi ít nhất một điểm cắt. Chênh lệch retrieval đổi chiều giữa các góc nhìn và phần lớn CI chứa 0. Size Score có lợi cục bộ ở XQuAD Paragraph tại 400 token với Skip, với chênh lệch +0,52 điểm phần trăm và CI 95% từ +0,10 đến +1,09. Kết quả chưa cho thấy lợi ích nhất quán ở các corpus và budget còn lại. [CI cho Recall@3, MRR@5, preservation và Stop](evaluation/results/final_research_20261130/paired_source_bootstrap.csv).

## 11. Kết luận về Risk Penalty

Code luật R và unit test vẫn còn. Để bật lại R, tạo bản sao của cấu hình JSON và đặt `chunking.risk_weight` thành giá trị mong muốn. Lệnh có `--ablations` yêu cầu γ = 0 để giữ đúng phạm vi nghiên cứu chính thức. API và giao thức lịch sử giữ các mặc định tương thích cũ.

Review lịch sử ghi nhận cả 24 tài liệu tổng hợp và 7 đoạn trích tự nhiên đều giữ nguyên biên giữa γ = 0 và γ = 0,6. Unit test độc lập xác nhận R có thể đảo lựa chọn ở một tình huống kiểm soát. [Dấu vết R và kiểm tra cơ chế](REVIEW_SUMMARY.md#1-vì-sao-r-không-đổi-vị-trí-cắt).

Lần chạy γ = 0 được tạo lại từ dữ liệu và encoder đã đóng băng. Đối chiếu hậu nghiệm với review γ = 0,6 ở chính bốn góc nhìn cho kết quả sau.

| Góc nhìn | Tài liệu | Đổi vị trí cắt core | R@5 γ = 0,6 | R@5 γ = 0 | Δ R@5 [CI 95%] |
|---|---|---|---|---|---|
| XQuAD Article | 38 | 1 | 96,13% | 96,24% | +0,10 [0,00 đến +0,29] |
| XQuAD Paragraph | 190 | 3 | 97,70% | 97,70% | 0,00 [0,00 đến 0,00] |
| MLQA tiếng Việt | 1000 | 5 | 80,78% | 80,78% | 0,00 [0,00 đến 0,00] |
| MLQA held-out | 300 | 0 | 83,24% | 83,24% | 0,00 [0,00 đến 0,00] |

R có thể ảnh hưởng vị trí cắt ở một số tài liệu trong benchmark chính. Recall@5 không tăng khi bật R ở cả bốn góc nhìn, và các CI của chênh lệch đều chứa 0. Kết quả phù hợp với quyết định dùng γ = 0 trong phương pháp chính thức. [CSV đối chiếu γ](evaluation/results/final_research_20261130/gamma_comparison.csv).

## 12. Hạn chế nghiên cứu

- Nhãn evidence suy từ đáp án nguồn và hai góc nhìn XQuAD dùng cùng bài. Lát MLQA held-out tách theo context, có bài nguồn trùng với lát chính. Cần giữ riêng từng góc nhìn khi diễn giải.
- Ngân sách đo bằng token E5-small của context truy xuất. Query và prompt của LLM nằm ngoài budget. Các phương pháp dưới cùng trần có thể dùng lượng context khác nhau.
- Một lần chạy trên CPU và cache dùng chung chỉ cho phép mô tả thời gian quan sát. Khoảng bootstrap tóm tắt bất định theo bài nguồn. Diễn giải cần tính đến số phép so sánh và thực tế các tập này đã được đánh giá trong các giai đoạn trước.
- Các metric đo retrieval evidence ở corpus hiện có. Chất lượng câu trả lời LLM, các cấu hình retriever khác và độ khái quát trên miền mới cần bằng chứng riêng.

## 13. Artifact và minh chứng

Kiểm tra độc lập **150.216 bản ghi câu hỏi × phương pháp × budget × chính sách** bằng tokenizer trên context đã ghép. Tính lại hit top-k, preservation và union coverage từ chunk và evidence nguồn. Cả **75 unit test** đạt, actual truncation bằng 0 và **46 artifact lịch sử** khớp SHA-256 đã lưu.

| Artifact | Nội dung |
|---|---|
| [Cấu hình γ = 0](evaluation/configs/final_e5_small_underthesea.json) | Encoder và ngưỡng đóng băng, target của baseline matched và checksum nguồn |
| [Protocol chính](evaluation/results/final_research_20261130/main/protocol.json) · [Protocol held-out](evaluation/results/final_research_20261130/heldout/protocol.json) | Môi trường, tham số, chính sách, mã nguồn và checksum |
| [Metric phương pháp](evaluation/results/final_research_20261130/method_metrics.csv) · [Metric ngân sách](evaluation/results/final_research_20261130/budget_metrics.csv) | Kết quả đầy đủ của cả bốn góc nhìn, mọi baseline và mọi ablation |
| [Bootstrap ghép cặp](evaluation/results/final_research_20261130/paired_source_bootstrap.csv) | Proposed so với từng baseline và ablation ở metric top-k, preservation và budget |
| [Biên và overlap](evaluation/results/final_research_20261130/ablation_cut_overlap.csv) · [Đối chiếu γ](evaluation/results/final_research_20261130/gamma_comparison.csv) | Thay đổi core và phân bố overlap, đối chiếu lần chạy mới với review lịch sử |
| [Hình vector cho Word](evaluation/results/final_research_20261130/illustration/chunk_boundaries.svg) · [Nội dung và bảng điểm](evaluation/results/final_research_20261130/illustration/chunk_example.md) · [CSV ví dụ](evaluation/results/final_research_20261130/illustration/chunks.csv) | Một đoạn Kinh Tế Lượng đã có trong repo. Cả năm phương pháp dùng cùng nguồn. Baseline có cơ chế riêng, nên cột Semantic Score và Size Score của Proposed để trống ở các baseline |
| [Xác minh phân tích](evaluation/results/final_research_20261130/analysis_verification.json) · [Xác minh budget chính](evaluation/results/final_research_20261130/main_verification.json) · [Xác minh budget held-out](evaluation/results/final_research_20261130/heldout_verification.json) · [Checksum](evaluation/results/final_research_20261130/SHA256SUMS.json) | Kiểm tra artifact, context, evidence, actual truncation và bằng chứng lịch sử |
| [Log unit test](evaluation/results/final_research_20261130/unit_tests.log) | Toàn bộ suite, gồm test R lịch sử và hai test cô lập ablation |

Trong hình minh họa, Proposed và Fixed Overlap 1 có cùng offset cắt **559** và **1515**. Chunk thứ hai dài **337 token** khi lặp hai câu và **285 token** khi lặp một câu. Lõi ở biên 1515 dài **250 token**, Semantic Score **0,9747**, Size Score **0,1500**. Token core được đếm từ span nguồn, còn token đầy đủ được đếm từ chuỗi chunk phát vào index sau ghép câu. Khác biệt xuống dòng hoặc khoảng trắng có thể làm lệch phép đếm ngay cả với một số chunk không overlap.

## 14. Lệnh tái lập

Chạy từ gốc repo bằng Python của môi trường dự án. Dùng một thư mục mới. Sử dụng archive MLQA tiếng Việt đã có, với checksum do script xác minh. Khi đúng revision E5-small đã có trong cache, có thể bật `HF_HUB_OFFLINE=1`.

```powershell
$run = "evaluation/results/final_local"
$mlqa = "path/to/MLQA_V1.zip"
$config = "evaluation/configs/final_e5_small_underthesea.json"
New-Item -ItemType Directory $run
python -X utf8 -m evaluation.review_benchmark --chunking-config $config --views article paragraph mlqa --mlqa-zip $mlqa --compare-budget-policies --ablations --device cpu --output-dir "$run/main"
python -X utf8 -m evaluation.review_benchmark --chunking-config $config --views mlqa --mlqa-zip $mlqa --mlqa-skip 1300 --mlqa-contexts 300 --batch-size 12 --threads 3 --compare-budget-policies --ablations --device cpu --output-dir "$run/heldout"
python -X utf8 -m evaluation.final_chunk_example --output-dir "$run/illustration"
python -X utf8 -m evaluation.summarize_final_research --run-dir $run --mlqa-zip $mlqa
python -X utf8 -m evaluation.verify_review_evidence "$run/main" --output "$run/main_verification.json"
python -X utf8 -m evaluation.verify_review_evidence "$run/heldout" --output "$run/heldout_verification.json"
python -X utf8 -m unittest discover -s tests -v
python -X utf8 -m evaluation.summarize_final_research --run-dir $run --checksums write
python -X utf8 -m evaluation.summarize_final_research --run-dir $run --checksums verify
```

## 15. Cập nhật báo cáo Word

1. Dùng tên đề tài tại mục 1 ở bìa, tóm tắt, mục tiêu và kết luận.
2. Cập nhật sơ đồ, ký hiệu và phương trình theo mục 3–4. Chuyển phần R sang nội dung đã khảo sát, cùng kết quả và giới hạn tại mục 11.
3. Thay bảng thực nghiệm chính bằng số liệu γ = 0, ghi rõ đơn vị token, dataset, chính sách packing và CI ghép cặp theo bài nguồn.
4. Thêm bảng ablation và phần diễn giải riêng về loại bỏ một hạng điểm trong nhánh có trọng số. Nêu các nhánh và cơ chế còn lại trong mỗi phép thay đổi.
5. Chèn hình SVG, bảng biên của đoạn Kinh Tế Lượng và nguồn VOER. Ghi rõ phần lõi và phần overlap, cùng quy ước token và offset.
6. Cập nhật phần hạn chế với các kết quả không nhất quán của overlap và so sánh baseline. Dẫn artifact, công thức và lệnh tái lập từ mục 13–14.
