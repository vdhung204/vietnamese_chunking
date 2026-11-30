# Thực nghiệm và tái lập

Phiên bản chính thức chạy lại Proposed với γ = 0 trên hai góc nhìn XQuAD và hai lát MLQA tiếng Việt. Giữ encoder E5-small 512 token, corpus, baseline, target 282 đã đóng băng trên dev và hai chính sách budget của review. Mục dưới ghi lại các giao thức lịch sử dùng để đối chiếu. [Kết quả chính thức và lệnh tái lập](../FINAL_RESEARCH_SUMMARY.md) · [Artifact chính thức](../evaluation/results/final_research_20261130).

## Tái lập review 512 token

Review ngày 30/11/2026 kế thừa cấu hình từ lần chạy ngày 29/11. Chạy các lệnh từ thư mục gốc dự án bằng Python của môi trường dự án. [Kết quả review lịch sử](../REVIEW_SUMMARY.md).

Giao thức chính dùng Multilingual E5-small tại revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`, CPU, batch 16, 5 luồng PyTorch, underthesea 9.5.0, và kích thước core min/target/max 129/194/259 encoder token. MLQA held-out dùng batch 12 và 3 luồng như lần chạy ngày 29/11. Target 282 của Fixed-size matched length được tái tạo trên XQuAD dev. Dùng cùng encoder, cosine retriever và ranking toàn corpus cho hai chính sách. Budget 400/800 đếm chuỗi chunk đầy đủ đã ghép bằng hai ký tự xuống dòng, gồm special token và phần overlap lặp lại. Query và hướng dẫn prompt nằm ngoài budget. [Protocol của lần chạy](../evaluation/results/followup_20261130/main_checked/protocol.json).

Môi trường đã xác minh dùng Windows, Python 3.13.5, sentence-transformers 6.1.0, transformers 5.20.1, PyTorch 2.14.1, NumPy 2.5.4 và scikit-learn 1.9.1. Khi model đúng revision đã có trong cache, có thể đặt `HF_HUB_OFFLINE=1` cho lần chạy offline.

- `stop_before_overflow` trả về prefix dừng ở ứng viên đầu tiên vượt ngân sách. `skip_overflow` bỏ qua ứng viên đó và tiếp tục theo ranking. Cả hai giữ chunk nguyên vẹn.
- **Encoder overflow** là phép đo input đầy đủ vượt 512 token sau khi tính prefix theo vai trò và special token. **Actual truncation** đếm input quá dài gửi vào encoder trong chế độ `truncate`. Số truncation quan sát được của giao thức review là 0.
- `pool` tách chuỗi quá dài thành các lát liên tiếp, không chồng lấn, theo offset ký tự do tokenizer cung cấp. Mỗi lát được kiểm tra vừa cửa sổ sau khi thêm prefix và special token rồi mới encode. Vector được lấy trung bình với trọng số `max(1, số content token của lát)`, không tính prefix và special token. Encoder chuẩn hóa L2 vector gộp khi yêu cầu. Retriever giữ nguyên văn bản, ID và source span của chunk gốc với một vector gộp. `split` tạo các mục index riêng. Việc gộp giữ toàn bộ văn bản nhưng attention chỉ hoạt động trong từng lát.
- Shortcut đếm budget chỉ bật với fingerprint backend E5-small và `tokenizers==0.23.3` đã kiểm tra. Hai LF ngăn cách các lát văn bản và bộ tiền xử lý tách theo khoảng trắng trước khi mã hóa từng đơn vị; tổng được cộng đúng một cặp special token cho chuỗi ghép. Các trường hợp có literal special token hoặc chunk kết thúc bằng CR quay về đếm chuỗi ghép. Mỗi context trả ra đều được tokenize lại như một chuỗi. Ba câu cố định theo thứ tự đầu/giữa/cuối ở mỗi phương pháp và góc nhìn được chạy lại bằng bộ đếm tham chiếu cho cả hai budget và cả hai chính sách. Cờ `--reference-budget-count` dùng bộ đếm tham chiếu trên mọi ứng viên.
- Bootstrap ghép cặp lấy mẫu theo bài nguồn, 5.000 lượt, seed 2026. XQuAD lấy nhóm `article_id`; MLQA lấy tiêu đề bài gốc từ ID câu hỏi trong tệp dữ liệu chính thức. Mỗi lần lấy giữ toàn bộ câu hỏi của bài cho hai phương pháp. Chênh lệch là micro trung bình theo câu hỏi, CI percentile 95%. Bảng ghi mọi baseline, đánh dấu các baseline đạt mức cao nhất theo metric quan sát được và giữ cả trường hợp đồng hạng. Khoảng là mô tả, chưa hiệu chỉnh nhiều so sánh hoặc việc chọn baseline mạnh nhất sau khi quan sát metric.

Tải archive MLQA từ dự án phát hành. Script đối chiếu SHA-256 của tệp test tiếng Việt. Hai lát MLQA tách theo context và dùng chung 81 tiêu đề bài nguồn. Dùng thư mục đầu ra mới. [Nguồn MLQA chính thức](https://github.com/facebookresearch/MLQA/blob/main/README.md).

```powershell
$run = "evaluation/results/local_followup"
$mlqa = "path/to/MLQA_V1.zip"
New-Item -ItemType Directory $run
python -X utf8 -m evaluation.review_benchmark --views article paragraph stress mlqa --mlqa-zip $mlqa --compare-budget-policies --device cpu --output-dir "$run/main"
python -X utf8 -m evaluation.review_benchmark --views mlqa --mlqa-zip $mlqa --mlqa-skip 1300 --mlqa-contexts 300 --batch-size 12 --threads 3 --compare-budget-policies --device cpu --output-dir "$run/heldout"
python -X utf8 -m evaluation.trace_risk_penalty --output "$run/risk_trace.json"
python -X utf8 -m evaluation.review_natural_relations --output-dir "$run/natural"
python -X utf8 -m evaluation.summarize_budget_sensitivity --run-dir $run --mlqa-zip $mlqa
python -X utf8 -m evaluation.verify_review_evidence "$run/main" --output "$run/main_verification.json"
python -X utf8 -m evaluation.verify_review_evidence "$run/heldout" --output "$run/heldout_verification.json"
python -X utf8 -m unittest discover -s tests -v
```

Script tổng hợp kiểm tra lại cấu hình, corpus, toàn bộ chunk, thứ tự top-5 và lựa chọn context `stop_before_overflow` so với archive ngày 29/11. Verifier độc lập đếm lại các context từ ID chunk đã lưu và tính lại hit một-chunk. Thuộc tính R được kiểm tra bằng unit test mock semantic drop riêng, và được đo trên [24 ca tổng hợp](../data/benchmark/linked_clauses.json) cùng [pilot tự nhiên](../data/benchmark/natural_relations/README.md). Các lệnh trên đánh giá retrieval và bảo toàn bằng chứng.

## Giao thức MiniLM của bản thảo tháng 11

## Dữ liệu

| Bộ dữ liệu | Vai trò | Quy mô |
|---|---|---|
| Pilot | Phát triển và chẩn đoán hành vi | 13 văn bản, 16 câu hỏi retrieval |
| XQuAD tiếng Việt dev | Khảo sát tham số | 233 câu hỏi, 10 bài nguồn |
| XQuAD tiếng Việt test | Báo cáo kết quả | 957 câu hỏi, 38 bài nguồn |

XQuAD có hai cách tổ chức: `paragraph` giữ context gốc; `article` ghép các context cùng title. Hai góc nhìn dùng cùng nội dung và câu hỏi. Split cục bộ tách theo bài nguồn; đây là bản chuyển đổi phục vụ retrieval, không phải giao thức EM/F1 chính thức của XQuAD. Xem [nguồn, giấy phép và nhãn](../data/benchmark/xquad_vi/README.md).

## Pipeline dùng chung

```text
Document → chunker được truyền vào → chunk có document_id/chunk_id
         → MiniLM dùng chung → chỉ mục cosine trong bộ nhớ
Question → embedding dùng chung → top-k → chấm evidence
                                       → prompt → LLM tùy chọn
```

- `src/rag/embedder.py` dùng lại instance MiniLM của chunker.
- `src/rag/retriever.py` xếp hạng trên toàn corpus; khi bằng điểm, giữ thứ tự corpus.
- `src/rag/rag_pipeline.py` điều phối index, retrieve và answer.
- `evaluation/compare_rag.py` chạy hai phương pháp với cùng các thành phần phía sau.
- `evaluation/evaluate_retrieval.py` kiểm tra dữ liệu và chấm evidence.

Gold evidence không tham gia truy xuất hoặc prompt. Không dùng reranker. Query embeddings được tính một lần để chia sẻ giữa hai phương pháp.

## Chạy retrieval

Cài `requirements.txt` cho retrieval hoặc `requirements-gui.txt` nếu cần giao diện. Các lệnh hiện tại không cần LlamaIndex hay Ollama.

Ví dụ đánh giá context gốc, ghi ra thư mục riêng:

```powershell
.\.venv\Scripts\python.exe -X utf8 evaluation/compare_rag.py --documents data/benchmark/xquad_vi/paragraph/test/documents.json --questions data/benchmark/xquad_vi/paragraph/test/questions.json --output-dir evaluation/results/local_paragraph_test
```

Với văn bản ghép dài:

```powershell
.\.venv\Scripts\python.exe -X utf8 evaluation/compare_rag.py --documents data/benchmark/xquad_vi/article/test/documents.json --questions data/benchmark/xquad_vi/article/test/questions.json --output-dir evaluation/results/local_article_test
```

Đổi `test` thành `dev` khi khảo sát tham số. CLI không truyền đường dẫn sử dụng pilot: `data/test_case.json` và `data/benchmark/questions.json`. Luôn chọn output riêng cho mỗi thí nghiệm để giữ được kết quả đối chiếu.

Đầu ra gồm:

| Artifact | Nội dung |
|---|---|
| `rag_comparison.csv` | Metric tổng hợp, số chunk, lượng context và thời gian |
| `rag_comparison.json` | Chunk, ranking, score, prompt, chẩn đoán miss, cấu hình và provenance |
| `rag_statistical_summary.json` | Bootstrap ghép cặp và phân tích nhóm, tạo bằng lệnh dưới đây |

```powershell
.\.venv\Scripts\python.exe -X utf8 evaluation/summarize_rag.py --report evaluation/results/local_paragraph_test/rag_comparison.json --questions data/benchmark/xquad_vi/paragraph/test/questions.json
```

Phép thống kê dùng 5.000 lượt bootstrap theo **bài nguồn**, seed 2026, và khoảng percentile 95%. Các câu hỏi cùng bài có tương quan nên không coi 957 câu là 957 mẫu độc lập.

## Đọc metric

Evidence và chunk được chuẩn hóa Unicode NFC, chữ hoa/thường và khoảng trắng. Một hit yêu cầu **một chunk** trong top-k chứa toàn bộ evidence từ đúng document; hai chunk cộng lại đủ evidence vẫn không được tính hit.

- **Evidence Recall@3/@5:** tỷ lệ câu hỏi có hit trong top-3/top-5.
- **MRR@5:** nghịch đảo hạng hit đầu tiên trong top-5, bằng 0 nếu không hit.
- **Evidence preservation:** tỷ lệ câu hỏi có ít nhất một chunk đủ evidence ở bất kỳ vị trí nào trong corpus.
- **`evidence_split`:** không có chunk nào giữ đủ evidence.
- **`ranking_miss`:** chunk đủ evidence tồn tại nhưng không vào top-5.

`--top-k` phải từ 5 trở lên. Metric vẫn chấm tại mốc 3/5; prompt dùng toàn bộ top-k yêu cầu. Cùng top-k không đồng nghĩa cùng lượng context. Các trường độ dài `words` đếm đơn vị phân cách bằng khoảng trắng, không phải token của mô hình.

## Kết quả MiniLM ngày 16/11/2026

Nguồn chính là [thư mục lần chạy ngày 16/11/2026](../evaluation/results/scientific_paper_current), sử dụng cấu hình đã đóng băng trong [protocol](../evaluation/results/scientific_paper_current/protocol.json).

| Góc nhìn | Phương pháp | Số chunk | Evidence Recall@5 | MRR@5 | Context top-5 TB |
|---|---|---:|---:|---:|---:|
| Context gốc | Max–Min | 583 | 86,94% | 0,7421 | 361,20 |
| Context gốc | Đề xuất | 226 | 91,85% | 0,8057 | 784,05 |
| Ghép dài | Max–Min | 556 | 85,27% | 0,7259 | 386,55 |
| Ghép dài | Đề xuất | 191 | 80,67% | 0,6553 | 975,71 |

Context tính theo đơn vị khoảng trắng, gồm cả phần lặp. Chênh lệch Recall@5 của phương pháp đề xuất so với Max–Min là **+4,91** điểm phần trăm ở context gốc và **−4,60** điểm ở ghép dài. Bài báo trình bày cả hai thiết lập, cùng khoảng bootstrap và phân tích ngân sách context.

| Artifact hiện tại | Công dụng |
|---|---|
| [metrics_verified.csv](../evaluation/results/scientific_paper_current/metrics_verified.csv) | Đối chiếu metric trực tiếp từ ranking đã lưu |
| [Context gốc](../evaluation/results/scientific_paper_current/xquad_vi_paragraph_test/rag_comparison.json) | Ranking và metric chi tiết |
| [Ghép dài](../evaluation/results/scientific_paper_current/xquad_vi_article_test/rag_comparison.json) | Ranking và metric chi tiết |
| [tokenizer_summary.csv](../evaluation/results/scientific_paper_current/tokenizer_summary.csv) | Độ dài token và tỷ lệ vượt giới hạn encoder |
| [budget_summary.csv](../evaluation/results/scientific_paper_current/budget_summary.csv) | Khảo sát trần context trên tiền tố top-5 đã lưu |
| [manuscript_evidence.json](../evaluation/results/scientific_paper_current/manuscript_evidence.json) | Liên kết bản thảo với cấu hình và checksum artifact |

Encoder trong lần chạy có giới hạn 128 model token. Pipeline không chia lại chunk để tránh truncation; tỷ lệ chunk vượt giới hạn không tự cho biết evidence nào bị mất. Phép đo budget chỉ giữ tiền tố gồm các chunk nguyên vẹn trong top-5 đến trước lần vượt trần đầu tiên; không backfill và chưa phải so sánh fixed-budget trên toàn ranking.

Nhãn evidence được suy ra tự động từ đáp án nguồn và có các hạn chế nêu trong tài liệu dữ liệu. Nghiên cứu tham số được thiết kế sau khi kết quả test cũ đã được quan sát; lần chạy mới không thay thế xác nhận trên một corpus độc lập. Các kết quả này không đo chất lượng đáp án LLM hay chứng minh lợi ích nhân quả riêng của luật liên kết câu.

## Khảo sát tham số và tái lập bài báo

Nghiên cứu dev gồm 180 cấu hình, trong đó có 54 bộ trọng số. Tỷ lệ semantic/size 0,5/0,3 có Recall@5 trung bình cao nhất trong nhóm trọng số. Các mức penalty ở tỷ lệ này đồng hạng; giữ 0,6 là lựa chọn giữa các mức đồng hạng. Cấu hình được triển khai không phải cấu hình tốt nhất trong toàn bộ 180 lựa chọn.

Giao thức tham số mô tả lưới thử, ablation, các ngưỡng và hằng số. Cấu hình hoạt động ghi kết quả đối chiếu CLI/GUI với artifact đã chọn. [Giao thức khảo sát](../evaluation/results/parameter_study/protocol.json) · [Cấu hình hoạt động](../evaluation/results/parameter_study/active_configuration.json).

Sau khi model đã có trong cache, có thể chạy lại nghiên cứu dev vào thư mục riêng:

```powershell
.\.venv\Scripts\python.exe -X utf8 evaluation/parameter_sensitivity.py --output-dir evaluation/results/local_parameter_study --threads 4
```

Các tiện ích tái lập hiện có:

| Script | Vai trò và đầu ra |
|---|---|
| `scripts/build_xquad_benchmark.py --offline` | Tạo lại bản chuyển đổi dữ liệu từ nguồn đã lưu; tạo lại cả `review.csv` |
| `scripts/verify_selected_weights.py` | Kiểm tra cấu hình đang chạy với kết quả dev đã lưu; cập nhật `active_configuration.json` |
| `scripts/run_paper_experiments.py` | Tái tạo kết quả test và diagnostics trong `evaluation/results/scientific_paper_current/` |
| `scripts/write_scientific_paper.py` | Sinh lại `BAO_CAO.md` từ artifact thực nghiệm |

Các script ghi vào đường dẫn kết quả đã lưu sẽ cập nhật artifact ở đó. Giữ bản review thủ công riêng với `review.csv` do builder tạo tự động. Tiện ích xuất Word `scripts/build_paper_docx.py` cần môi trường dựng tài liệu và bộ chuyển đổi Office riêng, không thuộc bộ dependency để chạy ứng dụng.

## Sinh câu trả lời tùy chọn

`OllamaClient` mặc định gọi `http://localhost:11434/api/generate`, model `qwen2.5:3b`, temperature 0 và tối đa 512 output token. Cần tự chạy dịch vụ và chuẩn bị model. Thêm `--ollama` vào lệnh benchmark để bật generation; đổi URL bằng `--ollama-url`.

CLI retrieval mặc định không gọi LLM. Một lần chạy test đủ hai phương pháp với `--ollama` phát sinh 1.914 request. Đáp án thật được lưu nhưng chưa tự chấm QA Accuracy, EM/F1 hay hallucination. Interface `LLMClient.generate(prompt)` cho phép thay adapter; khi so sánh, dùng cùng generator và cấu hình cho cả hai phương pháp.

## Kiểm tra và pilot lịch sử

Cài `requirements-benchmark.txt` khi chạy toàn bộ unit test vì suite có adapter LlamaIndex lịch sử:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-benchmark.txt
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
```

`evaluation/evaluate_chunking.py` kiểm tra ràng buộc pilot cũ. Nhãn chỉ mô tả một phần vị trí cắt và liên kết, không phải tập segmentation/dependency đầy đủ. Case `010` có kỳ vọng overlap lịch sử khác cấu hình trọng số hiện tại; nhãn gốc được giữ để truy vết. Khác biệt này được ghi trong phụ lục tham số và `active_configuration.json`, không được đổi nhãn để làm kết quả đạt.

[Thư mục lưu trữ](archive/README.md) giữ tài liệu LlamaIndex, pipeline pilot và kết quả ngày 30/10/2026. Các artifact cũ ở `evaluation/results/xquad_vi_*_test/` dùng cấu hình tham chiếu 0,4/0,4/0,6; chúng không thay thế các bảng test mới trong bài báo.
