# Vietnamese Chunking Lab

**Dự án NLP cá nhân của Vương Đức Hùng** · Python · Sentence Transformers · NumPy · Streamlit · Ollama

Một hệ thống hỏi đáp có thể tìm đúng tài liệu nhưng vẫn bỏ sót câu giải thích nếu hai câu liên quan bị tách sang hai đoạn khác nhau. Tôi xây dựng Vietnamese Chunking Lab để khảo sát vấn đề này trên văn bản tiếng Việt. Dự án gồm thuật toán chọn điểm cắt theo ngữ nghĩa, ứng dụng hỏi đáp cho phép xem lại từng đoạn nguồn và bộ thực nghiệm đo lượng bằng chứng truy xuất được trong giới hạn 400 hoặc 800 token.

[Xem ví dụ phân đoạn](evaluation/results/final_research_20261130/illustration/chunk_example.md) · [Kết quả thực nghiệm](FINAL_RESEARCH_SUMMARY.md) · [Báo cáo PDF](final_report.pdf)

## Những phần tôi xây dựng

- **Thuật toán phân đoạn tiếng Việt.** Tôi dùng embedding của các câu lân cận để phát hiện vị trí chuyển chủ đề, rồi kết hợp tín hiệu này với độ dài mục tiêu để chọn điểm cắt. Tại mỗi điểm cắt, thuật toán dùng độ tương đồng giữa hai câu sát biên để quyết định lặp lại từ 0 đến 2 câu ở đầu đoạn tiếp theo. [Mã nguồn thuật toán](src/semantic_chunker.py)
- **Ứng dụng hỏi đáp trên tài liệu.** Người dùng dán văn bản, chọn thuật toán, xem các đoạn đã tạo rồi đặt câu hỏi. Hệ thống mã hóa câu hỏi, xếp hạng đoạn bằng độ tương đồng cosine và chuyển các đoạn tìm được cho Qwen qua Ollama. Giao diện hiển thị cả câu trả lời lẫn văn bản nguồn để người dùng kiểm tra. [Pipeline truy xuất](src/rag) · [Ứng dụng Streamlit](streamlit_app.py)
- **Bộ đánh giá truy xuất.** Tôi so sánh phương pháp đề xuất với 5 phương pháp đối chứng và 5 biến thể để đo đóng góp của từng thành phần. Các phương pháp dùng chung bộ mã hóa E5-small và bộ truy xuất. Kết quả lưu đến từng câu hỏi, kèm các đoạn được chọn và khoảng tin cậy tính bằng bootstrap theo bài nguồn. [Mã chạy thực nghiệm](evaluation/review_benchmark.py) · [Cấu hình thực nghiệm](evaluation/configs/final_e5_small_underthesea.json)

## Kết quả và bài học thiết kế

Trên **957 câu hỏi XQuAD tiếng Việt**, cách tổ chức văn bản đầu vào ảnh hưởng rõ đến kết quả. Bảng dưới ghi tỷ lệ câu hỏi mà hệ thống lấy được ít nhất một đoạn chứa **trọn bằng chứng từ đúng tài liệu**, với ngân sách 800 token và chính sách bỏ qua các đoạn vượt phần ngân sách còn lại.

| Cách tổ chức cùng một tập XQuAD | Thuật toán đề xuất | Đối chứng tốt nhất |
|---|---:|---|
| Mỗi đoạn văn gốc là một tài liệu | 96,97% | 96,87% · Chia theo độ dài mục tiêu 180 từ |
| Ghép các đoạn cùng bài thành một tài liệu | 92,69% | 96,55% · Tách theo đoạn văn gốc |

Ở cấp đoạn văn, hai phương pháp cho kết quả gần nhau. Ở cấp bài viết, việc giữ ranh giới đoạn do tác giả đặt cho kết quả cao nhất. Một phát hiện khác đến từ phép thử tắt phần lặp giữa các đoạn (*overlap*). Biến thể này đạt tỷ lệ truy xuất đủ bằng chứng cao hơn trong cả **16/16 tổ hợp** trên XQuAD và MLQA. Khi số token đưa vào mô hình bị giới hạn, mỗi câu lặp lại cũng chiếm chỗ của một câu khác. [Bảng kết quả, khoảng tin cậy và phân tích overlap](FINAL_RESEARCH_SUMMARY.md)

## Chạy demo

Từ thư mục gốc của dự án, chạy các lệnh sau trong PowerShell. Môi trường đã dùng là Windows và Python 3.13.5.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-gui.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Mở [localhost:8501](http://localhost:8501), dán một bài viết tiếng Việt, chọn **Ours** và nhấn **Chia đoạn và tạo chỉ mục**. Chuyển sang **Max–Min** rồi tạo lại chỉ mục để xem hai thuật toán cắt cùng bài viết ở đâu. Demo tải MiniLM trong lần tạo chỉ mục đầu tiên.

Sau khi tạo chỉ mục, mở thẻ **Hỏi đáp RAG**, nhập câu hỏi và chọn số đoạn **Top-k**. Bấm **Chỉ truy xuất** để xem các đoạn liên quan và điểm cosine, hoặc **Trả lời bằng Qwen** để sinh câu trả lời từ các đoạn đó. Chế độ trả lời dùng `qwen2.5:3b` qua Ollama cục bộ. Nếu máy chưa có model, tải bằng `ollama pull qwen2.5:3b`.

**Dữ liệu và ghi công.** Thực nghiệm sử dụng XQuAD tiếng Việt (CC BY-SA 4.0) và MLQA tiếng Việt (CC BY-SA 3.0). Phương pháp đối chứng Max–Min dựa trên công trình của Kiss, Nagy và Szilágyi (2025). [Dữ liệu XQuAD](data/benchmark/xquad_vi/README.md) · [Nguồn MLQA](https://github.com/facebookresearch/MLQA) · [Tài liệu phương pháp](docs/METHOD.md)
