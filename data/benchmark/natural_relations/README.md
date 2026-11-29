# Pilot quan hệ tiếng Việt tự nhiên

Bộ chẩn đoán gồm **7 đoạn trích từ 4 tác phẩm nguồn**, với **11 mẫu dương liên câu**, **11 mẫu dương nội câu** và **8 mẫu âm liên câu**. Nguồn được chọn theo khả năng kiểm tra xuất xứ, đa dạng miền và sự hiện diện của các quan hệ diễn giải, điều kiện, nguyên nhân, ngoại lệ hoặc hệ quả. Các đoạn giữ thứ tự và lời văn nguồn, chuẩn hóa khoảng trắng và xuống dòng. Việc chọn đoạn và gán nhãn hoàn tất trước khi chạy ablation trên pilot. Không dùng tín hiệu R, vị trí cắt, kết quả retrieval hoặc độ dài ngưỡng để chọn mẫu. Đây là mẫu thuận tiện, có một lượt gán nhãn và chưa có đánh giá liên chủ thể.

| Tác phẩm | Đoạn trích | Xuất xứ |
|---|---|---|
| Mô hình OSI | Mở đầu và tầng 1–6, một đoạn về khả năng tương tác | [VOER](https://www.voer.edu.vn/m/mo-hinh-osi/d4519686) |
| Kinh Tế Lượng | Phần về dữ liệu nghiên cứu, đến trước mục Excel | [VOER](https://www.voer.edu.vn/c/kinh-te-luong/2d2e6a46) |
| Hiến pháp năm 2013 | Chương II, Điều 14–18 và 19–24, Chương XI, Điều 119–120 | [Chương II](https://vanban.chinhphu.vn/hien-phap-nam-2013/chuong-ii-quyen-con-nguoi-quyen-va-nghia-vu-co-ban-cua-cong-dan-10053009), [Chương XI](https://vanban.chinhphu.vn/hien-phap-nam-2013/chuong-xi-hieu-luc-cua-hien-phap-va-viec-sua-doi-hien-phap-10052985) |
| Bộ luật Dân sự 91/2015/QH13 | Điều 147–148, trang 44 Công báo | [Bản Công báo có chữ ký số](https://vbpl.vn/FileData/TW/Lists/vbpq/Attachments/95942/VanBanGoc_91.2015.QH13.P1.pdf) |

Học liệu được ghi công cho Thư viện Học liệu Mở Việt Nam (VOER) theo điều khoản công bố CC BY 3.0. Các trích đoạn pháp luật dùng làm ngữ liệu ngôn ngữ của các bản ban hành được dẫn nguồn. [Quy định giấy phép của VOER](https://voer.edu.vn/public/content/gioi-thieu), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

## Nhãn và chấm điểm

- [documents.json](documents.json) cố định đoạn trích, URL, vị trí và mã tác phẩm nguồn. Các đoạn cùng tác phẩm chia sẻ cùng `source_work_id`.
- [relations.json](relations.json) lưu hai `evidence_spans` nửa mở theo vị trí ký tự Python trong mỗi đoạn, cùng `evidence_text` để kiểm tra trích dẫn. Mẫu dương có câu hỏi yêu cầu hai phần bằng chứng.
- `relation_boundary` là `null` cho một quan hệ nội câu. Mẫu liên câu ghi `left_end` và `right_start` của hai câu, đối chiếu với underthesea 9.5.0. Khoảng giữa có thể bao gồm số khoản hoặc tiêu đề Điều. Script ghi toàn bộ ranh giới ứng viên của splitter nằm trong khoảng này.
- Mẫu âm là cặp câu gần nhau có cùng chủ đề hoặc nằm ở điểm đổi tiểu mục, với lời giải thích vì sao cặp đó thiếu quan hệ phụ thuộc thuộc các lớp đang gán nhãn. Mẫu âm chỉ dùng báo cáo kích hoạt luật và các vị trí cắt. Câu hỏi retrieval chỉ lấy từ các mẫu dương.
- Tỷ lệ bảo toàn bằng chứng yêu cầu cùng một chunk chứa cả hai span. Báo cáo ranh giới kiểm tra lát cắt **core**. Một lát cắt có thể được bù bởi phần overlap trong chunk dùng để retrieval.

Pilot có chủ đích bao gồm quan hệ bằng tham chiếu, diễn giải và quy tắc pháp lý ngoài các cặp từ nối của heuristic. Các nhãn chỉ bao phủ cặp được chọn. Kết quả không ước lượng độ chính xác của R trên toàn bộ ranh giới tiếng Việt.
