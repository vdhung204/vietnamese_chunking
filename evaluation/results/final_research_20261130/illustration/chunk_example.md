# Ví dụ phân đoạn trên cùng một văn bản tiếng Việt

Đoạn Kinh Tế Lượng được lấy từ corpus tự nhiên đã lưu để minh họa kích thước, biên và overlap.
[Học liệu mở VOER](https://www.voer.edu.vn/c/kinh-te-luong/2d2e6a46)

![So sánh biên chunk](chunk_boundaries.svg)

Offset là vị trí ký tự Python, dạng nửa mở. Cột biên ghi điểm kết thúc core. Độ dài đầy đủ gồm overlap và đo bằng content token E5-small. Các điểm tại biên chỉ áp dụng cho hai biến thể Proposed. Điểm trong ngoặc ở nhánh semantic drop chỉ là giá trị tham chiếu của bộ chấm có trọng số. Dấu — dùng cho trường không áp dụng.

| Phương pháp | Chunk | Span đầy đủ | Biên core | Token core | Token đầy đủ | Semantic Score | Size Score | Overlap (câu) | Nhánh |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| Proposed | 1 | [0, 559) | 559 | 146 | 146 | 1.0000 | 0.2600 | 0 | weighted_argmax |
| Proposed | 2 | [211, 1515) | 1515 | 250 | 337 | 0.9747 | 0.1500 | 2 | weighted_argmax |
| Proposed | 3 | [1196, 1833) | 1833 | 77 | 156 | — | — | 2 | document_end |
| Fixed-size 180 + sentence overlap | 1 | [0, 1039) | 1039 | 279 | 278 | — | — | 0 | method_specific |
| Fixed-size 180 + sentence overlap | 2 | [988, 1833) | 1833 | 194 | 207 | — | — | 1 | document_end |
| Max-Min | 1 | [0, 1833) | 1833 | 473 | 472 | — | — | 0 | document_end |
| Paragraph Chunking | 1 | [0, 36) | 36 | 9 | 9 | — | — | 0 | method_specific |
| Paragraph Chunking | 2 | [38, 127) | 127 | 26 | 26 | — | — | 0 | method_specific |
| Paragraph Chunking | 3 | [129, 311) | 311 | 51 | 51 | — | — | 0 | method_specific |
| Paragraph Chunking | 4 | [313, 559) | 559 | 60 | 60 | — | — | 0 | method_specific |
| Paragraph Chunking | 5 | [561, 765) | 765 | 54 | 54 | — | — | 0 | method_specific |
| Paragraph Chunking | 6 | [767, 792) | 792 | 8 | 8 | — | — | 0 | method_specific |
| Paragraph Chunking | 7 | [794, 924) | 924 | 41 | 41 | — | — | 0 | method_specific |
| Paragraph Chunking | 8 | [926, 1039) | 1039 | 30 | 30 | — | — | 0 | method_specific |
| Paragraph Chunking | 9 | [1041, 1289) | 1289 | 61 | 61 | — | — | 0 | method_specific |
| Paragraph Chunking | 10 | [1291, 1515) | 1515 | 56 | 56 | — | — | 0 | method_specific |
| Paragraph Chunking | 11 | [1517, 1564) | 1564 | 13 | 13 | — | — | 0 | method_specific |
| Paragraph Chunking | 12 | [1566, 1833) | 1833 | 64 | 64 | — | — | 0 | document_end |
| Proposed with Fixed Overlap 1 | 1 | [0, 559) | 559 | 146 | 146 | 1.0000 | 0.2600 | 0 | weighted_argmax |
| Proposed with Fixed Overlap 1 | 2 | [413, 1515) | 1515 | 250 | 285 | 0.9747 | 0.1500 | 1 | weighted_argmax |
| Proposed with Fixed Overlap 1 | 3 | [1291, 1833) | 1833 | 77 | 133 | — | — | 1 | document_end |

### Proposed · chunk 1

> Dữ liệu cho nghiên cứu kinh tế lượng
>
> Có ba dạng dữ liệu kinh tế cơ bản: dữ liệu chéo, dữ liệu chuỗi thời gian và dữ liệu bảng. Dữ liệu chéo bao gồm quan sát cho nhiều đơn vị kinh tế ở một thời điểm cho trước. Các đơn vị kinh tế bao gồm các các nhân, các hộ gia đình, các công ty, các tỉnh thành, các quốc gia…
>
> Dữ liệu chuỗi thời gian bao gồm các quan sát trên một đơn vị kinh tế cho trước tại nhiều thời điểm. Ví dụ ta quan sát doanh thu, chi phí quảng cáo, mức lương nhân viên, tốc độ đổi mới công nghệ… ở một công ty trong khoảng thời gian 1990 đến 2002.

### Proposed · chunk 2

Phần lặp từ chunk trước: **Các đơn vị kinh tế bao gồm các các nhân, các hộ gia đình, các công ty, các tỉnh thành, các quốc gia… Dữ liệu chuỗi thời gian bao gồm các quan sát trên một đơn vị kinh tế cho trước tại nhiều thời điểm. Ví dụ ta quan sát doanh thu, chi phí quảng cáo, mức lương nhân viên, tốc độ đổi mới công nghệ… ở một công ty trong khoảng thời gian 1990 đến 2002.**

> Các đơn vị kinh tế bao gồm các các nhân, các hộ gia đình, các công ty, các tỉnh thành, các quốc gia…
>
> Dữ liệu chuỗi thời gian bao gồm các quan sát trên một đơn vị kinh tế cho trước tại nhiều thời điểm. Ví dụ ta quan sát doanh thu, chi phí quảng cáo, mức lương nhân viên, tốc độ đổi mới công nghệ… ở một công ty trong khoảng thời gian 1990 đến 2002. Dữ liệu bảng là sự kết hợp giữa dữ liệu chéo và dữ liệu chuỗi thời gian. Ví dụ với cùng bộ biến số về công ty như ở ví dụ trên, chúng ta thu thập số liệu của nhiều công ty trong cùng một khoảng thời gian. Biến rời rạc hay liên tục
>
> Biến rời rạc là một biến có tập hợp các kết quả có thể đếm được. Ví dụ biến Quy mô hộ gia đình ở ví dụ mục 1.2 là một biến rời rạc. Biến liên tục là biến nhận kết quả một số vô hạn các kết quả. Ví dụ lượng lượng mưa trong một năm ở một địa điểm. Dữ liệu có thể thu thập từ một thí nghiệm có kiểm soát, nói cách khác chúng ta có thể thay đổi một biến số trong điều kiện các biến số khác giữ không đổi. Đây chính là cách bố trí thí nghiệm trong nông học, y khoa và một số ngành khoa học tự nhiên. Đối với kinh tế học nói riêng và khoa học xã hội nói chung, chúng ta rất khó bố trí thí nghiệm có kiểm soát, và sự thực dường như tất cả mọi thứ đều thay đổi nên chúng ta chỉ có thể quan sát hay điều tra để thu thập dữ liệu.

### Proposed · chunk 3

Phần lặp từ chunk trước: **Đây chính là cách bố trí thí nghiệm trong nông học, y khoa và một số ngành khoa học tự nhiên. Đối với kinh tế học nói riêng và khoa học xã hội nói chung, chúng ta rất khó bố trí thí nghiệm có kiểm soát, và sự thực dường như tất cả mọi thứ đều thay đổi nên chúng ta chỉ có thể quan sát hay điều tra để thu thập dữ liệu.**

> Đây chính là cách bố trí thí nghiệm trong nông học, y khoa và một số ngành khoa học tự nhiên. Đối với kinh tế học nói riêng và khoa học xã hội nói chung, chúng ta rất khó bố trí thí nghiệm có kiểm soát, và sự thực dường như tất cả mọi thứ đều thay đổi nên chúng ta chỉ có thể quan sát hay điều tra để thu thập dữ liệu. Vai trò của máy vi tính và phầm mềm chuyên dụng
>
> Vì kinh tế lượng liên quan đến việc xử lý một khối lượng số liệu rất lớn nên chúng ta cần dến sự trợ giúp của máy vi tính và một chương trình hỗ trợ tính toán kinh tế lượng. Hiện nay có rất nhiều phần mềm chuyên dùng cho kinh tế lượng hoặc hỗ trợ xử lý kinh tế lượng.

### Fixed-size 180 + sentence overlap · chunk 1

> Dữ liệu cho nghiên cứu kinh tế lượng
>
> Có ba dạng dữ liệu kinh tế cơ bản: dữ liệu chéo, dữ liệu chuỗi thời gian và dữ liệu bảng. Dữ liệu chéo bao gồm quan sát cho nhiều đơn vị kinh tế ở một thời điểm cho trước. Các đơn vị kinh tế bao gồm các các nhân, các hộ gia đình, các công ty, các tỉnh thành, các quốc gia…
>
> Dữ liệu chuỗi thời gian bao gồm các quan sát trên một đơn vị kinh tế cho trước tại nhiều thời điểm. Ví dụ ta quan sát doanh thu, chi phí quảng cáo, mức lương nhân viên, tốc độ đổi mới công nghệ… ở một công ty trong khoảng thời gian 1990 đến 2002. Dữ liệu bảng là sự kết hợp giữa dữ liệu chéo và dữ liệu chuỗi thời gian. Ví dụ với cùng bộ biến số về công ty như ở ví dụ trên, chúng ta thu thập số liệu của nhiều công ty trong cùng một khoảng thời gian. Biến rời rạc hay liên tục
>
> Biến rời rạc là một biến có tập hợp các kết quả có thể đếm được. Ví dụ biến Quy mô hộ gia đình ở ví dụ mục 1.2 là một biến rời rạc. Biến liên tục là biến nhận kết quả một số vô hạn các kết quả. Ví dụ lượng lượng mưa trong một năm ở một địa điểm.

### Fixed-size 180 + sentence overlap · chunk 2

Phần lặp từ chunk trước: **Ví dụ lượng lượng mưa trong một năm ở một địa điểm.**

> Ví dụ lượng lượng mưa trong một năm ở một địa điểm. Dữ liệu có thể thu thập từ một thí nghiệm có kiểm soát, nói cách khác chúng ta có thể thay đổi một biến số trong điều kiện các biến số khác giữ không đổi. Đây chính là cách bố trí thí nghiệm trong nông học, y khoa và một số ngành khoa học tự nhiên. Đối với kinh tế học nói riêng và khoa học xã hội nói chung, chúng ta rất khó bố trí thí nghiệm có kiểm soát, và sự thực dường như tất cả mọi thứ đều thay đổi nên chúng ta chỉ có thể quan sát hay điều tra để thu thập dữ liệu. Vai trò của máy vi tính và phầm mềm chuyên dụng
>
> Vì kinh tế lượng liên quan đến việc xử lý một khối lượng số liệu rất lớn nên chúng ta cần dến sự trợ giúp của máy vi tính và một chương trình hỗ trợ tính toán kinh tế lượng. Hiện nay có rất nhiều phần mềm chuyên dùng cho kinh tế lượng hoặc hỗ trợ xử lý kinh tế lượng.

### Max-Min · chunk 1

> Dữ liệu cho nghiên cứu kinh tế lượng
>
> Có ba dạng dữ liệu kinh tế cơ bản: dữ liệu chéo, dữ liệu chuỗi thời gian và dữ liệu bảng. Dữ liệu chéo bao gồm quan sát cho nhiều đơn vị kinh tế ở một thời điểm cho trước. Các đơn vị kinh tế bao gồm các các nhân, các hộ gia đình, các công ty, các tỉnh thành, các quốc gia…
>
> Dữ liệu chuỗi thời gian bao gồm các quan sát trên một đơn vị kinh tế cho trước tại nhiều thời điểm. Ví dụ ta quan sát doanh thu, chi phí quảng cáo, mức lương nhân viên, tốc độ đổi mới công nghệ… ở một công ty trong khoảng thời gian 1990 đến 2002. Dữ liệu bảng là sự kết hợp giữa dữ liệu chéo và dữ liệu chuỗi thời gian. Ví dụ với cùng bộ biến số về công ty như ở ví dụ trên, chúng ta thu thập số liệu của nhiều công ty trong cùng một khoảng thời gian. Biến rời rạc hay liên tục
>
> Biến rời rạc là một biến có tập hợp các kết quả có thể đếm được. Ví dụ biến Quy mô hộ gia đình ở ví dụ mục 1.2 là một biến rời rạc. Biến liên tục là biến nhận kết quả một số vô hạn các kết quả. Ví dụ lượng lượng mưa trong một năm ở một địa điểm. Dữ liệu có thể thu thập từ một thí nghiệm có kiểm soát, nói cách khác chúng ta có thể thay đổi một biến số trong điều kiện các biến số khác giữ không đổi. Đây chính là cách bố trí thí nghiệm trong nông học, y khoa và một số ngành khoa học tự nhiên. Đối với kinh tế học nói riêng và khoa học xã hội nói chung, chúng ta rất khó bố trí thí nghiệm có kiểm soát, và sự thực dường như tất cả mọi thứ đều thay đổi nên chúng ta chỉ có thể quan sát hay điều tra để thu thập dữ liệu. Vai trò của máy vi tính và phầm mềm chuyên dụng
>
> Vì kinh tế lượng liên quan đến việc xử lý một khối lượng số liệu rất lớn nên chúng ta cần dến sự trợ giúp của máy vi tính và một chương trình hỗ trợ tính toán kinh tế lượng. Hiện nay có rất nhiều phần mềm chuyên dùng cho kinh tế lượng hoặc hỗ trợ xử lý kinh tế lượng.

### Paragraph Chunking · chunk 1

> Dữ liệu cho nghiên cứu kinh tế lượng

### Paragraph Chunking · chunk 2

> Có ba dạng dữ liệu kinh tế cơ bản: dữ liệu chéo, dữ liệu chuỗi thời gian và dữ liệu bảng.

### Paragraph Chunking · chunk 3

> Dữ liệu chéo bao gồm quan sát cho nhiều đơn vị kinh tế ở một thời điểm cho trước. Các đơn vị kinh tế bao gồm các các nhân, các hộ gia đình, các công ty, các tỉnh thành, các quốc gia…

### Paragraph Chunking · chunk 4

> Dữ liệu chuỗi thời gian bao gồm các quan sát trên một đơn vị kinh tế cho trước tại nhiều thời điểm. Ví dụ ta quan sát doanh thu, chi phí quảng cáo, mức lương nhân viên, tốc độ đổi mới công nghệ… ở một công ty trong khoảng thời gian 1990 đến 2002.

### Paragraph Chunking · chunk 5

> Dữ liệu bảng là sự kết hợp giữa dữ liệu chéo và dữ liệu chuỗi thời gian. Ví dụ với cùng bộ biến số về công ty như ở ví dụ trên, chúng ta thu thập số liệu của nhiều công ty trong cùng một khoảng thời gian.

### Paragraph Chunking · chunk 6

> Biến rời rạc hay liên tục

### Paragraph Chunking · chunk 7

> Biến rời rạc là một biến có tập hợp các kết quả có thể đếm được.Ví dụ biến Quy mô hộ gia đình ở ví dụ mục 1.2 là một biến rời rạc.

### Paragraph Chunking · chunk 8

> Biến liên tục là biến nhận kết quả một số vô hạn các kết quả. Ví dụ lượng lượng mưa trong một năm ở một địa điểm.

### Paragraph Chunking · chunk 9

> Dữ liệu có thể thu thập từ một thí nghiệm có kiểm soát, nói cách khác chúng ta có thể thay đổi một biến số trong điều kiện các biến số khác giữ không đổi. Đây chính là cách bố trí thí nghiệm trong nông học, y khoa và một số ngành khoa học tự nhiên.

### Paragraph Chunking · chunk 10

> Đối với kinh tế học nói riêng và khoa học xã hội nói chung, chúng ta rất khó bố trí thí nghiệm có kiểm soát, và sự thực dường như tất cả mọi thứ đều thay đổi nên chúng ta chỉ có thể quan sát hay điều tra để thu thập dữ liệu.

### Paragraph Chunking · chunk 11

> Vai trò của máy vi tính và phầm mềm chuyên dụng

### Paragraph Chunking · chunk 12

> Vì kinh tế lượng liên quan đến việc xử lý một khối lượng số liệu rất lớn nên chúng ta cần dến sự trợ giúp của máy vi tính và một chương trình hỗ trợ tính toán kinh tế lượng. Hiện nay có rất nhiều phần mềm chuyên dùng cho kinh tế lượng hoặc hỗ trợ xử lý kinh tế lượng.

### Proposed with Fixed Overlap 1 · chunk 1

> Dữ liệu cho nghiên cứu kinh tế lượng
>
> Có ba dạng dữ liệu kinh tế cơ bản: dữ liệu chéo, dữ liệu chuỗi thời gian và dữ liệu bảng. Dữ liệu chéo bao gồm quan sát cho nhiều đơn vị kinh tế ở một thời điểm cho trước. Các đơn vị kinh tế bao gồm các các nhân, các hộ gia đình, các công ty, các tỉnh thành, các quốc gia…
>
> Dữ liệu chuỗi thời gian bao gồm các quan sát trên một đơn vị kinh tế cho trước tại nhiều thời điểm. Ví dụ ta quan sát doanh thu, chi phí quảng cáo, mức lương nhân viên, tốc độ đổi mới công nghệ… ở một công ty trong khoảng thời gian 1990 đến 2002.

### Proposed with Fixed Overlap 1 · chunk 2

Phần lặp từ chunk trước: **Ví dụ ta quan sát doanh thu, chi phí quảng cáo, mức lương nhân viên, tốc độ đổi mới công nghệ… ở một công ty trong khoảng thời gian 1990 đến 2002.**

> Ví dụ ta quan sát doanh thu, chi phí quảng cáo, mức lương nhân viên, tốc độ đổi mới công nghệ… ở một công ty trong khoảng thời gian 1990 đến 2002. Dữ liệu bảng là sự kết hợp giữa dữ liệu chéo và dữ liệu chuỗi thời gian. Ví dụ với cùng bộ biến số về công ty như ở ví dụ trên, chúng ta thu thập số liệu của nhiều công ty trong cùng một khoảng thời gian. Biến rời rạc hay liên tục
>
> Biến rời rạc là một biến có tập hợp các kết quả có thể đếm được. Ví dụ biến Quy mô hộ gia đình ở ví dụ mục 1.2 là một biến rời rạc. Biến liên tục là biến nhận kết quả một số vô hạn các kết quả. Ví dụ lượng lượng mưa trong một năm ở một địa điểm. Dữ liệu có thể thu thập từ một thí nghiệm có kiểm soát, nói cách khác chúng ta có thể thay đổi một biến số trong điều kiện các biến số khác giữ không đổi. Đây chính là cách bố trí thí nghiệm trong nông học, y khoa và một số ngành khoa học tự nhiên. Đối với kinh tế học nói riêng và khoa học xã hội nói chung, chúng ta rất khó bố trí thí nghiệm có kiểm soát, và sự thực dường như tất cả mọi thứ đều thay đổi nên chúng ta chỉ có thể quan sát hay điều tra để thu thập dữ liệu.

### Proposed with Fixed Overlap 1 · chunk 3

Phần lặp từ chunk trước: **Đối với kinh tế học nói riêng và khoa học xã hội nói chung, chúng ta rất khó bố trí thí nghiệm có kiểm soát, và sự thực dường như tất cả mọi thứ đều thay đổi nên chúng ta chỉ có thể quan sát hay điều tra để thu thập dữ liệu.**

> Đối với kinh tế học nói riêng và khoa học xã hội nói chung, chúng ta rất khó bố trí thí nghiệm có kiểm soát, và sự thực dường như tất cả mọi thứ đều thay đổi nên chúng ta chỉ có thể quan sát hay điều tra để thu thập dữ liệu. Vai trò của máy vi tính và phầm mềm chuyên dụng
>
> Vì kinh tế lượng liên quan đến việc xử lý một khối lượng số liệu rất lớn nên chúng ta cần dến sự trợ giúp của máy vi tính và một chương trình hỗ trợ tính toán kinh tế lượng. Hiện nay có rất nhiều phần mềm chuyên dùng cho kinh tế lượng hoặc hỗ trợ xử lý kinh tế lượng.
