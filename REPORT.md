# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO), dùng chung cho cả ba vòng. Cấu hình train: 50 epoch, ảnh 640, batch 8, `freeze=23`, AdamW, seed 19, chạy trên CPU 
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh test, tổng 165 box gồm 140 `car`, 11 `truck`, 14 `pedestrian`. Hai lớp `truck` và `pedestrian` có rất ít box nên AP50 của chúng dao động mạnh.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.366 | 0.786 | 0.467 | 0.586 | 0.532 | 0.198 | 0.369 |
| round0 | 20 | 0.523 | 0.806 | 0.630 | 0.707 | 0.705 | 0.431 | 0.433 |
| round1 | 35 | 0.546 | 0.795 | 0.636 | 0.707 | 0.706 | 0.509 | 0.422 |
| round2 | 50 | 0.468 | 0.832 | 0.600 | 0.697 | 0.659 | 0.391 | 0.354 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

Mọi vòng được đo trên cùng bộ test 30 ảnh (mã băm test không đổi). Điểm cao nhất là round1 (mAP50 0,546); model cuối round2 thấp hơn round1 0,078 điểm.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 71 / 6 / 3 / 7 / 8 | `d19_030` (độ bất định 0,943, hạng 1, 10 box), `d19_085` (0,931, 17 box), `d19_119` (0,931, 10 box). Cả ba có nhiều box dự đoán với độ tin cậy lẫn lộn quanh 0,5 (riêng `d19_085` có 17 box từ mức 0,05), nên nhiều khả năng là cảnh đông xe, xe nhỏ ở xa hoặc bị che, nơi model do dự giữa xe và nền |
| round2 | 15 / 15 | 58 / 3 / 1 / 11 / 11 | `d19_127` (độ bất định 0,944, 8 box), `d19_093` (0,913, 16 box), `d19_020` (0,874). Cả ba ảnh sau khi duyệt đều có `truck` (2, 2 và 1 box), nên nhiều khả năng model phân vân giữa `car` và `truck`. `d19_263` (0,882) chỉ có `car` nên khả năng là xe nhỏ hoặc ở xa. |

Cả hai vòng đều duyệt hết ảnh được chọn (khớp với `images_per_round` trong `metrics.json`: 20, 15, 15 ảnh, tổng 50 ảnh train).

Ở round1, 15 ảnh được chọn có độ bất định trung bình 0,901 so với 0,597 của cả pool (238 ảnh) và nằm gần đầu bảng (hạng 1, 3, 4, 7, 8…). Ở round2, 15 ảnh được chọn có độ bất định trung bình 0,768, cao hơn rõ so với trung bình 0,552 của 223 ảnh còn lại trong pool. Thứ hạng của ảnh được chọn là 1, 3, 7, 9, 20, 35 và thấp hơn (không phải 15 ảnh đầu bảng), nên model còn lọc theo khoảng cách thời gian hoặc độ trùng hình như README mô tả; ví dụ `d19_208` đứng hạng 2 nhưng không được chọn. 

Nhận xét từ số box: ở round1, 17 trong 88 box gợi ý (khoảng 19%) phải chỉnh, đổi lớp hoặc xóa, và phải thêm 7 box model bỏ sót. Ở round2 con số tương ứng là 15 trong 73 box (khoảng 21%) và thêm 11 box. Như vậy nhãn gợi ý vẫn sai ở mức một trên năm box, cả theo hướng dự đoán thừa (box bị xóa) lẫn bỏ sót (box phải thêm), và số box phải thêm tăng ở round2. Việc có 3 box đổi lớp ở round1 và 1 ở round2 cho thấy model còn nhầm giữa các lớp, nhiều khả năng giữa `car` và `truck`. 

## 4. Phân tích

- **So sánh model sau train với baseline COCO**: mọi vòng đều hơn baseline về mAP50 (0,366). Round0 tăng 0,157, round1 tăng 0,180 và round2 tăng 0,102. Với model cuối round2: `car` 0,532 lên 0,659 (+0,127), `truck` 0,198 lên 0,391 (+0,193), `pedestrian` 0,369 xuống 0,354 (−0,015). Precision của round2 cao nhất (0,832) nhưng recall (0,600) thấp hơn round0 và round1.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?** `truck` cải thiện nhiều nhất, lên 0,509 ở round1 (+0,311 so với baseline), vì COCO không tách lớp này theo cách bài định nghĩa và nhãn của bạn dạy lại được. `pedestrian` kém nhất: tốt nhất ở round0 (0,433) rồi giảm dần, và ở round2 thấp hơn baseline. Một nguyên nhân đáng nghi: 15 ảnh round2 chỉ chứa 1 `pedestrian` (so với 63 `car` và 9 `truck` trong nhãn đã duyệt), nên vòng này gần như không thêm mẫu người. Tuy vậy test chỉ có 14 `pedestrian` và 11 `truck`, nên mỗi box đúng hoặc sai làm AP đổi khoảng 7 đến 9 điểm phần trăm; đây là giả thuyết, chưa phải kết luận.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm, kèm giả thuyết): số liệu `metrics.json` cho thấy `car` bỏ sót 51 trong 140 box, `pedestrian` bỏ sót 10 trong 14 box và `truck` nhận nhầm 7 box. Hai ví dụ cụ thể từ `preview.jpg` và `test_predictions.csv` của round2:
  - **Bỏ sót, ảnh `d19_145`:** model chỉ dự đoán hai `car` (0,86 và 0,82) trong khi nhãn test còn một chiếc ô tô sẫm màu nhỏ ở giữa đường (khoảng 15×15 pixel, nằm trong bóng cây) và một xe sát chiếc xe trắng bên trái, đều không có box đỏ. Giả thuyết: vật nhỏ, ở xa, tương phản thấp trong vùng tối, và ảnh 480×300 phóng lên 640 vẫn chưa đủ chi tiết; `d19_024` cũng có một xe nhỏ màu xám ở giữa bị bỏ sót tương tự.
  - **Nhận nhầm, ảnh `d19_253`:** model đưa ra `pedestrian` độ tin cậy 0,61 ở mép phải, trùng với người đang ngồi trên xe đạp (có thể thấy bánh xe màu vàng bên dưới). Giả thuyết: model học hình dáng người nhưng chưa phân biệt được người đi xe với người đi bộ, vì tập train chỉ có rất ít `pedestrian` (round2 chỉ có 1 box). 
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Về số liệu, ảnh model chọn có độ bất định trung bình 0,901 (round1) và 0,768 (round2), so với 0,597 và 0,552 của cả pool, và 7 trong 15 ảnh có `truck` (nhãn round2 có 9 `truck` nhưng chỉ 1 `pedestrian`). Vậy model chọn ảnh mơ hồ, nhiều xe và hay có xe tải, trong khi tôi chọn vòng 0 để 【mô tả tiêu chí của bạn】. Một hệ quả là cách chọn theo độ bất định không bảo đảm có thêm người đi bộ. 

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi** chỉ có 165 box, trong đó `truck` 11 và `pedestrian` 14, nên chênh vài điểm giữa các vòng có thể chỉ là nhiễu lấy mẫu. Ba đoạn ghi cũng không đại diện cho mọi cảnh, nên kết quả không nên suy rộng ra các điều kiện khác (đêm, mưa, đường khác). Mức giảm từ round1 xuống round2 (−0,078) vì thế chưa chứng minh được rằng thêm ảnh làm model tệ đi. Tôi cũng chỉ chạy một seed (19) cho mỗi vòng.
- **Tôi dừng ở round2**, vì đã làm đủ yêu cầu. Tệp `scores.csv` của round2 vẫn chọn được 15 ảnh cho round3 (`selected_for` = round3), nên không phải model hết ảnh để chọn. Các ảnh đó có độ bất định trung bình 0,574, thấp hơn 0,768 của đợt chọn cho round2, nghĩa là model đã bớt phân vân, nhưng điểm test round2 lại giảm, nên chưa nói được round3 có giúp hay không. Nếu có thêm hai giờ, tôi sẽ chạy thêm vài seed cho round1 và round2 để biết mức nhiễu