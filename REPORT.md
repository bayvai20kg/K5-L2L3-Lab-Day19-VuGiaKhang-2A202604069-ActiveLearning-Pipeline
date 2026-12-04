# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (cấu hình chuẩn: 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, `optimizer=AdamW`, `lr0=0.001`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh trong `data/test/images/` (đã chốt với SHA-256 `9487eda0fe40dbb77eca6220e621c2b19c50ebf624feff7451b62b547e62d5b7`), tổng 94 box gồm `car`: 82, `truck`: 5, `pedestrian`: 7.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng `python tools/al.py init --seed 42` để lấy ngẫu nhiên có phân tầng 20 ảnh trải đều qua các đoạn ghi trong `data/pool/images/`, đảm bảo các ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Cách này giúp tập train ban đầu đa dạng bối cảnh ánh sáng, mật độ xe và xuất hiện đủ cả 3 lớp (`car`: 33, `truck`: 2, `pedestrian`: 5).
- **Quy ước tôi tự thêm khi gán nhãn:**
  - Áp dụng chặt `docs/GUIDELINE.md`: xe pickup thùng thấp tiêu chuẩn (kể cả có giá nóc như ở `d19_037.jpg`, `d19_220.jpg`) gán `car`; chỉ gán `truck` cho xe tải thùng kín/chuyên dụng (`d19_024.jpg`, `d19_070.jpg`, `d19_168.jpg`, `d19_253.jpg`, `d19_272.jpg`).
  - Bỏ qua rơ-moóc đứng riêng hoặc kéo theo xe (`d19_220.jpg`, `d19_007.jpg`, `d19_047.jpg`), xe buýt/shuttle (`d19_084.jpg`, `d19_156.jpg`), người đang đạp xe (`d19_253.jpg`), thùng rác (`d19_267.jpg`, `d19_012.jpg`), biển báo và nắp capo xe ghi hình (`d19_272.jpg`, `d19_007.jpg`).

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.775 | 0.867 | 0.904 | 0.885 | 0.950 | 0.440 | 0.937 |
| round0 | 20 | 0.912 | 0.933 | 0.894 | 0.913 | 0.984 | 0.900 | 0.852 |
| round1 | 35 | 0.844 | 0.857 | 0.894 | 0.875 | 0.956 | 0.723 | 0.852 |
| round2 | 50 | 0.911 | 0.915 | 0.915 | 0.915 | 0.973 | 0.911 | 0.848 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 56 / 0 / 2 / 1 / 4 | `d19_086.jpg` (uncertainty 0.9090): có xe van chở hàng thân kín và nhiều xe xa/gần kích thước nhỏ, model phân vân giữa `car` và `truck`. |
| round2 | 15 / 15 | 43 / 0 / 0 / 0 / 3 | `d19_088.jpg` (0.7167) và `d19_192.jpg` (0.7111): nhiều xe nối đuôi nhau, xe SUV/van dễ bị dự đoán trùng hai lớp `car`/`truck` cùng một vật. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Sau 2 vòng active learning (50 ảnh train), `mAP50` tăng từ `0.775` (baseline) lên `0.911`, `Precision` tăng từ `0.867` lên `0.915`, `Recall` tăng từ `0.904` lên `0.915`, `F1` tăng từ `0.885` lên `0.915`.
- **Lớp cải thiện nhiều nhất và kém nhất:**
  - Cải thiện nhiều nhất là **`truck`**: AP50 tăng mạnh từ `0.440` (baseline, có 10 FP) lên `0.911` (`round2`, FP = 0). Nguyên nhân là COCO mặc định gán cả xe pickup và rơ-moóc là `truck`, trong khi sau khi train theo guideline của lab, model bỏ được các nhận nhầm đó.
  - Kém nhất là **`pedestrian`**: AP50 giảm nhẹ từ `0.937` (baseline) xuống `0.848` (`round2`). Nguyên nhân là số lượng nhãn `pedestrian` trong tập train rất ít (chỉ 5 box ở `round0`, 2 ở `round1`, 5 ở `round2`), khi fine-tune đầu phát hiện trên tập nhỏ thiên về `car`, model dễ mất độ nhạy với người đi bộ kích thước nhỏ hoặc ở vùng tối.
- **Lỗi theo ID ảnh (trên `round2`):**
  - **Bỏ sót (FN = 8 tổng, gồm `car` 5, `truck` 1, `pedestrian` 2):**
    - `d19_168.jpg`: bỏ sót `truck` (`x1=73.3, y1=148.4, x2=138.8, y2=190.7`). Giả thuyết: xe tải nằm ngay phía sau và bị xe con trắng che khuất phần lớn thân dưới nên IoU/confidence không đạt ngưỡng.
    - `d19_266.jpg`: bỏ sót `pedestrian` (`x1=279.2, y1=146.4, x2=299.7, y2=189.8` và `310.7..323.5`). Giả thuyết: người đứng sát xe SUV tối màu trong vùng bóng râm và tập train có quá ít mẫu người tương tự.
  - **Nhận nhầm (FP = 8 tổng, gồm `car` 6, `truck` 0, `pedestrian` 2):**
    - `d19_024.jpg`: dự đoán nhầm `car` (`conf=0.4732`, `x1=114.7, y1=146.9, x2=145.5, y2=168.7`) lên phần đầu cabin của chiếc box truck đã được gán `truck`. Giả thuyết: phần đầu xe tải có hình dạng giống đầu xe con/van khi nhìn từ phía trước.
    - `d19_070.jpg`: dự đoán nhầm `car` (`conf=0.2793`, `x1=328.6..478.5`) trùng lên xe tải chuyên dụng `truck`. Giả thuyết: xe utility pickup có phần cabin giống xe bán tải (`car`) nên model vẫn sinh box `car` với độ tin cậy thấp (0.28).
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0:** Vòng 0 chọn đều theo thời gian nên có nhiều ảnh thoáng, ít xe (5/20 ảnh có 0 box). Ngược lại, ảnh model chọn ở `round1` và `round2` tập trung vào các khung hình đông xe, có xe bị che khuất, xe kích thước nhỏ gần ngưỡng 16 px, hoặc xe van/SUV dễ nhầm giữa `car` và `truck`.

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ ba đoạn ghi:** Bộ test nhỏ (đặc biệt `truck` chỉ có 5 box và `pedestrian` chỉ có 7 box), nên chỉ cần sai lệch 1-2 box đã làm AP50 của `truck` hay `pedestrian` biến động mạnh (như `truck` tụt xuống `0.723` ở `round1` rồi tăng lại `0.911` ở `round2`). Ba đoạn ghi cũng không đại diện hết mọi điều kiện thời tiết, ban đêm hay góc nhìn khác.
- **Điểm dừng và hướng tiếp theo:** Tôi dừng ở `round2` (50 ảnh train) vì đã hoàn thành đủ các vòng bắt buộc, đạt `mAP50 = 0.911` và `F1 = 0.915`. Nếu có thêm hai giờ, tôi sẽ thực hiện tiếp `round3` (tập trung bổ sung thêm ảnh có `pedestrian` và `truck` từ pool để cân bằng lớp), đồng thời kiểm tra lại các ảnh bị bỏ sót ở vùng tối và thử `yolo26s.pt` để so sánh.
