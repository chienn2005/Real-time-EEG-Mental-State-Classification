# Quy trình Tune Mô hình XGBoost bằng Bayesian Optimization (Nested CV)

Tinh chỉnh siêu tham số **XGBoost 3 lớp** (Break, Focus, Relax) bằng **Bayesian Optimization (TPE, Optuna)** với **nested cross-validation** trên data Muse2, theo 4 nguyên tắc: có đối chiếu **Baseline**, **chạy nhanh**, **chống rò rỉ dữ liệu** và **chọn mô hình ổn định**.

- Data: `03_Features_extraction/all_features.csv`, 1 người, 20 session, 18.073 cửa sổ, 36 feature.
- Đơn vị chia dữ liệu luôn là **session** (`session_id`), vì các cửa sổ liền kề chồng nhau 75%.
- Cần cài thêm: `pip install optuna` (thêm vào `requirements.txt`).

---

## Tổng quan luồng thực hiện

```text
[20 session]
   │  Vòng ngoài: 5 fold theo session (đánh giá)
   ▼
Mỗi fold ngoài ──► [Test: 4 session] ─────────────────────────────┐
   └──► [Train: 16 session]                                       │
           (1) Baseline                                           │
           (2) TPE đề xuất tham số ◄──┐                           │
           (3) Vòng trong: GroupKFold 4 + early stopping riêng ───┘ (100 trial)
           (4) Chọn bộ ổn định, hạ learning rate, tìm số cây      │
           (5) Refit trên 16 session                              ▼
                                                  (6) Chấm 4 session test
   ▼
Gộp 5 fold ngoài: Tuned so với Baseline ──► kết luận
   ▼
Chạy lại bước 2–5 trên cả 20 session ──► model realtime
```

Nested CV đánh giá **quy trình tune**, không đánh giá một bộ tham số cụ thể. Mỗi fold ngoài có thể chọn ra tham số khác nhau.

---

## Cấu hình cố định

| Mục | Giá trị |
|---|---|
| Vòng ngoài | `KFold(n_splits=5, shuffle=True, random_state=42)` trên danh sách session, giống `train_xgboost_3-classes.py` |
| Vòng trong | `GroupKFold(n_splits=4)` trên 16 session train của fold ngoài |
| Early stopping | Trong 12 session train của mỗi fold trong, dành 2 session (chọn cố định, seed 42); fit trên 10 session |
| Số cây | `n_estimators=2000`, `early_stopping_rounds=50`, theo `mlogloss` |
| Learning rate khi tìm | Cố định 0.1 |
| Số trial | 100 mỗi fold ngoài, trong đó 20 trial đầu ngẫu nhiên; mỗi fold một study riêng |
| Seed | 42 (sampler, model, cách chọn session) |
| Metric tối ưu | Accuracy trung bình 4 fold trong |
| Metric báo cáo thêm | Std giữa các fold, macro F1, recall từng lớp |
| Thiết bị | `tree_method="hist"`, `device="cuda"` |

## Không gian tìm kiếm

| Tham số | Khoảng | Thang |
|---|---|---|
| `max_depth` | 2 – 6 | số nguyên |
| `min_child_weight` | 1 – 50 | log |
| `gamma` | 0 – 5 | tuyến tính |
| `subsample` | 0.5 – 1.0 | tuyến tính |
| `colsample_bytree` | 0.5 – 1.0 | tuyến tính |
| `reg_alpha` | 0.001 – 10 | log |
| `reg_lambda` | 0.1 – 10 | log |

Không đưa `n_estimators` và `learning_rate` vào không gian tìm. Nếu nhiều bộ tốt nằm sát biên của một khoảng, mở rộng khoảng đó và chạy lại (vẫn chưa đụng test).

---

## Chi tiết từng bước

Bước 1–6 lặp lại độc lập cho **từng fold ngoài**.

### Bước 1: Tách Test của fold ngoài và chốt Baseline
* 4 session test của fold ngoài **không được dùng** cho tới bước 6.
* **Baseline** (25 cây, `max_depth=3`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`) fit trên đủ 16 session train, chấm trên 4 session test cùng lúc ở bước 6.
* Kết quả Baseline qua 5 fold phải khớp gần với 76.05% ± 3.53% đã đo. Lệch nhiều thì kiểm tra lại cách chia.

### Bước 2: Cấu hình tăng tốc và vùng tìm kiếm
* Dùng cấu hình cố định và không gian tìm kiếm ở trên.
* Không cần Pruning: data nhỏ, mỗi trial chạy nhanh, còn các session khó dễ khác nhau nên dễ loại nhầm.

### Bước 3: Chạy Bayesian Optimization ở vòng trong
* Mỗi trial chạy đủ 4 fold trong, **chỉ trên 16 session train**.
* Mỗi fold trong dùng 3 phần tách biệt theo session: **fit (10)**, **early stopping (2)**, **chấm điểm (4)**.
* Mỗi trial ghi lại: tham số, accuracy và `best_iteration` từng fold, macro F1, recall từng lớp.
* Pipeline hiện không có bước tiền xử lý nào cần `fit`. Nếu sau này thêm chuẩn hoá hay chọn feature, chỉ `fit` trên phần fit của từng fold.

### Bước 4: Chọn bộ ổn định, hạ Learning Rate
* Lấy các trial có accuracy ≥ (điểm tốt nhất − std của nó / √4). Trong nhóm đó chọn `max_depth` nhỏ nhất, rồi std nhỏ nhất.
* Hạ `learning_rate` xuống **0.02**, nâng trần `n_estimators` lên 10000, chạy lại vòng trong với early stopping.
* Số cây cuối = **trung vị** `best_iteration` của 4 fold **+ 1** (`best_iteration` đếm từ 0).

> Không dùng lại `best_iteration` của learning rate cũ: learning rate nhỏ hơn cần nhiều cây hơn.

### Bước 5: Refit trên 16 session train
* Dùng tham số đã chọn, `learning_rate=0.02` và số cây ở bước 4. Không thêm số cây dự phòng.
* Không dùng early stopping.

### Bước 6: Chấm Test của fold ngoài
* Chấm **model đã tune** và **Baseline** trên 4 session test.
* Ghi accuracy, macro F1, recall từng lớp, confusion matrix, accuracy từng session, tham số đã chọn.
* Không quay lại sửa tham số hay quy trình dựa trên điểm test.

---

## Tổng hợp và kết luận

Sau 5 fold ngoài, mỗi session được test đúng một lần. Báo cáo trung bình ± std của Tuned và Baseline, chênh lệch từng fold, và confusion matrix gộp.

Gọi `d` là chênh lệch accuracy (Tuned − Baseline) của từng fold ngoài:

| Kết quả | Kết luận |
|---|---|
| `d > 0` ở ít nhất 4/5 fold **và** trung bình `d` > std(`d`) / √5 | Dùng quy trình tune |
| Không đạt điều kiện trên | Chưa coi là cải thiện, giữ Baseline |
| Tham số chọn ra khác nhau nhiều giữa các fold | Ghi nhận là kết quả tune chưa ổn định |
| Điểm test thấp hơn điểm vòng trong quá 2 lần std | Kiểm tra khác biệt giữa các session |

Số báo cáo chính thức là **accuracy trung bình của vòng ngoài**, không phải điểm tốt nhất ở vòng trong.

---

## Model cho realtime (chỉ khi tune được chấp nhận)

1. Chạy lại bước 2–4 trên **cả 20 session**: vòng trong `GroupKFold(n_splits=5)`, mỗi fold fit 14, early stopping 2, chấm 4.
2. Refit trên cả 20 session bằng tham số và số cây vừa chọn.
3. Chuyển `device="cpu"`, lưu dict `{"model", "classes": ['Break', 'Focus', 'Relax'], "feature_cols"}` vào `models_v01/xgboost_real-time_tuned.pkl` (không đè model đang dùng).
4. Đo kích thước và latency trên Pi4, rồi mới đổi `MODEL_PATH` trong `realtime_classify.py`.

Điểm CV của bước này chỉ dùng để chọn tham số, không dùng để báo cáo.

## Lưu kết quả

| File trong `models_v01/tune/` | Nội dung |
|---|---|
| `log_tune.txt` | Toàn bộ log |
| `trials_fold<k>.csv`, `trials_final.csv` | Mọi trial |
| `outer_results.csv` | Điểm Tuned, Baseline và tham số từng fold ngoài |
| `best_params.json` | Tham số, số cây của model cuối |
| `test_report.txt` | Bảng tổng hợp và confusion matrix |

## Giới hạn

- Khối lượng: khoảng 600 trial (5 × 100, cộng 100 cho model cuối), mỗi trial 4–5 lần fit. Nên chạy thử với 5 trial trước.
- Các session này từng được dùng trong những lần đánh giá trước, nên ước lượng không hoàn toàn "mù".
- Data của 1 người, thứ tự trạng thái cố định: tune không giải quyết được việc model có thể học trạng thái mắt hoặc độ trôi theo thời gian.
- Mức tăng từ tune thường nhỏ; thêm ngữ cảnh 10–20 s vào feature là hướng đáng thử tiếp.

---

## Checklist trước khi chạy

- [ ] Mọi phép chia đều theo session.
- [ ] Session test của fold ngoài không xuất hiện trong vòng trong của fold đó.
- [ ] Session early stopping khác session chấm điểm.
- [ ] Mỗi fold ngoài có study Optuna riêng.
- [ ] Baseline chạy trên đúng các fold ngoài và cùng metric.
- [ ] Đã bật `tree_method="hist"`, `device="cuda"`.
- [ ] Đã CV lại sau khi hạ `learning_rate` và lấy trung vị `best_iteration` + 1.
