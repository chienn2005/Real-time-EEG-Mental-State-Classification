# Pipeline phân loại EEG Focus / Break / Relax (Muse2)

```text
00_MUSE2_data-EEG      CSV thô: TP9, AF7, AF8, TP10 (256 Hz)
   │  signal_processing.py
02_preprocessed_eeg_data      *_filtered.csv: AF7_TP9, AF8_TP10
   │  feature_extraction.py + features.py
03_Features_extraction/all_features.csv      36 feature + label + session_id
   │  train_xgboost_3-classes.py | train_DT_RF.py      (nhánh phụ: train_XGBoost.py → models_v01/)
models_v01/xgboost_real-time_tuned.pkl      (từ tune_xgboost.py)
   │  realtime_classify.py
Dự đoán real-time qua LSL
```

## 1. Dữ liệu

- Muse2, 1 người, 20 session, mỗi session khoảng 15 phút, 18.073 cửa sổ.
- Kênh hiệu: `AF7 − TP9` (trái), `AF8 − TP10` (phải).

| Thời gian | Nhãn          | Trạng thái mắt |
| ---------- | -------------- | ----------------- |
| 0–300 s   | Relax          | Nhắm             |
| 300–600 s | Break          | Mở               |
| Từ 600 s  | Focus (N-back) | Mở               |

## 2. Tiền xử lý

[signal_processing.py](signal_processing.py), áp dụng riêng cho từng kênh hiệu:

```text
CSV thô (TP9, AF7, AF8, TP10)
   │  AF7 − TP9, AF8 − TP10
   │  cắt khối 1 s (256 mẫu), bỏ phần dư cuối file
   │  DC blocking (α = 0.99)
   │  Notch 60 Hz (Q=12)
   │  Notch 50 Hz (Q=5)
   │  Notch 25 Hz (Q=10)
   │  Butterworth bandpass bậc 3, 1–50 Hz
*_filtered.csv (AF7_TP9, AF8_TP10)
```

Trạng thái filter được giữ giữa các khối. Real-time dùng cùng chuỗi lọc (`create_filter_chain`).

## 3. Trích feature

Cửa sổ 4 s, bước 1 s. Nhãn lấy theo thời điểm bắt đầu cửa sổ. Welch `nperseg=256`.

| Nhóm (mỗi kênh)                                        | Số lượng  |
| --------------------------------------------------------- | ------------ |
| Công suất gộp: delta+theta, alpha, beta+gamma          | 3            |
| Công suất chuẩn hoá: delta, theta, alpha, beta, gamma | 5            |
| Tỉ số: θ/α, θ/β, β/α, β/γ, α/γ                | 5            |
| Thống kê: std, range                                    | 2            |
| z-ratio, slow/fast ratio                                  | 2            |
| Spectral entropy                                          | 1            |
| **Tổng: 18 × 2 kênh**                            | **36** |

## 4. Train và đánh giá

Model: XGBoost, Decision Tree, Random Forest (3 lớp: Break, Focus, Relax).

Data của 1 người nên chỉ có 2 protocol:

| Protocol | Cách chia | XGBoost | DT, RF |
|---|---|---|---|
| Session-dependent | Trộn cửa sổ của mọi session | StratifiedKFold 5 | StratifiedKFold 5 |
| Session-independent | Session test không có trong train | KFold 5 theo session | GroupKFold 5 |

Model cuối train trên toàn bộ data.

XGBoost: `n_estimators=25, max_depth=3, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42` (theo cấu hình paper Aci2019).

## 5. Kết quả XGBoost

| Accuracy            | 3 lớp          |
| ------------------- | --------------- |
| Session-dependent   | 78.64% ± 0.27% |
| Session-independent | 76.05% ± 3.53% |

Cấu hình cũ (300 cây, depth 6) đạt cao hơn: 3 lớp 85.82% / 78.43% (dependent / independent). Số này đo bằng script cũ, session-independent là Leave-One-Session-Out nên không so trực tiếp.

### Tune hyperparameter: [tune_xgboost.py](tune_xgboost.py)

Chi tiết quy trình: [tune-xgb_workflow.md](tune-xgb_workflow.md).

```text
20 session → vòng ngoài: 5 fold theo session (giống baseline)
   │  16 session train → vòng trong: GroupKFold 4 (fit 10, early stopping 2, chấm 4)
   │  Optuna TPE, 100 trial (20 ngẫu nhiên đầu)
   │  chọn bộ ổn định → learning_rate 0.02, số cây = trung vị best_iteration + 1
   │  refit 16 session → chấm 4 session test
Gộp 5 fold → so với baseline → tune lại trên 20 session → model
```

Tìm 7 tham số: `max_depth` 2–6, `min_child_weight` 1–50, `gamma` 0–5, `subsample` và `colsample_bytree` 0.5–1.0, `reg_alpha` 0.001–10, `reg_lambda` 0.1–10.

Kết quả session-independent (vòng ngoài, chạy ngày 27/11/2026):

| Metric | Baseline (25 cây, depth 3) | Tuned |
|---|---|---|
| Accuracy | 76.05% ± 3.53% | **78.08% ± 2.62%** |
| Macro F1 | 75.83% ± 3.67% | 77.93% ± 2.71% |
| Recall Break | 63.93% | 67.68% |
| Recall Focus | 78.26% | 79.83% |
| Recall Relax | 85.93% | 86.70% |

- Tuned hơn baseline ở 5/5 fold (+0.86 đến +3.31 điểm), trung bình +2.03, sai số chuẩn 0.47: đạt điều kiện nhận.
- Mọi fold chọn `max_depth=2` (biên dưới của khoảng tìm); các tham số còn lại khác nhau giữa các fold.
- Model cuối: 565 cây, `max_depth=2`, `learning_rate=0.02`, `min_child_weight=2.05`, `gamma=1.52`, `subsample=0.76`, `colsample_bytree=0.72`, `reg_alpha=0.015`, `reg_lambda=1.67`.
- `models_v01/xgboost_real-time_tuned.pkl` nặng khoảng 1.5 MB (model chưa tune: khoảng 100 KB), đang được realtime dùng; chưa đo latency trên Pi4.
- Điểm CV 77.83% khi tune model cuối chỉ để chọn tham số, không dùng để báo cáo.
- Log và kết quả: [models_v01/tune/log_tune.txt](models_v01/tune/log_tune.txt)

### Biến thể ghép 64 cửa sổ: [train_XGBoost.py](train_XGBoost.py)

Theo cách của paper Aci2019, train trên GPU (CUDA), đầu vào là `all_features.csv`.

- Mỗi mẫu: 64 cửa sổ liên tiếp (bước 2), khoảng 67 s tín hiệu, 2304 feature.
- XGBoost 25 cây, depth 3, learning_rate 0.1, subsample 0.8, colsample_bytree 0.8.
- 5 fold: session-independent chia theo session (`sesssion_ind = True`), session-dependent dùng StratifiedKFold (`False`).

| Protocol | Test accuracy |
|---|---|
| Session-dependent | 94.15% ± 0.72% |
| Session-independent | 91.53% ± 3.22% |

- Không so trực tiếp với bảng trên vì độ dài mẫu khác (session test giống nhau).
- Session-dependent bị rò rỉ nặng: các mẫu liền kề chồng khoảng 97%.
- Mẫu dài có thể giúp model nhận ra vị trí trong phiên (độ trôi) thay vì trạng thái.
- Model lưu là fold có test accuracy cao nhất, trong `models_v01/`; không dùng được cho real-time.
- Log: [models_v01/log_train_XGBoost.txt](models_v01/log_train_XGBoost.txt)

## 6. Real-time

[realtime_classify.py](realtime_classify.py), model `models_v01/xgboost_real-time_tuned.pkl` (XGBoost 3 lớp, đã tune):

```text
Muse2 → muselsl stream → LSL
   │  AF7 − TP9, AF8 − TP10
   │  chuỗi lọc như mục 2
   │  cửa sổ 4 s, bước 1 s → 36 feature
   │  XGBoost → xác suất 3 lớp
   │  trung bình 3 dự đoán gần nhất (SMOOTH_N)
   │  đổi nhãn khi xác suất trung bình > 0.6 (SWITCH_PROBA), không thì giữ nhãn cũ
Terminal: nhãn, xác suất, lịch sử, latency
```

- Dự đoán đầu tiên sau 4 s; khi chưa có nhãn cũ thì lấy lớp có xác suất cao nhất.
- Thanh xác suất là giá trị trung bình, nên có thể khác nhãn đang giữ.
- Mất tín hiệu quá 3 s (`STALE_SEC`): hiện cảnh báo, xoá nhãn và lịch sử. Khi có lại, reset buffer và bộ lọc, chờ thêm 4 s.
- Mã nhãn: Relax = 0, Break = 1, Focus = 2.
- Màn hình: 3 thanh xác suất, mã trạng thái cỡ lớn và tên trạng thái bên phải (kèm "đang giữ" khi chưa vượt ngưỡng), lịch sử 12 dự đoán dạng B/F/R, latency.
- Log: mỗi lần chạy lưu `logs/realtime/realtime_<ngày>_<giờ>.csv` gồm `time`, xác suất trung bình 3 lớp, `label`, `held` (không đưa lên git).

Chạy (`muselsl` cài riêng, không có trong `requirements.txt`):

```bash
muselsl stream --backend bleak      # terminal 1
python realtime_classify.py         # terminal 2
```

Các giá trị 3 và 0.6 là điểm khởi đầu, chưa được tối ưu hay kiểm chứng trên Muse2 thật.

## 7. Cách chạy

Chạy từ thư mục gốc:

```bash
python signal_processing.py
python feature_extraction.py
python train_xgboost_3-classes.py
python train_DT_RF.py
python train_XGBoost.py          # biến thể 64 cửa sổ, cần GPU
python tune_xgboost.py           # tune, cần GPU và optuna, khoảng 15 phút
python realtime_classify.py
```

Đường dẫn được ghi cứng trong code. [signal_processing.py](signal_processing.py) hiện trỏ tới `05_data_test` → `06_features_test`; để xử lý data train, đổi thành `00_MUSE2_data-EEG` → `02_preprocessed_eeg_data`.

## 8. Hạn chế

- Data của 1 người: kết quả không cho biết model dùng được cho người khác.
- Cửa sổ chồng 75% nên kết quả session-dependent bị rò rỉ train/test. Dùng session-independent làm số chính.
- Thứ tự nhãn cố định theo thời gian, và Relax trùng với nhắm mắt: model có thể học trạng thái mắt hoặc độ trôi tín hiệu.
- Tham số cuối của DT/RF được chọn và đánh giá trên cùng tập cross-validation.
