# Triển khai Muse 2 → Raspberry Pi 4

Hướng dẫn cài đặt và các vấn đề đã gặp khi chạy pipeline EEG realtime (Muse 2 → LSL → classifier) trên **Raspberry Pi 4**.

## Tổng quan

```
Muse 2 (EEG, 4 kênh TP9/AF7/AF8/TP10, 256Hz)
   │  BLE
   ▼
muselsl (đọc BLE, publish LSL stream)
   │  LSL
   ▼
pylsl (StreamInlet, đọc chunk)
   │
   ▼
realtime_classify.py
   ├─ filter + trích đặc trưng (36 features)
   ├─ model XGBoost (.pkl)
   └─ in trạng thái Relax / Break / Focus theo thời gian thực
```

Chuỗi phụ thuộc: `muselsl` → `pylsl` (binding Python, ctypes) → `liblsl` (thư viện C++ lõi, file `.so`).

**Môi trường đã test:** Raspberry Pi 4, Raspberry Pi OS (Debian "trixie"), kernel `6.18.x` (ARMv8 64-bit / arm64), Python 3.13 trong venv.

## Cài đặt

### 0. Tạo venv

Raspberry Pi OS hiện đại chặn `pip install` trực tiếp ra hệ thống (PEP 668 — lỗi `externally-managed-environment`), nên bắt buộc dùng venv:

```bash
mkdir -p ~/eeg_project && cd ~/eeg_project
python3 -m venv venv
source venv/bin/activate
```

### 1. Cài `liblsl` (thư viện C++ lõi)

PyPI **không có wheel sẵn cho Linux ARM** đối với `pylsl`, nhưng `liblsl` chính thức có publish sẵn file `.deb` cho ARM Linux — không cần tự build từ source:

```bash
wget https://github.com/sccn/liblsl/releases/download/v1.17.7/liblsl-1.17.7-jammy_arm64.deb
sudo dpkg -i liblsl-1.17.7-jammy_arm64.deb
sudo ldconfig
```

> File `.deb` build cho Ubuntu "jammy" nhưng vẫn cài và chạy được trên Debian "trixie" của Raspberry Pi OS (ABI tương thích).

### 2. Cài `pylsl`

```bash
pip install pylsl==1.18.2
```

Kiểm tra `pylsl` đã trỏ đúng tới `liblsl` vừa cài:

```bash
python3 -c "import pylsl; print(pylsl.library_version())"
# phải in ra 117
```

### 3. Cài `muselsl`

`muselsl`'s `setup.py` ghim cứng `pylsl==1.10.5` trên Linux — một bản rất cũ, sẽ downgrade `pylsl` nếu cài theo cách thường. Dùng `--no-deps` rồi tự cài tay các dependency còn lại:

```bash
pip install muselsl --no-deps
pip install bleak "bitstring<4.2" pexpect pygatt numpy scipy pandas antropy
```

### 4. Ghim version khớp với môi trường train model

Để tránh `InconsistentVersionWarning` khi unpickle model (`.pkl` train trên máy khác, version khác):

```bash
pip install joblib==1.5.3 scikit-learn==1.9.0 xgboost==3.4.1
```

> Chỉnh version theo đúng môi trường bạn dùng để train model, không nhất thiết phải đúng số này.

### 5. Kiểm tra kết nối

```bash
muselsl list --backend bleak
```

Luôn chỉ định `--backend bleak` tường minh — backend `auto` có thể chọn nhầm `bluetoothctl` và báo "No Muses found" dù máy nhận được thiết bị.

## Các lỗi đã gặp và cách fix

### 1. `ValueError: The 'bytes' keyword has been removed. Use 'Bits.from_bytes(...)' instead.`

Bản `bitstring` ≥4.2 đổi API, không tương thích với code `muselsl` đang gọi `bitstring.Bits(bytes=packet)`.

**Fix:** ghim `bitstring<4.2` (xem bước 3 ở trên).

### 2. `muselsl list` báo "No Muses found"

Backend `auto` chọn nhầm `bluetoothctl` thay vì `bleak`.

**Fix:** luôn chỉ định `--backend bleak` tường minh cho mọi lệnh `muselsl`.

### 3. `ModuleNotFoundError: No module named 'pygatt'` (khi chạy `muselsl --help` hoặc `muselsl stream`)

`muselsl/stream.py` import `pygatt` **vô điều kiện** ở đầu file, dù chỉ dùng backend `bleak`.

**Fix:** `pip install pygatt`.

### 4. `Failed to connect: failed to discover services, device disconnected`

Cache pairing cũ trong BlueZ bị lệch (thường gặp sau khi đổi version `muselsl`/`bleak` hoặc kết nối thất bại giữa chừng nhiều lần).

**Fix:**
```bash
bluetoothctl remove <MAC_cua_Muse>
sudo systemctl restart bluetooth
```

### 5. `Disconnected.` ngay sau khi `Streaming EEG...` bắt đầu (BLE rớt ngay lập tức)

Log lúc lỗi:
```
Connected.
Streaming EEG...
INFO:muselsl.muse:Control message: {"rc":0}
Disconnected.
```

Đây **không phải lỗi ARM hay liblsl** (log liblsl load đúng bình thường). Đây là lỗi tầng BLE, cùng dạng với GitHub issue `alexandrebarachant/muse-lsl#140` — gặp nhiều trên Raspberry Pi 4, ít gặp trên Pi 3.

**Nguyên nhân xác định bằng thực nghiệm:** Muse 2 giữ lại trạng thái BLE cũ (connection params, subscription) sau khi disconnect, và không kịp tự dọn nếu **cùng một thiết bị (Pi) reconnect lại quá nhanh**. Kết nối từ một thiết bị khác (MAC khác, ví dụ laptop) xen giữa ép Muse phải teardown sạch — xác nhận bằng cách: kết nối Pi → disconnect → kết nối laptop → disconnect → kết nối lại Pi → hết lỗi.

**Fix đã xác nhận hoạt động:** **power-cycle Muse** (tắt rồi bật lại nút nguồn trên headband) giữa 2 lần kết nối, thay vì chỉ disconnect rồi connect lại ngay trên cùng thiết bị.

> Quy trình chuẩn: mỗi lần dừng rồi chạy lại `muselsl stream`, tắt/bật nguồn Muse trước khi connect lại.

Hướng dự phòng nếu sau này fix trên không còn đủ (chưa cần thiết, vì đã test ổn):
- Đợi 30–60s sau disconnect trước khi reconnect.
- `bluetoothctl disconnect <MAC>` tường minh ngay sau khi `muselsl` thoát.
- Bật `--experimental` cho `bluetoothd` (`sudo systemctl edit bluetooth.service`).
- Dùng dongle Bluetooth USB rời thay Bluetooth onboard của Pi 4 (phương án cuối nếu lỗi quay lại và nặng hơn).

## Chạy hệ thống

Terminal 1 (mở LSL stream, giữ chạy liên tục):
```bash
muselsl stream --backend bleak
```

Terminal 2 (chạy classifier):
```bash
python realtime_classify.py
```

## Nguồn tham khảo

- `alexandrebarachant/muse-lsl` GitHub issue #140 — BLE disconnect trên Raspberry Pi 4.
- `sccn/liblsl` GitHub Releases — binary `.deb`/`.tar.gz` chính thức cho ARM Linux.
- PyPI release history `pylsl` — không có wheel cho Linux ARM ở mọi phiên bản tính đến thời điểm viết.
