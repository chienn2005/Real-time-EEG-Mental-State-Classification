"""
realtime_classify.py
─────────────────────────────────────────────────────────
Real-time EEG classification từ Muse 2.
Hiển thị trạng thái mỗi giây: Relax / Break / Focus.

Yêu cầu:
  - muselsl stream --backend bleak      (chạy trước ở terminal khác)
  - signal_processing.py & features.py  (cùng thư mục)
  - models_v01/xgboost_real-time_tuned.pkl

Cách chạy:
  python realtime_classify.py
─────────────────────────────────────────────────────────
"""

import sys, time, threading, collections, csv, os
from datetime import datetime
import numpy as np
import joblib
from pylsl import StreamInlet, resolve_byprop

from signal_processing import create_filter_chain
from features import extract_welch_features

# ══════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════
MODEL_PATH     = "models_v01/xgboost_real-time_tuned.pkl"
FS             = 256
WINDOW_SAMPLES = 4 * FS    # 1024
HOP_SAMPLES    = 1 * FS    # 256
STALE_SEC      = 3         # quá thời gian này không có mẫu mới -> mất tín hiệu
SMOOTH_N       = 3         # lấy trung bình xác suất N dự đoán gần nhất
SWITCH_PROBA   = 0.6       # chỉ đổi nhãn khi xác suất trung bình vượt ngưỡng này
LOG_DIR        = "logs/realtime"   # mỗi lần chạy 1 file CSV

# Mã điều khiển / màu hiển thị — CỐ ĐỊNH theo ý nghĩa, KHÔNG phụ thuộc
# thứ tự alphabet mà LabelEncoder tạo ra lúc train (Break/Focus/Relax).
CONTROL_CODE = {"Relax": 0, "Break": 1, "Focus": 2}

# ANSI colors, khóa theo CONTROL_CODE (không theo label_idx thô của model)
C = {0: "\033[94m", 1: "\033[93m", 2: "\033[91m"}  # xanh / vàng / đỏ
RST, BOLD = "\033[0m", "\033[1m"


# ══════════════════════════════════════════════
#  RING BUFFER + STATEFUL FILTER
# ══════════════════════════════════════════════
class RealtimeBuffer:
    """
    Giữ 2 filter chain stateful (left / right) và 2 ring buffer.
    push() nhận raw chunk (N, 4): [TP9, AF7, AF8, TP10]
    """
    def __init__(self, fs):
        self.fs = fs
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        """Xoá buffer + trạng thái filter (lúc khởi động và sau khi mất tín hiệu)."""
        fs = self.fs
        # 1 filter chain per differential channel — KHÔNG được reset giữa các chunk
        self.filt_left  = create_filter_chain(fs)
        self.filt_right = create_filter_chain(fs)

        self.buf_left  = collections.deque(maxlen=WINDOW_SAMPLES)
        self.buf_right = collections.deque(maxlen=WINDOW_SAMPLES)
        self._new_samples = 0   # đếm sample mới kể từ lần trigger cuối

    def push(self, chunk: np.ndarray):
        """chunk shape: (N, 4+) — cột 0..3 là TP9 AF7 AF8 TP10"""
        n = len(chunk)

        # Differential channels
        diff_left  = chunk[:, 1] - chunk[:, 0]   # AF7 − TP9
        diff_right = chunk[:, 2] - chunk[:, 3]   # AF8 − TP10

        # Filter stateful — state giữ nguyên giữa các lần push
        filt_l = self.filt_left.filter_data(diff_left)
        filt_r = self.filt_right.filter_data(diff_right)

        with self._lock:
            self.buf_left.extend(filt_l)
            self.buf_right.extend(filt_r)
            self._new_samples += n

    def should_process(self) -> bool:
        """Trả True khi đã tích đủ HOP_SAMPLES mới."""
        with self._lock:
            if self._new_samples >= HOP_SAMPLES:
                self._new_samples -= HOP_SAMPLES
                return True
            return False

    def get_window(self):
        """Lấy window (1024, 2) nếu buffer đủ, ngược lại None."""
        with self._lock:
            if len(self.buf_left) < WINDOW_SAMPLES:
                return None
            l = np.array(self.buf_left,  dtype=np.float64)
            r = np.array(self.buf_right, dtype=np.float64)
        return l, r   # mỗi cái shape (1024,)

    @property
    def fill(self):
        with self._lock:
            return len(self.buf_left)


# ══════════════════════════════════════════════
#  LSL READER THREAD
# ══════════════════════════════════════════════
class LSLReader(threading.Thread):
    def __init__(self, buf: RealtimeBuffer):
        super().__init__(daemon=True, name="lsl-reader")
        self.buf  = buf
        self._stop_event = threading.Event()
        self.last_sample = None   # time.monotonic() của chunk gần nhất
        self.failed = threading.Event()   # báo cho main() biết thread đã bỏ cuộc

    def run(self):
        print("Đang tìm LSL stream EEG...", flush=True)
        streams = resolve_byprop("type", "EEG", timeout=10)
        if not streams:
            print("Không tìm thấy LSL stream. Kiểm tra muselsl stream đang chạy chưa.")
            self.failed.set()
            return

        inlet = StreamInlet(streams[0], max_buflen=60)
        info  = inlet.info()
        print(f"✓ Kết nối: {info.name()}  "
              f"fs={info.nominal_srate():.0f}Hz  "
              f"ch={info.channel_count()}")
        print(f"Warm-up {WINDOW_SAMPLES//FS}s...\n")

        self.last_sample = time.monotonic()
        while not self._stop_event.is_set():
            samples, _ = inlet.pull_chunk(timeout=0.05, max_samples=64)
            if not samples:
                continue
            chunk = np.array(samples, dtype=np.float64)
            chunk = chunk[:, :4]   # chỉ lấy 4 kênh EEG
            if self.is_stale():
                self.buf.reset()   # không ghép dữ liệu trước và sau khoảng mất vào 1 window
            self.last_sample = time.monotonic()
            self.buf.push(chunk)

    def stop(self):
        self._stop_event.set()

    def is_stale(self):
        return self.last_sample is not None and time.monotonic() - self.last_sample > STALE_SEC


# ══════════════════════════════════════════════
#  DISPLAY
# ══════════════════════════════════════════════
BAR = 28

# chữ số cao 5 dòng cho mã trạng thái (chỉ dùng khối đặc để không bị cắt trên terminal)
BIG_DIGITS = {
    0: ("██████", "██  ██", "██  ██", "██  ██", "██████"),
    1: ("  ██  ", "████  ", "  ██  ", "  ██  ", "██████"),
    2: ("██████", "    ██", "██████", "██    ", "██████"),
}

def display(cmd, label_name, proba, classes, history, latency_ms, held):
    sys.stdout.write("\033[H\033[J")   # clear terminal
    print(f"{BOLD}── EEG Real-time Classifier ──────────────────────{RST}")
    print()

    col = C.get(cmd, "")

    # Confidence bar từng class — màu lấy theo CONTROL_CODE của class đó,
    # KHÔNG theo vị trí i trong mảng classes (tránh lệch màu/alphabet order)
    # Cột trái: 3 thanh xác suất, cách nhau 1 dòng
    # Cột phải: mã trạng thái hiện tại (5 dòng) + tên trạng thái (dòng 6)
    digit = BIG_DIGITS.get(cmd, ("  ??  ",) * 5)
    panel = [*digit, label_name.upper().center(6)]
    blank = " " * (2 + 8 + 1 + BAR + 2 + 6)   # bằng độ rộng 1 dòng thanh
    rows  = []
    for i, cls in enumerate(classes):
        p    = proba[i]
        fill = int(p * BAR)
        bar  = "█" * fill + "░" * (BAR - fill)
        cc   = C.get(CONTROL_CODE.get(cls, -1), "")
        rows += [f"  {cls:<8} {cc}{bar}{RST}  {p*100:5.1f}%", blank]
    for row, side in zip(rows, panel):
        print(f"{row}      {col}{BOLD}{side}{RST}")
    # chú thích nằm ngay dưới tên trạng thái; để dòng trống khi không giữ cho màn hình không xê dịch
    print(f"{blank}    (đang giữ <{SWITCH_PROBA:.0%})" if held else "")
    print()

    # Lịch sử 12 prediction gần nhất (lưu theo cmd, không theo label_idx thô)
    hist = "  Gần đây:  "
    letters = {code: name[0] for name, code in CONTROL_CODE.items()}   # B / F / R
    for h in history[-12:]:
        hist += f"{C.get(h, '')}{letters.get(h, '?')}{RST} "
    print(hist)
    print()
    print(f"  Latency: {latency_ms:.1f} ms   |   Ctrl+C để dừng")
    sys.stdout.flush()


def main():
    # Load model — hỗ trợ cả 2 format:
    #   (a) dict {"model","label_encoder","classes","feature_cols"} (bản XGBoost)
    #   (b) model trần, tự lấy classes_ (bản Random Forest hiện tại của bạn)
    print(f"Load model: {MODEL_PATH}")
    saved = joblib.load(MODEL_PATH)

    if isinstance(saved, dict):
        model      = saved["model"]
        classes    = list(saved["classes"])
        expected_n = len(saved["feature_cols"]) if "feature_cols" in saved else None
    else:
        model      = saved
        # sklearn lưu sẵn thứ tự nhãn đã thấy lúc fit() trong classes_ (mảng numpy)
        classes    = [str(c) for c in model.classes_]
        # sklearn cũng lưu số đặc trưng đã fit — dùng để kiểm tra feature parity
        expected_n = getattr(model, "n_features_in_", None)

    print(f"Model: {type(model).__name__}")
    print(f"Classes (thứ tự theo model): {classes}")
    if expected_n is not None:
        print(f"Số đặc trưng model mong đợi: {expected_n}")

    # Mọi class phải có mặt trong CONTROL_CODE, nếu không sẽ lệch hiển thị/điều khiển
    missing = [c for c in classes if c not in CONTROL_CODE]
    if missing:
        print(f"CẢNH BÁO: class {missing} chưa có trong CONTROL_CODE — sửa CONFIG trước khi tin kết quả.")
    print()

    # Buffer + reader
    buf    = RealtimeBuffer(FS)
    reader = LSLReader(buf)
    reader.start()

    history = []
    lost = False
    recent_proba = collections.deque(maxlen=SMOOTH_N)
    label_idx = None   # nhãn đang giữ
    log_file = log_writer = None

    try:
        while True:
            if reader.failed.is_set():
                print("Dừng vì không kết nối được LSL stream.")
                break

            time.sleep(0.05)   # polling mỗi 50ms, nhẹ hơn busy-wait

            if reader.is_stale():
                if not lost:
                    lost = True
                    history.clear()
                    recent_proba.clear()
                    label_idx = None
                    sys.stdout.write("\033[H\033[J")   # xoá nhãn cũ trên màn hình
                    print(f"MẤT TÍN HIỆU: hơn {STALE_SEC}s không có dữ liệu. "
                          f"Kiểm tra Muse2 và muselsl stream.", flush=True)
                continue
            lost = False

            # Chờ đủ hop
            if not buf.should_process():
                # Hiện warm-up progress nếu chưa đủ window
                if buf.fill < WINDOW_SAMPLES:
                    pct = buf.fill / WINDOW_SAMPLES * 100
                    bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
                    sys.stdout.write(f"\r  Warm-up [{bar}] {buf.fill}/{WINDOW_SAMPLES}")
                    sys.stdout.flush()
                continue

            # Lấy window
            result = buf.get_window()
            if result is None:
                continue

            win_l, win_r = result

            # ── Feature extraction ─────────────────────
            t0 = time.perf_counter()

            feat_l = extract_welch_features(win_l, fs=FS)   # (18,)
            feat_r = extract_welch_features(win_r, fs=FS)   # (18,)
            features = np.concatenate([feat_l, feat_r])      # (36,)

            if expected_n is not None and features.shape[0] != expected_n:
                print(f"\nCẢNH BÁO: trích được {features.shape[0]} đặc trưng, "
                      f"model train với {expected_n} — kết quả không đáng tin!")

            X = features.reshape(1, -1)

            # ── Predict ────────────────────────────────
            recent_proba.append(model.predict_proba(X)[0])    # (n_classes,), thứ tự theo `classes`
            proba      = np.mean(recent_proba, axis=0)
            best       = int(np.argmax(proba))
            held       = label_idx is not None and proba[best] <= SWITCH_PROBA
            if not held:                                      # chưa có nhãn cũ -> lấy luôn
                label_idx = best
            label_name = classes[label_idx]
            cmd        = CONTROL_CODE.get(label_name, -1)      # mã điều khiển/hiển thị thật

            latency_ms = (time.perf_counter() - t0) * 1000
            history.append(cmd)

            # ── Display ────────────────────────────────
            display(cmd, label_name, proba, classes, history, latency_ms, held)

            # ── Log CSV ────────────────────────────────
            if log_file is None:   # chỉ tạo file khi đã có dự đoán
                os.makedirs(LOG_DIR, exist_ok=True)
                log_path = os.path.join(LOG_DIR, f"realtime_{datetime.now():%Y%m%d_%H%M%S}.csv")
                log_file = open(log_path, "x", newline="", buffering=1, encoding="utf-8")   # ghi từng dòng
                log_writer = csv.writer(log_file)
                log_writer.writerow(["time"] + [f"proba_{c}" for c in classes] + ["label", "held"])
            log_writer.writerow([datetime.now().isoformat(timespec="milliseconds")]
                                + [f"{p:.4f}" for p in proba] + [label_name, int(held)])

    except KeyboardInterrupt:
        print("\n\nĐã dừng.")
    finally:
        reader.stop()
        reader.join(timeout=2)
        if log_file is not None:
            log_file.close()
            print(f"Đã lưu log: {log_path}")


if __name__ == "__main__":
    main()