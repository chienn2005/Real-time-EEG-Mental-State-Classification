"""
realtime_classify.py
─────────────────────────────────────────────────────────
Real-time EEG classification từ Muse 2.
Hiển thị trạng thái 0/1/2 (Relax / Break / Focus) mỗi giây.

Yêu cầu:
  - muselsl stream --backend bleak   (chạy trước ở terminal khác)
  - signal_processing.py             (cùng thư mục)
  - features.py                      (cùng thư mục)
  - 04_Models/final_model_random_forest.pkl

Cách chạy:
  python realtime_classify.py
─────────────────────────────────────────────────────────
"""

import sys, time, threading, collections
import numpy as np
import joblib
from pylsl import StreamInlet, resolve_byprop

# Import thẳng từ code của bạn
from signal_processing import create_filter_chain
from features import extract_welch_features

# ══════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════
MODEL_PATH     = "04_Models/final_model_random_forest.pkl"
FS             = 256
WINDOW_SAMPLES = 4 * FS    # 1024
HOP_SAMPLES    = 1 * FS    # 256

# ANSI colors
C = {0: "\033[94m", 1: "\033[93m", 2: "\033[92m"}  # xanh / vàng / lá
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
        # 1 filter chain per differential channel — KHÔNG được reset giữa các chunk
        self.filt_left  = create_filter_chain(fs)
        self.filt_right = create_filter_chain(fs)

        self.buf_left  = collections.deque(maxlen=WINDOW_SAMPLES)
        self.buf_right = collections.deque(maxlen=WINDOW_SAMPLES)
        self._lock = threading.Lock()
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
        self._stop = threading.Event()

    def run(self):
        print("Đang tìm LSL stream EEG...", flush=True)
        streams = resolve_byprop("type", "EEG", timeout=10)
        if not streams:
            print("Không tìm thấy LSL stream. Kiểm tra muselsl stream đang chạy chưa.")
            sys.exit(1)

        inlet = StreamInlet(streams[0], max_buflen=60)
        info  = inlet.info()
        print(f"✓ Kết nối: {info.name()}  "
              f"fs={info.nominal_srate():.0f}Hz  "
              f"ch={info.channel_count()}")
        print(f"Warm-up {WINDOW_SAMPLES//FS}s...\n")

        while not self._stop.is_set():
            samples, _ = inlet.pull_chunk(timeout=0.05, max_samples=64)
            if not samples:
                continue
            chunk = np.array(samples, dtype=np.float64)
            chunk = chunk[:, :4]   # chỉ lấy 4 kênh EEG
            self.buf.push(chunk)

    def stop(self):
        self._stop.set()


# ══════════════════════════════════════════════
#  DISPLAY
# ══════════════════════════════════════════════
BAR = 28

def display(label_idx, label_name, proba, classes, history, latency_ms):
    sys.stdout.write("\033[H\033[J")   # clear terminal
    print(f"{BOLD}── EEG Real-time Classifier ──────────────────────{RST}")
    print()

    col = C.get(label_idx, "")
    print(f"  Trạng thái:  {col}{BOLD}[ {label_idx} ]  {label_name}{RST}")
    print()

    # Confidence bar từng class
    for i, cls in enumerate(classes):
        p    = proba[i]
        fill = int(p * BAR)
        bar  = "█" * fill + "░" * (BAR - fill)
        cc   = C.get(i, "")
        print(f"  {cls:<8} {cc}{bar}{RST}  {p*100:5.1f}%")

    print()

    # Lịch sử 12 prediction gần nhất
    hist = "  Gần đây:  "
    for h in history[-12:]:
        hist += f"{C.get(h, '')}■{RST} "
    print(hist)
    print()
    print(f"  Latency: {latency_ms:.1f} ms   |   Ctrl+C để dừng")
    sys.stdout.flush()


def main():
    # Load model
    print(f"Load model: {MODEL_PATH}")
    MODEL_PATH = "04_Models/final_model_xgboost.pkl"

    saved = joblib.load(MODEL_PATH)
    model   = saved["model"]
    classes = saved["classes"]   # ['Break', 'Focus', 'Relax']
    print(f"Classes: {classes}")   # ['Break', 'Focus', 'Relax'] hoặc tuỳ encode
    print()

    # Buffer + reader
    buf    = RealtimeBuffer(FS)
    reader = LSLReader(buf)
    reader.start()

    history = []

    try:
        while True:
            time.sleep(0.05)   # polling mỗi 50ms, nhẹ hơn busy-wait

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
            X = features.reshape(1, -1)

            # ── Predict ────────────────────────────────
            proba     = model.predict_proba(X)[0]            # (n_classes,)
            label_idx = int(np.argmax(proba))
            label_name = classes[label_idx]

            latency_ms = (time.perf_counter() - t0) * 1000
            history.append(label_idx)

            # ── Display ────────────────────────────────
            display(label_idx, label_name, proba, classes, history, latency_ms)

    except KeyboardInterrupt:
        print("\n\nĐã dừng.")
    finally:
        reader.stop()
        reader.join(timeout=2)


if __name__ == "__main__":
    main()