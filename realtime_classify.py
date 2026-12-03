"""
Real-time EEG classification from a Muse 2 headset.
Shows the mental state once per second: Relax / Break / Focus.

Requirements:
  - `muselsl stream --backend bleak` running in another terminal
  - signal_processing.py and features.py in the same folder
  - models_v01/xgboost_real-time_tuned.pkl

Run:
  python realtime_classify.py
"""

import sys, time, threading, collections, csv, os
from datetime import datetime
import numpy as np
import joblib
from pylsl import StreamInlet, resolve_byprop

from signal_processing import create_filter_chain
from features import extract_welch_features

# --- CONFIG ---
MODEL_PATH     = "models_v01/xgboost_real-time_tuned.pkl"
FS             = 256
WINDOW_SAMPLES = 4 * FS    # 1024
HOP_SAMPLES    = 1 * FS    # 256
STALE_SEC      = 3         # no new samples for this long means signal lost
SMOOTH_N       = 3         # average probabilities over the last N predictions
SWITCH_PROBA   = 0.6       # change label only above this averaged probability
LOG_DIR        = "logs/realtime"   # one CSV file per run

# Control codes are fixed by meaning, not by the model's alphabetical class order.
CONTROL_CODE = {"Relax": 0, "Break": 1, "Focus": 2}

# ANSI colors keyed by control code
C = {0: "\033[94m", 1: "\033[93m", 2: "\033[91m"}  # blue / yellow / red
RST, BOLD = "\033[0m", "\033[1m"


# --- RING BUFFER + STATEFUL FILTER ---
class RealtimeBuffer:
    """
    Two stateful filter chains and two ring buffers (left / right).
    push() takes a raw chunk (N, 4): [TP9, AF7, AF8, TP10].
    """
    def __init__(self, fs):
        self.fs = fs
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        """Clear buffers and filter state (at startup and after signal loss)."""
        fs = self.fs
        # Filter state must persist between chunks
        self.filt_left  = create_filter_chain(fs)
        self.filt_right = create_filter_chain(fs)

        self.buf_left  = collections.deque(maxlen=WINDOW_SAMPLES)
        self.buf_right = collections.deque(maxlen=WINDOW_SAMPLES)
        self._new_samples = 0   # samples since the last prediction

    def push(self, chunk: np.ndarray):
        """chunk: (N, 4+), columns 0..3 are TP9, AF7, AF8, TP10."""
        n = len(chunk)

        # Differential channels
        diff_left  = chunk[:, 1] - chunk[:, 0]   # AF7 − TP9
        diff_right = chunk[:, 2] - chunk[:, 3]   # AF8 − TP10

        filt_l = self.filt_left.filter_data(diff_left)
        filt_r = self.filt_right.filter_data(diff_right)

        with self._lock:
            self.buf_left.extend(filt_l)
            self.buf_right.extend(filt_r)
            self._new_samples += n

    def should_process(self) -> bool:
        """True once HOP_SAMPLES new samples have arrived."""
        with self._lock:
            if self._new_samples >= HOP_SAMPLES:
                self._new_samples -= HOP_SAMPLES
                return True
            return False

    def get_window(self):
        """Return (left, right) windows, or None if the buffer is not full."""
        with self._lock:
            if len(self.buf_left) < WINDOW_SAMPLES:
                return None
            l = np.array(self.buf_left,  dtype=np.float64)
            r = np.array(self.buf_right, dtype=np.float64)
        return l, r

    @property
    def fill(self):
        with self._lock:
            return len(self.buf_left)


# --- LSL READER THREAD ---
class LSLReader(threading.Thread):
    def __init__(self, buf: RealtimeBuffer):
        super().__init__(daemon=True, name="lsl-reader")
        self.buf  = buf
        self._stop_event = threading.Event()
        self.last_sample = None   # time.monotonic() of the latest chunk
        self.failed = threading.Event()   # tells main() the thread gave up

    def run(self):
        print("Searching for an EEG LSL stream...", flush=True)
        streams = resolve_byprop("type", "EEG", timeout=10)
        if not streams:
            print("No LSL stream found. Check that muselsl stream is running.")
            self.failed.set()
            return

        inlet = StreamInlet(streams[0], max_buflen=60)
        info  = inlet.info()
        print(f"✓ Connected: {info.name()}  "
              f"fs={info.nominal_srate():.0f}Hz  "
              f"ch={info.channel_count()}")
        print(f"Warm-up {WINDOW_SAMPLES//FS}s...\n")

        self.last_sample = time.monotonic()
        while not self._stop_event.is_set():
            samples, _ = inlet.pull_chunk(timeout=0.05, max_samples=64)
            if not samples:
                continue
            chunk = np.array(samples, dtype=np.float64)
            chunk = chunk[:, :4]   # keep the 4 EEG channels
            if self.is_stale():
                self.buf.reset()   # never mix data from before and after a gap in one window
            self.last_sample = time.monotonic()
            self.buf.push(chunk)

    def stop(self):
        self._stop_event.set()

    def is_stale(self):
        return self.last_sample is not None and time.monotonic() - self.last_sample > STALE_SEC


# --- DISPLAY ---
BAR = 28

# 5-line digits for the state code (solid blocks only, so terminals do not clip them)
BIG_DIGITS = {
    0: ("██████", "██  ██", "██  ██", "██  ██", "██████"),
    1: ("  ██  ", "████  ", "  ██  ", "  ██  ", "██████"),
    2: ("██████", "    ██", "██████", "██    ", "██████"),
}

def display(cmd, label_name, proba, classes, history, latency_ms, held):
    sys.stdout.write("\033[H\033[J")   # clear screen
    print(f"{BOLD}── EEG Real-time Classifier ──────────────────────{RST}")
    print()

    col = C.get(cmd, "")

    # Left column: one probability bar per class, separated by blank lines
    # Right column: current state code (5 lines) and state name (line 6)
    digit = BIG_DIGITS.get(cmd, ("  ??  ",) * 5)
    panel = [*digit, label_name.upper().center(6)]
    blank = " " * (2 + 8 + 1 + BAR + 2 + 6)   # same width as a bar line
    rows  = []
    for i, cls in enumerate(classes):
        p    = proba[i]
        fill = int(p * BAR)
        bar  = "█" * fill + "░" * (BAR - fill)
        cc   = C.get(CONTROL_CODE.get(cls, -1), "")
        rows += [f"  {cls:<8} {cc}{bar}{RST}  {p*100:5.1f}%", blank]
    for row, side in zip(rows, panel):
        print(f"{row}      {col}{BOLD}{side}{RST}")
    # Print a blank line when not holding, so the layout does not jump
    print(f"{blank}    (holding, <{SWITCH_PROBA:.0%})" if held else "")
    print()

    # Last 12 predictions
    hist = "  Recent:   "
    letters = {code: name[0] for name, code in CONTROL_CODE.items()}   # B / F / R
    for h in history[-12:]:
        hist += f"{C.get(h, '')}{letters.get(h, '?')}{RST} "
    print(hist)
    print()
    print(f"  Latency: {latency_ms:.1f} ms   |   Ctrl+C to stop")
    sys.stdout.flush()


def main():
    # Two model formats are supported:
    #   a dict with "model", "classes" and optional "feature_cols"
    #   a bare sklearn-style estimator with classes_
    print(f"Load model: {MODEL_PATH}")
    saved = joblib.load(MODEL_PATH)

    if isinstance(saved, dict):
        model      = saved["model"]
        classes    = list(saved["classes"])
        expected_n = len(saved["feature_cols"]) if "feature_cols" in saved else None
    else:
        model      = saved
        classes    = [str(c) for c in model.classes_]
        expected_n = getattr(model, "n_features_in_", None)

    print(f"Model: {type(model).__name__}")
    print(f"Classes (model order): {classes}")
    if expected_n is not None:
        print(f"Features expected by model: {expected_n}")

    # An unknown class would break the display and control codes
    missing = [c for c in classes if c not in CONTROL_CODE]
    if missing:
        print(f"WARNING: classes {missing} are not in CONTROL_CODE. Fix the config before trusting results.")
    print()

    # Buffer + reader
    buf    = RealtimeBuffer(FS)
    reader = LSLReader(buf)
    reader.start()

    history = []
    lost = False
    recent_proba = collections.deque(maxlen=SMOOTH_N)
    label_idx = None   # label currently shown
    log_file = log_writer = None

    try:
        while True:
            if reader.failed.is_set():
                print("Stopping: could not connect to an LSL stream.")
                break

            time.sleep(0.05)   # poll every 50 ms

            if reader.is_stale():
                if not lost:
                    lost = True
                    history.clear()
                    recent_proba.clear()
                    label_idx = None
                    sys.stdout.write("\033[H\033[J")   # remove the stale label from screen
                    print(f"SIGNAL LOST: no data for over {STALE_SEC}s. "
                          f"Check the Muse 2 and muselsl stream.", flush=True)
                continue
            lost = False

            if not buf.should_process():
                if buf.fill < WINDOW_SAMPLES:
                    pct = buf.fill / WINDOW_SAMPLES * 100
                    bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
                    sys.stdout.write(f"\r  Warm-up [{bar}] {buf.fill}/{WINDOW_SAMPLES}")
                    sys.stdout.flush()
                continue

            result = buf.get_window()
            if result is None:
                continue

            win_l, win_r = result

            # Features
            t0 = time.perf_counter()

            feat_l = extract_welch_features(win_l, fs=FS)   # (18,)
            feat_r = extract_welch_features(win_r, fs=FS)   # (18,)
            features = np.concatenate([feat_l, feat_r])      # (36,)

            if expected_n is not None and features.shape[0] != expected_n:
                print(f"\nWARNING: got {features.shape[0]} features, "
                      f"model was trained on {expected_n}. Results are unreliable!")

            X = features.reshape(1, -1)

            # Predict
            recent_proba.append(model.predict_proba(X)[0])    # ordered like `classes`
            proba      = np.mean(recent_proba, axis=0)
            best       = int(np.argmax(proba))
            held       = label_idx is not None and proba[best] <= SWITCH_PROBA
            if not held:                                      # confident enough, or no previous label
                label_idx = best
            label_name = classes[label_idx]
            cmd        = CONTROL_CODE.get(label_name, -1)      # control / display code

            latency_ms = (time.perf_counter() - t0) * 1000
            history.append(cmd)

            # Display
            display(cmd, label_name, proba, classes, history, latency_ms, held)

            # CSV log
            if log_file is None:   # create the file on first prediction
                os.makedirs(LOG_DIR, exist_ok=True)
                log_path = os.path.join(LOG_DIR, f"realtime_{datetime.now():%Y%m%d_%H%M%S}.csv")
                log_file = open(log_path, "x", newline="", buffering=1, encoding="utf-8")   # line buffered
                log_writer = csv.writer(log_file)
                log_writer.writerow(["time"] + [f"proba_{c}" for c in classes] + ["label", "held"])
            log_writer.writerow([datetime.now().isoformat(timespec="milliseconds")]
                                + [f"{p:.4f}" for p in proba] + [label_name, int(held)])

    except KeyboardInterrupt:
        print("\n\nStopped.")
    finally:
        reader.stop()
        reader.join(timeout=2)
        if log_file is not None:
            log_file.close()
            print(f"Log saved: {log_path}")


if __name__ == "__main__":
    main()