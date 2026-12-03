# Real-time EEG Mental State Classification

Classifies **Relax / Break / Focus** from a Muse 2 headset in real time, using XGBoost on EEG features.

## Pipeline

```
Muse 2 (TP9, AF7, AF8, TP10 @ 256 Hz)
  │  BLE → muselsl → LSL
  │  differential channels: AF7 − TP9 (left), AF8 − TP10 (right)
  │  filters: DC block → notch 60 / 50 / 25 Hz → band-pass 1–50 Hz
  │  4 s window, 1 s hop → 18 features per channel = 36 features
  ▼
XGBoost → class probabilities → smoothed label in the terminal
```

Features per channel: merged and normalized band powers, band ratios, standard deviation, range, z-ratio, slow/fast ratio and spectral entropy.

## Results

Data: **one person**, 20 sessions of about 15 minutes each (18,073 windows). The results do not show how the model performs on other people.

Session-independent 5-fold cross-validation (test sessions are never seen in training):

| Metric | Baseline XGBoost | Tuned XGBoost |
|---|---|---|
| Accuracy | 76.05% ± 3.53% | **78.08% ± 2.62%** |
| Macro F1 | 75.83% ± 3.67% | 77.93% ± 2.71% |
| Recall, Break | 63.93% | 67.68% |
| Recall, Focus | 78.26% | 79.83% |
| Recall, Relax | 85.93% | 86.70% |

The tuned figures come from nested cross-validation with Optuna.

### Limitations

- Each session follows a fixed order: Relax (0–300 s, eyes closed), Break (300–600 s, eyes open), Focus (from 600 s, N-back, eyes open). The model may learn eye state or signal drift instead of mental state.
- Windows overlap by 75%, so session-dependent (shuffled-window) scores leak between train and test.

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pipx install muselsl        # Muse streaming tool, kept in its own environment
```

Developed with Python 3.14.

## Real-time classification

Turn on the Muse 2, then:

```bash
muselsl stream --backend bleak     # terminal 1
python realtime_classify.py        # terminal 2
```

- The first prediction appears after a 4 s warm-up.
- Probabilities are averaged over the last 3 predictions. The label changes only when the average exceeds 0.6.
- If no data arrives for 3 s, a signal-loss warning is shown and the buffers are reset.
- Each run is logged to `logs/realtime/`.

## Training

The EEG recordings are not included in this repository.

| Step | Script | Input → output |
|---|---|---|
| 1. Filter | `signal_processing.py` | raw CSV (TP9, AF7, AF8, TP10) → `*_filtered.csv` |
| 2. Features | `feature_extraction.py` | `02_preprocessed_eeg_data/` → `03_Features_extraction/all_features.csv` |
| 3. Baseline | `train_xgboost_3-classes.py` | features → `models_v01/xgboost_real-time.pkl` |
| 4. Tune | `tune_xgboost.py` | features → `models_v01/xgboost_real-time_tuned.pkl` and `models_v01/tune/` |

- Paths are hard-coded. `signal_processing.py` currently reads `05_data_test/` and writes `06_features_test/`; change them to your raw data folder and `02_preprocessed_eeg_data/`.
- Create the output folders before running steps 1 and 2.
- The session id is the part of each file name before the first `_`.
- Training scripts require an NVIDIA GPU (CUDA).

`train_XGBoost.py` is a side experiment that stacks 64 consecutive windows into one sample, following the reference paper. Its scores are not comparable with the table above and its model cannot be used in real time.

## Repository layout

```
features.py, signal_processing.py   filtering and feature extraction (shared with real-time)
realtime_classify.py                live classifier
models_v01/                         current models, training logs, tuning results```

## Raspberry Pi 4

Tested on Raspberry Pi OS (Debian trixie, arm64) with Python 3.13.

```bash
python3 -m venv venv && source venv/bin/activate

# liblsl: there is no pylsl wheel with a bundled library for ARM Linux
wget https://github.com/sccn/liblsl/releases/download/v1.17.7/liblsl-1.17.7-jammy_arm64.deb
sudo dpkg -i liblsl-1.17.7-jammy_arm64.deb && sudo ldconfig
pip install pylsl==1.18.2

# --no-deps: muselsl pins a very old pylsl on Linux
pip install muselsl --no-deps
pip install bleak "bitstring<4.2" pexpect pygatt numpy scipy pandas antropy

# match the versions the model was trained with
pip install joblib==1.5.3 scikit-learn==1.9.0 xgboost==3.4.1

python3 -c "import pylsl; print(pylsl.library_version())"   # expect 117
```

### Troubleshooting

| Problem | Fix |
|---|---|
| `ValueError: The 'bytes' keyword has been removed` | Install `bitstring<4.2`. |
| `muselsl` reports "No Muses found" | Always pass `--backend bleak`. |
| `ModuleNotFoundError: No module named 'pygatt'` | `pip install pygatt`. |
| `failed to discover services, device disconnected` | `bluetoothctl remove <MUSE_MAC>`, then `sudo systemctl restart bluetooth`. |
| `Disconnected.` right after `Streaming EEG...` | Power-cycle the headset before reconnecting. See [muse-lsl issue #140](https://github.com/alexandrebarachant/muse-lsl/issues/140). |
