# Real-time EEG Mental State Classification

**Project 2 (Graduation Project track)**

Faculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology (HCMUT), VNU-HCM

Semester HK261, 2026-2027

## Summary

This project classifies three mental states, **Relax / Break / Focus**, in real time from the EEG signals of a wearable Muse 2 headset. The signals of two differential channels are filtered, split into 4 s windows and turned into 36 features, which an XGBoost model classifies once per second. The model is tuned with Optuna and reaches 78.08% accuracy in session-independent cross-validation on data from one person (20 sessions). The classifier was also set up to run on a Raspberry Pi 4.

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

| Metric              | 1 window, baseline (4 s)               | 1 window, tuned (4 s)     | 64 windows, not tuned (~67 s)          |
| ------------------- | -------------------------------------- | ------------------------- | -------------------------------------- |
| Features per sample | 36                                     | 36                        | 2,304                                  |
| Model               | XGBoost, not tuned (25 trees, depth 3) | Tuned XGBoost             | XGBoost, not tuned (25 trees, depth 3) |
| Accuracy            | 76.05% ± 3.53%                        | **78.08% ± 2.62%** | **91.53% ± 3.22%**              |
| Macro F1            | 75.83% ± 3.67%                        | 77.93% ± 2.71%           | 91.65% ± 3.17%                        |
| Recall, Break       | 63.93%                                 | 67.68%                    | 87.80%                                 |
| Recall, Focus       | 78.26%                                 | 79.83%                    | 89.64%                                 |
| Recall, Relax       | 85.93%                                 | 86.70%                    | 97.56%                                 |

The tuned figures come from nested cross-validation with Optuna and belong to the model used in real time.

The 64-window model (`train_xgboost_64win.py`) stacks 64 consecutive 4 s windows (1 s hop) into one sample. The 4 s baseline (`train_xgboost_4s.py`) uses the same main hyperparameters, so compare the 64-window model with it rather than with the tuned model. The input lengths still differ, and a ~67 s input needs far longer before the first prediction. With a fixed label order, long inputs may also let the model recognize the position within a session rather than the mental state.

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

| Step        | Script                    | Input → output                                                                   |
| ----------- | ------------------------- | --------------------------------------------------------------------------------- |
| 1. Filter   | `signal_processing.py`  | raw CSV (TP9, AF7, AF8, TP10) → `*_filtered.csv`                               |
| 2. Features | `feature_extraction.py` | `02_preprocessed_eeg_data/` → `03_Features_extraction/all_features.csv`      |
| 3. Baseline | `train_xgboost_4s.py`   | features → `models_v01/xgboost_real-time.pkl` (untuned, not used in real time) |
| 4. Tune     | `tune_xgboost.py`       | features → `models_v01/xgboost_real-time_tuned.pkl` and `models_v01/tune/`   |

- Paths are hard-coded. `signal_processing.py` currently reads `05_data_test/` and writes `06_features_test/`; change them to your raw data folder and `02_preprocessed_eeg_data/`.
- Create the output folders before running steps 1 and 2.
- The session id is the part of each file name before the first `_`.
- Training scripts require an NVIDIA GPU (CUDA).

## Repository layout

```
features.py, signal_processing.py   filtering and feature extraction (shared with real-time)
realtime_classify.py                live classifier
models_v01/                         real-time model and tuning results
```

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

| Problem                                              | Fix                                                                                                                               |
| ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `ValueError: The 'bytes' keyword has been removed` | Install `bitstring<4.2`.                                                                                                        |
| `muselsl` reports "No Muses found"                 | Always pass `--backend bleak`.                                                                                                  |
| `ModuleNotFoundError: No module named 'pygatt'`    | `pip install pygatt`.                                                                                                           |
| `failed to discover services, device disconnected` | `bluetoothctl remove <MUSE_MAC>`, then `sudo systemctl restart bluetooth`.                                                    |
| `Disconnected.` right after `Streaming EEG...`   | Power-cycle the headset before reconnecting. See [muse-lsl issue #140](https://github.com/alexandrebarachant/muse-lsl/issues/140). |

## References

- Code: [PhanLeSon03/eeg-focus-classifier](https://github.com/PhanLeSon03/eeg-focus-classifier). `features.py`, `signal_processing.py` and `train_xgboost_64win.py` are adapted from it, and `train_xgboost_4s.py` uses its XGBoost settings. Used with the author's permission.
- Paper: Phan Le Son, Dat Tran, Duc Dam, Lam Pham, "On the Study of Mental State Recognition from Wearable EEG: Feature Analysis and Model Evaluation".
