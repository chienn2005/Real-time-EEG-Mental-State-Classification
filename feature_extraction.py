import os
import pandas as pd
import numpy as np
from features import extract_welch_features     #use function from features.py


fs = 256
window_set = 4
hop_size = 1
window_samples = 1024   #4*256
hop_samples = 256       #1*256



FEATURE_NAMES = [
    # band_power_merge (3)
    "delta_theta",
    "alpha",
    "beta_gamma",
    # norm_band_power (5)
    "norm_delta",
    "norm_theta",
    "norm_alpha",
    "norm_beta",
    "norm_gamma",
    # ratios (5)
    "ratio_theta_alpha",
    "ratio_theta_beta",
    "ratio_beta_alpha",
    "ratio_beta_gamma",
    "ratio_alpha_gamma",
    # statistical (2)
    "std",
    "range",
    # z_ratio (2)
    "z_ratio",
    "slow_fast_ratio",
    # entropy (1)
    "spectral_entropy",
]

def get_session_id(filename):
    '''
    Tách session_id từ tên file.
    Ví dụ: "P101_EEG_MUSE-32D3_20260612_120131_A_B_C_filtered.csv" -> "P101"

    input:
        filename: tên file (str)
    output:
        session_id: phần trước dấu "_" đầu tiên (str)
    '''
    return filename.split("_")[0]

def get_label(start_sample, fs):
    '''
    Gán nhãn dựa vào thời điểm bắt đầu của window (elapsed time).
    Protocol: 0-300s Relax, 300-600s Break, 600-900s Focus.

    input:
        start_sample: vị trí mẫu bắt đầu của window (int)
        fs: sampling rate (int)
    output:
        label: "Relax" / "Break" / "Focus" (str)
    '''
    elapsed = start_sample / fs

    if elapsed < 300:
        return "Relax"
    elif elapsed < 600:
        return "Break"
    else:
        return "Focus"

def extract_features(filepath, fs=256, window_sec=4, hop_sec=1):
    '''
    Cắt window, tính feature cho cả 2 kênh, gán nhãn + session_id.

    input:
        filepath: đường dẫn file _filtered.csv (2 cột: AF7_TP9, AF8_TP10)
        fs: sampling rate
        window_sec: độ dài cửa sổ (giây)
        hop_sec: bước nhảy (giây)
    output:
        DataFrame: mỗi dòng = 1 window, 36 cột feature + label + session_id
    '''
    filename = os.path.basename(filepath)
    session_id = get_session_id(filename)

    df = pd.read_csv(filepath)
    left = df["AF7_TP9"].to_numpy()
    right = df["AF8_TP10"].to_numpy()

    window_samples = window_sec * fs
    hop_samples = hop_sec * fs
    num_steps = (len(left) - window_samples) // hop_samples + 1

    # Tạo tên 18 cột features: left_delta_theta, ..., left_spectral_entropy, right_delta_theta, ...
    col_names = [f"left_{name}" for name in FEATURE_NAMES] + \
                [f"right_{name}" for name in FEATURE_NAMES]

    all_rows = []

    for i in range(num_steps):
        start = i * hop_samples
        end = start + window_samples

        window_left = left[start:end]
        window_right = right[start:end]

        feat_left = extract_welch_features(window_left, fs=256)
        feat_right = extract_welch_features(window_right, fs=256)

        features = np.concatenate([feat_left, feat_right])

        label = get_label(start, fs)

        row = {}
        for j, col in enumerate(col_names):
            row[col] = features[j]
        row["label"] = label
        row["session_id"] = session_id

        all_rows.append(row)

    result = pd.DataFrame(all_rows)
    print(f"{filename}: {len(all_rows)} windows, session_id={session_id}")
    return result

if __name__ == "__main__":
    fs = 256

    data_dir = "02_preprocessed_eeg_data"
    output_dir = "03_Features_extraction"
    #data_dir = "06_features_test"
    #output_dir = "06_features_test"

    output_path = os.path.join(output_dir, "all_features.csv")
    #output_path = os.path.join(output_dir, "test_features.csv")

    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]

    all_dfs = []

    for csv_file in csv_files:
        filepath = os.path.join(data_dir, csv_file)
        df = extract_features(filepath, fs=fs)
        all_dfs.append(df)

    final_df = pd.concat(all_dfs, ignore_index=True)
    final_df.to_csv(output_path, index=False)

    print(f"\nTổng: {final_df.shape[0]} windows, {final_df.shape[1]} cột")
    print(f"Số session: {final_df['session_id'].nunique()}")
    print(f"\nPhân bổ nhãn:\n{final_df['label'].value_counts()}")
    print(f"\nĐã lưu: {output_path}")
    