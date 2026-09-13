import os
import numpy as np
import pandas as pd
from pyedflib import highlevel, FILETYPE_EDFPLUS
from scipy.signal import butter, lfilter, iirnotch
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings('ignore')
#++++++++++++++++++++++++++ THIS SCRIPT IS USED TO CONVERT .CSV DATA TO .EDF FORMAT FOR EDFBROWSER++++++++++++++

def dc_blocking_filter(data, alpha=0.99):
    y = np.zeros_like(data, dtype=np.float32)
    y[0] = data[0]
    for i in range(1, len(data)):
        y[i] = data[i] - data[i-1] + alpha * y[i-1]
    return y

def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut/nyq, highcut/nyq], btype='band')
    return b, a

def bandpass_filter(data, lowcut, highcut, fs, order=4):
    b, a = butter_bandpass(lowcut, highcut, fs, order)
    return lfilter(b, a, data)

def notch_filter(data, notch_freq, fs, Q=30.0):
    w0 = notch_freq / (0.5 * fs)
    b, a = iirnotch(w0, Q)
    return lfilter(b, a, data)

def preprocess_eeg(data, fs=244):
    # Step 1: DC Blocking
    dc_removed = dc_blocking_filter(data)

    # Step 2: Notch Filtering
    notch_60 = notch_filter(dc_removed, 60, fs, Q=12)
    notch_50 = notch_filter(notch_60, 50, fs, Q=5)
    notch_32 = notch_filter(notch_50, 32, fs, Q=10)

    # Step 3: Bandpass Filtering (0.5–35 Hz)
    # filtered = bandpass_filter(notch_32, 4, 35, fs)
    filtered = bandpass_filter(notch_32, 0.5, 35, fs)
    return filtered

def get_numeric_column(column):
    numeric_col = pd.to_numeric(column, errors='coerce')
    filled_col = numeric_col.ffill()
    return filled_col.astype(np.float32)

def convert_csv_to_edf(csv_folder_path, edf_folder_path, sampling_frequency):
    os.makedirs(edf_folder_path, exist_ok=True)
    csv_files = [f for f in os.listdir(csv_folder_path) if f.endswith('.csv')]
    for csv_file in csv_files:
        csv_path = os.path.join(csv_folder_path, csv_file)
        edf_path = os.path.join(edf_folder_path, os.path.splitext(csv_file)[0] + '.edf')
        
        eeg_data = pd.read_csv(csv_path)
        eeg_data.columns = eeg_data.columns.str.strip()  
        print(f"Processing: {csv_file}")

        # # Extract MUSE channels
        AF7 = eeg_data['AF7']
        AF8 = eeg_data['AF8']
        TP9 = eeg_data['TP9']
        TP10 = eeg_data['TP10']

        # Get differential channels
        AF7_TP9 = AF7 - TP9
        AF8_TP10 = AF8 - TP10
        
        # Find first index of NaN in either channel
        nan_idx_af3 = AF7_TP9[AF7_TP9.isna()].index.min()
        nan_idx_af4 = AF8_TP10[AF8_TP10.isna()].index.min()
 

        first_nan_idx = min(nan_idx_af3 if pd.notna(nan_idx_af3) else len(AF7_TP9),
                            nan_idx_af4 if pd.notna(nan_idx_af4) else len(AF8_TP10))

        # Trim signals to remove NaNs
        AF7_TP9 = AF7_TP9[:first_nan_idx]
        AF8_TP10 = AF8_TP10[:first_nan_idx]


        # Correction
        AF7_TP9 = AF7_TP9 - np.mean(AF7_TP9)
        AF8_TP10 = AF8_TP10 - np.mean(AF8_TP10)

        # Correction on 0 sample
        AF7_TP9_zero_correction = AF7_TP9 - AF7_TP9[0]
        AF8_TP10_zero_correction = AF8_TP10 - AF8_TP10[0]

        # Preprocessing

        AF7_TP9_zero_correction_filtered = preprocess_eeg(AF7_TP9_zero_correction, fs=sampling_frequency)
        AF8_TP10_zero_correction_filtered = preprocess_eeg(AF8_TP10_zero_correction, fs=sampling_frequency) 
    

        AF7_TP9_processed = preprocess_eeg(AF7_TP9, fs=sampling_frequency)
        AF8_TP10_processed = preprocess_eeg(AF8_TP10, fs=sampling_frequency)


        print("-------01/ Check lengths:-----")
        print(len(AF7_TP9), len(AF8_TP10), "original lengths")
        print(len(AF7_TP9_processed), len(AF8_TP10_processed),  "processed lengths")

        print("-------02/ Check correlation:-----")
        range_list = [[0, min(len(AF7_TP9_processed), len(AF8_TP10_processed))]]
        min_length = min(len(AF7_TP9_processed), len(AF8_TP10_processed))
        BL_corr, BL_p_val = pearsonr(AF7_TP9_processed[:min_length], AF8_TP10_processed[:min_length])
        print(f"BL Pearson correlation: {BL_corr:.4f}, p-value: {BL_p_val:.4f}", "status: ", "GOOD" if BL_corr > 0.25 else "BAD")

        # Check artifact ratio
        print("-------03/ Check artifact ratio:-----")
        artifact_ratio_AF7, artifact_ratio_AF8, status = check_artifacts(AF7_TP9_processed, AF8_TP10_processed, fs=sampling_frequency)
        print(f"AF7 artifact ratio: {100*artifact_ratio_AF7:.4f} %, AF8 artifact ratio: {100*artifact_ratio_AF8:.4f} %, Status: {status}")


        # Stack signals: shape must be (n_channels, n_samples)
        min_length = min(map(len, [AF7, AF8, TP9, TP10, AF7_TP9, AF8_TP10, AF7_TP9_processed, AF8_TP10_processed, AF7_TP9_zero_correction_filtered, AF8_TP10_zero_correction_filtered]))
        AF7 = AF7[:min_length]
        AF8 = AF8[:min_length]
        TP9 = TP9[:min_length]
        TP10 = TP10[:min_length]
        AF7_TP9 = AF7_TP9[:min_length]
        AF8_TP10 = AF8_TP10[:min_length]
        AF7_TP9_processed = AF7_TP9_processed[:min_length]
        AF8_TP10_processed = AF8_TP10_processed[:min_length]
        AF7_TP9_zero_correction_filtered = AF7_TP9_zero_correction_filtered[:min_length]
        AF8_TP10_zero_correction_filtered = AF8_TP10_zero_correction_filtered[:min_length]

        signals = np.vstack([AF7, AF8, TP9, TP10, AF7_TP9, AF8_TP10, AF7_TP9_processed, AF8_TP10_processed, AF7_TP9_zero_correction_filtered, AF8_TP10_zero_correction_filtered]).astype(np.float32)

        # Create channel metadata
        signal_headers = []
        for label, signal in zip(['AF7', 'AF8', 'TP9', 'TP10', 'AF7_TP9', 'AF8_TP10', 'AF7_TP9_processed', 'AF8_TP10_processed', 'AF7_TP9_zero_correction_filtered', 'AF8_TP10_zero_correction_filtered' ], signals):
            signal_headers.append({
                'label': label,
                'dimension': 'uV',
                'sample_frequency': sampling_rate,  
                'physical_min': signal.min(),
                'physical_max': signal.max(),
                'digital_min': -32768,
                'digital_max': 32767,
                'transducer': '',
                'prefilter': ''
            })

        # Write EDF file
        highlevel.write_edf(
            edf_path,
            signals,
            signal_headers,
            file_type=FILETYPE_EDFPLUS
        )

        print(f"Converted: {csv_file} → {edf_path}")

        print()


def check_artifacts(AF3_processed, AF4_processed, fs = 244, 
                         amplitude_threshold = 100, decision_threshold = 0.1):
    """
    Check artifact ratio of signal
    -  af3_processed: preprocessed AF3 signal in microvolts
    -  af4_processed: preprocessed AF4 signal in microvolts
    -  fs: sampling frequency in Hz
    amplitude_threshold: in microvolts
    """

    # Count good samples per channel
    good_AF3 = np.abs(AF3_processed) <= amplitude_threshold
    good_AF4 = np.abs(AF4_processed) <= amplitude_threshold

    artifact_ratio_AF3 = 1 - np.sum(good_AF3) / len(AF3_processed)
    artifact_ratio_AF4 = 1 - np.sum(good_AF4) / len(AF4_processed)

    # Determine quality per channel
    is_good_AF3 = artifact_ratio_AF3 <= decision_threshold
    is_good_AF4 = artifact_ratio_AF4 <= decision_threshold

    # Segment is only good if both channels are good
    is_good_segment = is_good_AF3 and is_good_AF4
    status = "GOOD" if is_good_segment else "BAD"

    return artifact_ratio_AF3, artifact_ratio_AF4, status


if __name__ == '__main__':
    csv_folder_path = '00_MUSE2_data-EEG'
    edf_folder_path = '01_MUSE2_data-EDF'
    sampling_rate = 256  # Hz
    convert_csv_to_edf(csv_folder_path, edf_folder_path, sampling_rate)
    