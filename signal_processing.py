import numpy as np
import pandas as pd
import scipy
import os

class WindowIIRNotchFilter():
    '''
    Class for real time IIR notch filtering.
    '''

    def __init__(self, w0, Q, fs):
        '''
        Arguments:
            w0: Center frequency of notch filter.
            Q: Quality factory of notch filter.
            fs: Sampling rate of signal that filtering will be performed on.
        '''
        self.w0 = w0
        self.Q = Q
        self.fs = fs
        self.initialize_filter_params()

    def initialize_filter_params(self):
        '''
        Initialize IIR notch filter parameters.
        '''
        self.b, self.a = scipy.signal.iirnotch(self.w0, self.Q, self.fs)
        self.z = scipy.signal.lfilter_zi(self.b, self.a)

    def filter_data(self, x):
        '''
        Apply notch filter to signal sample x.

        input:
            x: Window of signal data
        output:
            result: Filtered signal data
        '''
        result, zf = scipy.signal.lfilter(self.b, self.a, x, -1, self.z)
        self.z = zf
        return np.array(result)


class DCBlockingFilter:
    '''
    Class for window-based time DC Blocking filtering.
    '''

    def __init__(self, alpha=0.99):
        '''
        Arguments:
            alpha: Adaptation time-constant for DC drift
        '''
        self.alpha = alpha
        self.initialize_filter_params()

    def initialize_filter_params(self):
        '''
        Initialize filter parameters.
        '''
        self.b = [1, -1]
        self.a = [1, -1 * self.alpha]
        self.zi = scipy.signal.lfilter_zi(self.b, self.a)
        #Nhận hệ số a, b và trả về giá trị khởi tạo cho zi

    def filter_data(self, x):
        '''
        Apply filter to signal sample x.

        input:
            x: Window of signal data
        output:
            result: Filtered signal data
        '''
        result, zf = scipy.signal.lfilter(self.b, self.a, x, zi=self.zi)
        self.zi = zf
        return np.array(result)


class WindowFilter():
    '''
    Sliding window filtering class for de-noising slow wave data in deep sleep epochs.
    '''

    def __init__(self, filters):
        '''
        Arguments:
            filters: list of RealTime filter objects
        '''
        self.filters = filters

    def initialize_filter_params(self):
        '''
        Initializes RealTime filter object parameters.
        '''
        for filt in self.filters:
            filt.initialize_filter_params()

    def filter_data(self, x):
        '''
        Apply RealTime filters to signal sample x.

        input:
            x: Window of signal data
        output:
            result: Filtered signal data
        '''
        for filt in self.filters:
            x = filt.filter_data(x)
        return x


class WindowButterBandpassFilter():
    '''
    Class for real time Butterworth Bandpass filtering.
    '''

    def __init__(self, order, low, high, fs):
        '''
        Arguments:
            order: Bandpass filter order.
            low: Lower cutoff frequency (Hz).
            high: Higher cutoff frequency (Hz).
            fs: Sampling rate of signal that filtering will be performed on.
        '''
        self.order = order
        self.low = low
        self.high = high
        self.fs = fs
        self.initialize_filter_params()

    def initialize_filter_params(self):
        '''
        Initialize filter parameters.
        '''
        self.b, self.a = scipy.signal.butter(self.order, [self.low, self.high], btype='band', fs=self.fs)
        self.z = scipy.signal.lfilter_zi(self.b, self.a)

    def filter_data(self, x):
        '''
        Apply bandpass filter to signal sample x.

        input:
            x: Window of signal data
        output:
            result: Filtered signal data
        '''
        x = np.reshape(x, (-1,))
        result, zf = scipy.signal.lfilter(self.b, self.a, x, zi=self.z)
        self.z = zf
        return np.array(result)

def save_filtered_csv(input_path, output_dir, af7_tp9, af8_tp10):
    base_name = os.path.basename(input_path)
    name_no_ext = os.path.splitext(base_name)[0]
    output_name = f"{name_no_ext}_filtered.csv"
    output_path = os.path.join(output_dir, output_name)

    df_filtered = pd.DataFrame({
        "AF7_TP9": af7_tp9,
        "AF8_TP10": af8_tp10
    })

    df_filtered.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")
    return output_path

def create_filter_chain(fs):
    return WindowFilter([
        DCBlockingFilter(alpha=0.99),
        WindowIIRNotchFilter(60, 12, fs),
        WindowIIRNotchFilter(50, 5, fs),
        WindowIIRNotchFilter(25, 10, fs),
        WindowButterBandpassFilter(3, 1, 50, fs)
    ])

if __name__ == "__main__":
    fs = 256 
    window_len = fs

    def signalprocessing(raw_data, window_len, eeg_filter):
        filtered_signal = []
        total_samples = len(raw_data)

        for i in range(0, total_samples, window_len):
            window = raw_data[i:i + window_len]
            if len(window) < window_len:
                break
            filtered_window = eeg_filter.filter_data(window)
            filtered_signal.extend(filtered_window)

        return np.array(filtered_signal)

    #csv_folder_path = "00_MUSE_data-eeg"
    csv_folder_path = "05_data_test"
    csv_files = [f for f in os.listdir(csv_folder_path) if f.endswith('.csv')]

    count = 0
    for csv_file in csv_files:
        csv_path = os.path.join(csv_folder_path, csv_file)
        
        df = pd.read_csv(csv_path)
        diff_left = (df["AF7"] - df["TP9"]).to_numpy()      #AF7-AF9
        diff_right = (df["AF8"] - df["TP10"]).to_numpy()    #AF8-AF10

        eeg_filter_left = create_filter_chain(fs)
        eeg_filter_right = create_filter_chain(fs)

        AF7_AF9 = signalprocessing(diff_left, window_len = fs, eeg_filter = eeg_filter_left)
        AF8_AF10 = signalprocessing(diff_right, window_len = fs, eeg_filter = eeg_filter_right)

        #output_dir = "02_preprocessed_eeg_data"
        output_dir = "06_features_test"
        save_filtered_csv(csv_path, output_dir, AF7_AF9, AF8_AF10)

        count +=1
    print(count)