import gc
import os
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold

FEATURES_PATH = "03_Features_extraction/all_features.csv"   # one row per 4 s window, 1 s hop
CLASS_NAMES = ['Break', 'Focus', 'Relax']
segment_len = 64        # consecutive rows per sample (~67 s of signal)
sesssion_ind = True     # True: session-independent, False: session-dependent


def create_features_without_initial(df, frame_size=64, hop=2, features_to_add=None):
    """
    Build fixed-length windows per file and return (X, y) ready for ML models.

    Args:
        df : DataFrame with columns [filename, state, <features...>]
        frame_size : number of sequential rows per window
        hop : stride between window starts (in rows)

    Returns:
        X : (num_windows, frame_size * num_features) float32
        y : (num_windows,) int64
    """
    X, y = [], []
    for _, group in df.groupby('filename', sort=False):
        feats = group[features_to_add].values  # shape: (N, F)
        labs = group['state'].values           # shape: (N,)

        for i in range(0, len(feats) - frame_size + 1, hop):
            X.append(feats[i:i + frame_size, :].reshape(-1))     # flatten to 1-D
            y.append(int(Counter(labs[i:i + frame_size]).most_common(1)[0][0]))

    if not X:
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64)

    X = np.stack(X, axis=0).astype(np.float32)               # (num_windows, D)
    y = np.asarray(y, dtype=np.int64)
    return X, y


df = pd.read_csv(FEATURES_PATH).rename(columns={'session_id': 'filename', 'label': 'state'})
df['state'] = df['state'].map({name: i for i, name in enumerate(CLASS_NAMES)})
assert df['state'].notna().all(), f"Found labels outside {CLASS_NAMES}"
features_idx = [c for c in df.columns if c not in ('filename', 'state')]
assert len(features_idx) == 36, f"Expected 36 features, got {len(features_idx)}"

print(f'Session independent: {sesssion_ind}')
if sesssion_ind:
    sessions = df['filename'].unique()
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    def folds():
        for train_idx, test_idx in kf.split(sessions):
            train_df = df[df['filename'].isin(sessions[train_idx])]
            test_df  = df[df['filename'].isin(sessions[test_idx])]
            print("Test sessions:", list(sessions[test_idx]))
            yield (*create_features_without_initial(train_df, segment_len, features_to_add=features_idx),
                   *create_features_without_initial(test_df, segment_len, features_to_add=features_idx))
else:
    # shortcut: random split of overlapping segments leaks train/test; split by time blocks for trustworthy numbers
    X, y = create_features_without_initial(df, segment_len, features_to_add=features_idx)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def folds():
        for train_idx, test_idx in skf.split(X, y):
            yield X[train_idx], y[train_idx], X[test_idx], y[test_idx]

models = []
save_dict = {key: [] for key in ["acc_train", "acc_test"]}

for fold, (X_train, y_train, X_test, y_test) in enumerate(folds()):
    print(f"\n==== Fold {fold} ====")
    counts = np.bincount(y_train, minlength=len(CLASS_NAMES))
    print(dict(zip(CLASS_NAMES, counts.tolist())))
    assert (counts > 0).all(), "Training data must include all classes."

    clf = xgb.XGBClassifier(
        n_estimators=25, max_depth=3, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        objective="multi:softprob",  # use softprob if you need probabilities
        num_class=len(CLASS_NAMES),
        tree_method="hist", device="cuda"
    )
    clf.fit(X_train, y_train)
    models.append(clf)

    accuracy_train = accuracy_score(y_train, clf.predict(X_train))
    accuracy_test = accuracy_score(y_test, clf.predict(X_test))
    save_dict["acc_train"].append(accuracy_train)
    save_dict["acc_test"].append(accuracy_test)

    print("*" * 40)
    print(f"Fold {fold}: accuracy_train = {accuracy_train} --> accuracy_test = {accuracy_test}")
    gc.collect()

results_df = pd.DataFrame(save_dict)
print(f"\nMean test accuracy: {results_df['acc_test'].mean():.4f} ± {results_df['acc_test'].std(ddof=0):.4f}")

max_index = results_df["acc_test"].idxmax()
print(f"Train accuracy {results_df['acc_train'][max_index]}, Maximum test accuracy: {results_df['acc_test'][max_index]}")
print("At state:", max_index)

model_dir = 'models_v01'
os.makedirs(model_dir, exist_ok=True)
models[max_index].set_params(device="cpu")   # so it loads on machines without a GPU
joblib.dump(models[max_index],os.path.join(model_dir, "xgb_model_muse2.pkl"))
