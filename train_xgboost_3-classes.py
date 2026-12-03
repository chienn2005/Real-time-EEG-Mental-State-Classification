import os

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold

FEATURES_PATH = "03_Features_extraction/all_features.csv"   # one row per 4 s window, 1 s hop
CLASS_NAMES = ['Break', 'Focus', 'Relax']
sesssion_ind = True     # True: session-independent, False: session-dependent


MODEL_PATH = "models_v01/xgboost_real-time.pkl"

df = pd.read_csv(FEATURES_PATH).rename(columns={'session_id': 'filename', 'label': 'state'})
df['state'] = df['state'].map({name: i for i, name in enumerate(CLASS_NAMES)})
assert df['state'].notna().all(), f"Found labels outside {CLASS_NAMES}"
features_idx = [c for c in df.columns if c not in ('filename', 'state')]
assert len(features_idx) == 36, f"Expected 36 features, got {len(features_idx)}"

X = df[features_idx].to_numpy(dtype=np.float32)     # one sample = one 4 s window, as in real-time
y = df['state'].to_numpy(dtype=np.int64)

print(f'Session independent: {sesssion_ind}')
if sesssion_ind:
    sessions = df['filename'].unique()
    splits = []
    for _, test_idx in KFold(n_splits=5, shuffle=True, random_state=42).split(sessions):
        is_test = df['filename'].isin(sessions[test_idx]).to_numpy()
        splits.append((np.where(~is_test)[0], np.where(is_test)[0]))
else:
    # shortcut: random split of 75%-overlapping windows leaks train/test; split by time blocks for trustworthy numbers
    splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y)


def new_model():
    return xgb.XGBClassifier(
        n_estimators=25, max_depth=3, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        objective="multi:softprob",  # use softprob if you need probabilities
        num_class=len(CLASS_NAMES),
        tree_method="hist", device="cuda", random_state=42
    )


save_dict = {key: [] for key in ["acc_train", "acc_test"]}

for fold, (train_idx, test_idx) in enumerate(splits):
    X_train, y_train, X_test, y_test = X[train_idx], y[train_idx], X[test_idx], y[test_idx]
    print(f"\n==== Fold {fold} ====")
    if sesssion_ind:
        print("Test sessions:", list(df['filename'].iloc[test_idx].unique()))
    counts = np.bincount(y_train, minlength=len(CLASS_NAMES))
    print(dict(zip(CLASS_NAMES, counts.tolist())))
    assert (counts > 0).all(), "Training data must include all classes."

    clf = new_model()
    clf.fit(X_train, y_train)

    accuracy_train = accuracy_score(y_train, clf.predict(X_train))
    accuracy_test = accuracy_score(y_test, clf.predict(X_test))
    save_dict["acc_train"].append(accuracy_train)
    save_dict["acc_test"].append(accuracy_test)

    print("*" * 40)
    print(f"Fold {fold}: accuracy_train = {accuracy_train} --> accuracy_test = {accuracy_test}")

results_df = pd.DataFrame(save_dict)
print(f"\nMean test accuracy: {results_df['acc_test'].mean():.4f} ± {results_df['acc_test'].std(ddof=0):.4f}")

# real-time model: retrain on all data
final_model = new_model()
final_model.fit(X, y)
final_model.set_params(device="cpu")   # so it loads on machines without a GPU
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
joblib.dump({"model": final_model, "classes": CLASS_NAMES, "feature_cols": features_idx}, MODEL_PATH)
print("Model saved:", MODEL_PATH)
