"""
train_xgboost.py
────────────────────────────────────────────────────────────────
Train XGBoost classifier cho EEG Focus/Break/Relax.

Input : 03_Features_extraction/all_features.csv
Output: 04_Models/final_model_xgboost.pkl
        04_Models/confusion_matrix_XGBoost_dependent.png
        04_Models/confusion_matrix_XGBoost_independent.png

Hai chiến lược đánh giá:
  A. Session-dependent  — 5-fold StratifiedKFold trên toàn bộ windows
  B. Session-independent — LeaveOneGroupOut theo session_id
────────────────────────────────────────────────────────────────
"""

import os, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut, cross_validate
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════
FEATURES_PATH = "03_Features_extraction/all_features.csv"
OUTPUT_DIR    = "04_Models"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Cột feature (36 cột)
FEATURE_COLS = [c for c in [
    "left_delta_theta","left_alpha","left_beta_gamma",
    "left_norm_delta","left_norm_theta","left_norm_alpha","left_norm_beta","left_norm_gamma",
    "left_ratio_theta_alpha","left_ratio_theta_beta","left_ratio_beta_alpha",
    "left_ratio_beta_gamma","left_ratio_alpha_gamma",
    "left_std","left_range",
    "left_z_ratio","left_slow_fast_ratio",
    "left_spectral_entropy",
    "right_delta_theta","right_alpha","right_beta_gamma",
    "right_norm_delta","right_norm_theta","right_norm_alpha","right_norm_beta","right_norm_gamma",
    "right_ratio_theta_alpha","right_ratio_theta_beta","right_ratio_beta_alpha",
    "right_ratio_beta_gamma","right_ratio_alpha_gamma",
    "right_std","right_range",
    "right_z_ratio","right_slow_fast_ratio",
    "right_spectral_entropy",
]]

# XGBoost hyperparameters (laptop — không bị ràng buộc Pi 4)
XGB_PARAMS = dict(
    n_estimators     = 300,
    max_depth        = 6,
    learning_rate    = 0.1,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    min_child_weight = 1,
    gamma            = 0,
    reg_alpha        = 0.1,
    reg_lambda       = 1.0,
    use_label_encoder= False,
    eval_metric      = "mlogloss",
    random_state     = 42,
    n_jobs           = -1,
)

SEP  = "─" * 58
SEP2 = "═" * 58


# ══════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════
def plot_confusion_matrix(cm, classes, title, save_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    ax.set(xticks=range(len(classes)), yticks=range(len(classes)),
           xticklabels=classes, yticklabels=classes,
           xlabel="Predicted", ylabel="True", title=title)
    thresh = cm.max() / 2
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i,j]:,}",
                    ha="center", va="center",
                    color="white" if cm[i,j] > thresh else "black")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"  Đã lưu: {save_path}")


def print_metrics(y_true, y_pred, classes, title):
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="weighted")
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)
    print(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  F1 (weighted): {f1:.4f}")
    print()
    print(classification_report(y_true, y_pred,
                                target_names=classes, digits=4))


def measure_inference_time(model, X_sample, n_runs=200):
    """Đo thời gian inference trung bình (ms)."""
    x1 = X_sample[:1]
    # warm-up
    for _ in range(10):
        model.predict(x1)
    t0 = time.perf_counter()
    for _ in range(n_runs):
        model.predict(x1)
    return (time.perf_counter() - t0) / n_runs * 1000


# ══════════════════════════════════════════════════════════════
#  LOAD DATA
# ══════════════════════════════════════════════════════════════
print(SEP2)
print("  1. LOAD DATA")
print(SEP2)

df = pd.read_csv(FEATURES_PATH)
print(f"  Shape : {df.shape}")
print(f"  Nhãn  : {df['label'].value_counts().to_dict()}")
print(f"  Sessions: {df['session_id'].nunique()} — {sorted(df['session_id'].unique())}")

# Xác nhận đủ feature columns
missing = [c for c in FEATURE_COLS if c not in df.columns]
if missing:
    # Thử tìm tên cột thực tế để báo lỗi rõ ràng
    print(f"\n⚠ Không tìm thấy {len(missing)} cột: {missing[:5]}...")
    print(f"  Cột thực tế: {list(df.columns[:5])}...")
    raise ValueError("Feature columns không khớp. Kiểm tra lại FEATURE_COLS.")

X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
groups = df["session_id"].to_numpy()

# Encode label: Break=0, Focus=1, Relax=2 (alphabetical — sklearn default)
le = LabelEncoder()
y  = le.fit_transform(df["label"])
classes = list(le.classes_)
print(f"\n  Label encoding: { {cls: i for i, cls in enumerate(classes)} }")
print(f"  X shape: {X.shape}")
print(f"  y shape: {y.shape}")

# Xử lý NaN/Inf nếu có
n_bad = np.sum(~np.isfinite(X))
if n_bad > 0:
    print(f"\n  ⚠ Có {n_bad} giá trị NaN/Inf — thay bằng 0")
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


# ══════════════════════════════════════════════════════════════
#  ĐÁNH GIÁ A — SESSION-DEPENDENT (5-fold StratifiedKFold)
# ══════════════════════════════════════════════════════════════
print(f"\n{SEP2}")
print("  2. ĐÁNH GIÁ A — SESSION-DEPENDENT (5-fold StratifiedKFold)")
print(f"  (windows từ cùng session có thể vào cả train lẫn test)")
print(SEP2)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

fold_acc, fold_f1 = [], []
y_true_all_dep, y_pred_all_dep = [], []

for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y), 1):
    X_tr, X_te = X[tr_idx], X[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]

    model_fold = XGBClassifier(**XGB_PARAMS)
    model_fold.fit(X_tr, y_tr,
                   eval_set=[(X_te, y_te)],
                   verbose=False)

    y_pred = model_fold.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    f1  = f1_score(y_te, y_pred, average="weighted")
    fold_acc.append(acc)
    fold_f1.append(f1)
    y_true_all_dep.extend(y_te)
    y_pred_all_dep.extend(y_pred)
    print(f"  Fold {fold}: acc={acc:.4f}  f1={f1:.4f}")

print(f"\n  Mean acc : {np.mean(fold_acc):.4f} ± {np.std(fold_acc):.4f}")
print(f"  Mean F1  : {np.mean(fold_f1):.4f} ± {np.std(fold_f1):.4f}")

y_true_dep = np.array(y_true_all_dep)
y_pred_dep = np.array(y_pred_all_dep)
print_metrics(y_true_dep, y_pred_dep, classes, "Tổng hợp Session-Dependent")

cm_dep = confusion_matrix(y_true_dep, y_pred_dep)
plot_confusion_matrix(cm_dep, classes,
    "XGBoost — Session-Dependent (5-fold)",
    os.path.join(OUTPUT_DIR, "confusion_matrix_XGBoost_dependent.png"))


# ══════════════════════════════════════════════════════════════
#  ĐÁNH GIÁ B — SESSION-INDEPENDENT (LeaveOneGroupOut)
# ══════════════════════════════════════════════════════════════
print(f"\n{SEP2}")
print("  3. ĐÁNH GIÁ B — SESSION-INDEPENDENT (LeaveOneGroupOut)")
print(f"  (test session chưa bao giờ xuất hiện trong train)")
print(SEP2)

logo = LeaveOneGroupOut()
n_sessions = logo.get_n_splits(groups=groups)
print(f"  Tổng số session: {n_sessions}")
print()

session_acc, session_f1 = [], []
y_true_all_ind, y_pred_all_ind = [], []

for fold, (tr_idx, te_idx) in enumerate(logo.split(X, y, groups), 1):
    test_session = groups[te_idx][0]
    X_tr, X_te = X[tr_idx], X[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]

    model_fold = XGBClassifier(**XGB_PARAMS)
    model_fold.fit(X_tr, y_tr, verbose=False)

    y_pred = model_fold.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    f1  = f1_score(y_te, y_pred, average="weighted")
    session_acc.append(acc)
    session_f1.append(f1)
    y_true_all_ind.extend(y_te)
    y_pred_all_ind.extend(y_pred)
    print(f"  [{fold:>2}/{n_sessions}] Test={test_session:<8}  acc={acc:.4f}  f1={f1:.4f}")

print(f"\n  Mean acc : {np.mean(session_acc):.4f} ± {np.std(session_acc):.4f}")
print(f"  Mean F1  : {np.mean(session_f1):.4f} ± {np.std(session_f1):.4f}")

y_true_ind = np.array(y_true_all_ind)
y_pred_ind = np.array(y_pred_all_ind)
print_metrics(y_true_ind, y_pred_ind, classes, "Tổng hợp Session-Independent")

cm_ind = confusion_matrix(y_true_ind, y_pred_ind)
plot_confusion_matrix(cm_ind, classes,
    "XGBoost — Session-Independent (LOGO)",
    os.path.join(OUTPUT_DIR, "confusion_matrix_XGBoost_independent.png"))


# ══════════════════════════════════════════════════════════════
#  TRAIN FINAL MODEL TRÊN TOÀN BỘ DATA
# ══════════════════════════════════════════════════════════════
print(f"\n{SEP2}")
print("  4. TRAIN FINAL MODEL (toàn bộ data)")
print(SEP2)

final_model = XGBClassifier(**XGB_PARAMS)
t0 = time.perf_counter()
final_model.fit(X, y, verbose=False)
train_time = time.perf_counter() - t0
print(f"  Train time: {train_time:.2f}s")

# Inference time
inf_ms = measure_inference_time(final_model, X)
print(f"  Inference 1 window: {inf_ms:.3f} ms")

# Feature importance top 10
importances = final_model.feature_importances_
top10_idx = np.argsort(importances)[::-1][:10]
print(f"\n  Top 10 features:")
for i, idx in enumerate(top10_idx, 1):
    print(f"    {i:>2}. {FEATURE_COLS[idx]:<35} {importances[idx]:.4f}")

# Save model + label encoder cùng nhau
save_dict = {
    "model"      : final_model,
    "label_encoder": le,
    "classes"    : classes,
    "feature_cols": FEATURE_COLS,
}
model_path = os.path.join(OUTPUT_DIR, "final_model_xgboost.pkl")
joblib.dump(save_dict, model_path)
print(f"\n  ✓ Đã lưu model: {model_path}")
print(f"    Size: {os.path.getsize(model_path)/1024:.1f} KB")


# ══════════════════════════════════════════════════════════════
#  TÓM TẮT
# ══════════════════════════════════════════════════════════════
print(f"\n{SEP2}")
print("  TÓM TẮT KẾT QUẢ")
print(SEP2)
print(f"  Session-dependent  acc: {np.mean(fold_acc):.4f} ± {np.std(fold_acc):.4f}")
print(f"  Session-independent acc: {np.mean(session_acc):.4f} ± {np.std(session_acc):.4f}")
print(f"  Inference / window : {inf_ms:.3f} ms  (target: < 200ms)")
print(f"  Model saved        : {model_path}")
print(SEP2)