"""
Tune XGBoost 3 lớp (Break/Focus/Relax) bằng Optuna TPE + nested CV theo session.
Quy trình và cách đọc kết quả: tune-xgb_workflow.md

Input : 03_Features_extraction/all_features.csv
Output: models_v01/tune/ (log_tune.txt, trials_*.csv, outer_results.csv,
        test_report.txt, best_params.json)
        models_v01/xgboost_real-time_tuned.pkl  (chỉ khi tune được chấp nhận)

Chạy  : venv/bin/python tune_xgboost.py     (chạy thử: đặt N_TRIALS = 5)
"""
import json
import os
import time
import warnings

import joblib
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupKFold, KFold

FEATURES_PATH = "03_Features_extraction/all_features.csv"
OUT_DIR = "models_v01/tune"
MODEL_PATH = "models_v01/xgboost_real-time_tuned.pkl"
CLASS_NAMES = ['Break', 'Focus', 'Relax']

SEED = 42
N_TRIALS = 100          # mỗi study
N_STARTUP = 20          # số trial ngẫu nhiên đầu
OUTER_FOLDS = 5         # giống train_xgboost_3-classes.py
INNER_FOLDS = 4         # trong fold ngoài
FINAL_FOLDS = 5         # tune model realtime trên cả 20 session
ES_SESSIONS = 2         # số session dành cho early stopping
EARLY_STOPPING = 50
SEARCH_LR, SEARCH_TREES = 0.1, 2000
FINAL_LR, FINAL_TREES = 0.02, 10000

BASELINE = dict(n_estimators=25, max_depth=3, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8)

# predict dữ liệu CPU bằng model GPU: chỉ là cảnh báo hiệu năng
warnings.filterwarnings("ignore", message=".*mismatched devices.*")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text, flush=True)
    with open(os.path.join(OUT_DIR, "log_tune.txt"), "a", encoding="utf-8") as f:
        f.write(text + "\n")


def new_model(**params):
    return xgb.XGBClassifier(
        objective="multi:softprob", num_class=len(CLASS_NAMES),
        tree_method="hist", device="cuda", random_state=SEED, **params
    )


def score(y_true, y_pred):
    labels = list(range(len(CLASS_NAMES)))
    recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        **{f"recall_{name}": float(r) for name, r in zip(CLASS_NAMES, recall)},
    }


def make_inner_folds(groups, idx, n_splits):
    """Chia idx theo session thành các bộ (fit, early stopping, chấm điểm)."""
    rng = np.random.default_rng(SEED)
    folds = []
    for tr, sc in GroupKFold(n_splits=n_splits).split(idx, groups=groups[idx]):
        train_idx, score_idx = idx[tr], idx[sc]
        es_sessions = rng.choice(np.unique(groups[train_idx]), ES_SESSIONS, replace=False)
        is_es = np.isin(groups[train_idx], es_sessions)
        fit_idx, es_idx = train_idx[~is_es], train_idx[is_es]
        parts = [set(groups[p]) for p in (fit_idx, es_idx, score_idx)]
        assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]), "Rò rỉ session"
        folds.append((fit_idx, es_idx, score_idx))
    return folds


def cross_validate(X, y, folds, params, learning_rate, max_trees):
    """Trả về điểm và best_iteration từng fold."""
    scores, iterations = [], []
    for fit_idx, es_idx, score_idx in folds:
        clf = new_model(**params, learning_rate=learning_rate, n_estimators=max_trees,
                        early_stopping_rounds=EARLY_STOPPING, eval_metric="mlogloss")
        clf.fit(X[fit_idx], y[fit_idx], eval_set=[(X[es_idx], y[es_idx])], verbose=False)
        scores.append(score(y[score_idx], clf.predict(X[score_idx])))   # predict dùng best_iteration
        iterations.append(int(clf.best_iteration))
    return scores, iterations


def tune(X, y, folds, name):
    """Bước 2-4: tìm tham số, chọn bộ ổn định, hạ learning rate và tìm số cây."""
    def objective(trial):
        params = dict(
            max_depth=trial.suggest_int("max_depth", 2, 6),
            min_child_weight=trial.suggest_float("min_child_weight", 1, 50, log=True),
            gamma=trial.suggest_float("gamma", 0, 5),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 0.1, 10, log=True),
        )
        scores, iterations = cross_validate(X, y, folds, params, SEARCH_LR, SEARCH_TREES)
        accs = [s["acc"] for s in scores]
        trial.set_user_attr("std", float(np.std(accs)))
        trial.set_user_attr("fold_scores", scores)
        trial.set_user_attr("best_iterations", iterations)
        return float(np.mean(accs))

    def progress(study, trial):
        if (trial.number + 1) % 10 == 0:
            log(f"  [{name}] trial {trial.number + 1}/{N_TRIALS}  best={study.best_value:.4f}")

    # shortcut: không lưu study để chạy tiếp khi bị ngắt; thêm storage sqlite nếu một lần chạy quá lâu
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=N_STARTUP))
    study.optimize(objective, n_trials=N_TRIALS, callbacks=[progress])
    study.trials_dataframe().to_csv(os.path.join(OUT_DIR, f"trials_{name}.csv"), index=False)

    # trong nhóm cách điểm tốt nhất không quá 1 sai số chuẩn: cây nông nhất, rồi std nhỏ nhất
    best = study.best_trial
    threshold = best.value - best.user_attrs["std"] / np.sqrt(len(folds))
    chosen = min((t for t in study.trials if t.value is not None and t.value >= threshold),
                 key=lambda t: (t.params["max_depth"], t.user_attrs["std"], -t.value))

    scores, iterations = cross_validate(X, y, folds, chosen.params, FINAL_LR, FINAL_TREES)
    accs = [s["acc"] for s in scores]
    n_trees = int(np.median(iterations)) + 1      # best_iteration đếm từ 0
    log(f"  [{name}] best={best.value:.4f} | chọn trial {chosen.number} ({chosen.value:.4f}) | "
        f"lr={FINAL_LR}: {np.mean(accs):.4f} ± {np.std(accs):.4f}, số cây={n_trees} {iterations}")
    return {
        "params": {**chosen.params, "learning_rate": FINAL_LR, "n_estimators": n_trees},
        "inner_acc": float(np.mean(accs)),
        "inner_std": float(np.std(accs)),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    open(os.path.join(OUT_DIR, "log_tune.txt"), "w").close()
    t0 = time.time()

    df = pd.read_csv(FEATURES_PATH)
    feature_cols = [c for c in df.columns if c not in ("label", "session_id")]
    assert len(feature_cols) == 36, f"Cần 36 feature, đang có {len(feature_cols)}"
    assert df["label"].isin(CLASS_NAMES).all(), f"Có nhãn ngoài {CLASS_NAMES}"
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["label"].map(CLASS_NAMES.index).to_numpy(dtype=np.int64)
    groups = df["session_id"].to_numpy()
    sessions = df["session_id"].unique()
    log(f"Data: {X.shape}, {len(sessions)} session | N_TRIALS={N_TRIALS}")

    # ── Vòng ngoài ────────────────────────────────
    rows, report = [], []
    cm = {"tuned": 0, "baseline": 0}
    outer = KFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, test_s) in enumerate(outer.split(sessions)):
        test_mask = np.isin(groups, sessions[test_s])
        train_idx, test_idx = np.where(~test_mask)[0], np.where(test_mask)[0]
        log(f"\n==== Fold ngoài {fold} | test: {list(sessions[test_s])} ====")

        result = tune(X, y, make_inner_folds(groups, train_idx, INNER_FOLDS), f"fold{fold}")

        row = {"fold": fold, "test_sessions": " ".join(sessions[test_s]),
               "inner_acc": result["inner_acc"], "inner_std": result["inner_std"]}
        for name, params in (("tuned", result["params"]), ("baseline", BASELINE)):
            clf = new_model(**params)
            clf.fit(X[train_idx], y[train_idx])           # bước 5: refit trên 16 session
            pred = clf.predict(X[test_idx])
            s = score(y[test_idx], pred)
            fold_cm = confusion_matrix(y[test_idx], pred, labels=range(len(CLASS_NAMES)))
            cm[name] = cm[name] + fold_cm
            row.update({f"{name}_{k}": v for k, v in s.items()})
            per_session = {sid: round(float(accuracy_score(y[test_idx][groups[test_idx] == sid],
                                                           pred[groups[test_idx] == sid])), 4)
                           for sid in sessions[test_s]}
            report.append(f"Fold {fold} - {name}: {s}\n  theo session: {per_session}\n{fold_cm}")
        row["d"] = row["tuned_acc"] - row["baseline_acc"]
        row["params"] = json.dumps(result["params"])
        rows.append(row)
        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "outer_results.csv"), index=False)
        log(f"  TEST: tuned={row['tuned_acc']:.4f}  baseline={row['baseline_acc']:.4f}  d={row['d']:+.4f}")

    # ── Tổng hợp ──────────────────────────────────
    res = pd.DataFrame(rows)
    d = res["d"].to_numpy()
    se = d.std(ddof=1) / np.sqrt(len(d))
    accepted = bool((d > 0).sum() >= 4 and d.mean() > se)

    summary = ["", "==== TỔNG HỢP VÒNG NGOÀI ===="]
    for name in ("tuned", "baseline"):
        for metric in ["acc", "f1"] + [f"recall_{c}" for c in CLASS_NAMES]:
            v = res[f"{name}_{metric}"]
            summary.append(f"{name:<9}{metric:<14}{v.mean():.4f} ± {v.std(ddof=0):.4f}")
        summary.append(f"Confusion matrix gộp ({name}), thứ tự {CLASS_NAMES}:\n{cm[name]}")
    summary.append(f"d từng fold: {np.round(d, 4).tolist()} | dương: {(d > 0).sum()}/{len(d)} "
                   f"| trung bình {d.mean():+.4f} | sai số chuẩn {se:.4f}")
    low = res[res["tuned_acc"] < res["inner_acc"] - 2 * res["inner_std"]]["fold"].tolist()
    if low:
        summary.append(f"CẢNH BÁO: fold {low} test thấp hơn vòng trong quá 2 std -> kiểm tra các session.")
    summary.append("Tham số từng fold (kiểm tra độ ổn định):\n"
                   + pd.DataFrame([json.loads(p) for p in res["params"]]).round(4).to_string())
    summary.append("KẾT LUẬN: " + ("DÙNG quy trình tune." if accepted
                                   else "Chưa coi là cải thiện, GIỮ Baseline."))
    log("\n".join(summary))
    with open(os.path.join(OUT_DIR, "test_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report + summary) + "\n")

    # ── Model realtime ────────────────────────────
    if accepted:
        log("\n==== TUNE MODEL REALTIME TRÊN CẢ 20 SESSION ====")
        all_idx = np.arange(len(y))
        result = tune(X, y, make_inner_folds(groups, all_idx, FINAL_FOLDS), "final")
        model = new_model(**result["params"])
        model.fit(X, y)
        model.set_params(device="cpu")      # để load được trên máy không có GPU
        joblib.dump({"model": model, "classes": CLASS_NAMES, "feature_cols": feature_cols}, MODEL_PATH)
        with open(os.path.join(OUT_DIR, "best_params.json"), "w", encoding="utf-8") as f:
            json.dump({**result, "sessions": sessions.tolist()}, f, indent=2)
        log(f"Đã lưu model: {MODEL_PATH} (điểm CV bước này chỉ để chọn tham số, không dùng để báo cáo)")
    else:
        log(f"Không tạo model mới. Nếu {MODEL_PATH} đã tồn tại thì đó là của lần chạy trước.")

    log(f"\nThời gian: {(time.time() - t0) / 60:.1f} phút")


if __name__ == "__main__":
    main()
