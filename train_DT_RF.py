import pandas as pd
import numpy as np
import os
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load dữ liệu
df = pd.read_csv("03_Features_extraction/all_features.csv")

# Tách X (36 cột feature) và y (nhãn)
X = df.drop(columns=["label", "session_id"])
y = df["label"]
groups = df["session_id"]

print(f"X shape: {X.shape}")
print(f"y distribution:\n{y.value_counts()}")
print(f"Sessions: {groups.nunique()}")


def evaluate_model(model, X, y, cv, protocol_name, model_name, groups=None):
    '''
    Chạy 5-fold cross-validation, in kết quả đánh giá.

    input:
        model: DecisionTreeClassifier hoặc RandomForestClassifier
        X: ma trận feature
        y: mảng nhãn
        cv: StratifiedKFold hoặc GroupKFold
        protocol_name: tên protocol (để in)
        model_name: tên model (để in)
        groups: session_id (chỉ cần cho GroupKFold)
    '''
    print(f"\n{'='*60}")
    print(f"Model: {model_name} | Protocol: {protocol_name}")
    print(f"{'='*60}")

    y_pred = cross_val_predict(model, X, y, cv=cv, groups=groups)

    acc = accuracy_score(y, y_pred)
    print(f"\nAccuracy: {acc:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y, y_pred))
    print(f"Confusion Matrix:")
    print(confusion_matrix(y, y_pred))

    return acc

from sklearn.model_selection import GridSearchCV

def tune_model(model, param_grid, X, y, cv, protocol_name, model_name, groups=None):
    '''
    Tìm bộ tham số tốt nhất bằng GridSearchCV.

    input:
        model: model chưa fit
        param_grid: dict các tham số cần thử
        X, y: dữ liệu
        cv: StratifiedKFold hoặc GroupKFold
        protocol_name, model_name: tên để in
        groups: session_id (chỉ cần cho GroupKFold)
    output:
        best_params: bộ tham số tốt nhất
        best_score: accuracy trung bình tốt nhất (cross-validated)
    '''
    print(f"\n{'='*60}")
    print(f"TUNING: {model_name} | {protocol_name}")
    print(f"{'='*60}")

    grid = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )

    grid.fit(X, y, groups=groups)

    print(f"\nBest params: {grid.best_params_}")
    print(f"Best CV accuracy: {grid.best_score_:.4f}")

    return grid.best_params_, grid.best_score_

if __name__ == "__main__":
    #B1: Train với tham số MẶC ĐỊNH
    # 2 loại model
    models = {
        "DecisionTree": DecisionTreeClassifier(random_state=42),
        "RandomForest": RandomForestClassifier(random_state=42),
    }

    # 2 protocol
    cv_session_dep = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_session_indep = GroupKFold(n_splits=5)

    results = []

    for model_name, model in models.items():
        # Protocol 1: Session-dependence
        acc1 = evaluate_model(
            model, X, y,
            cv=cv_session_dep,
            protocol_name="Session-dependence",
            model_name=model_name
        )
        results.append((model_name, "Session-dependence", acc1))

        # Protocol 2: Session-independence
        acc2 = evaluate_model(
            model, X, y,
            cv=cv_session_indep,
            protocol_name="Session-independence",
            model_name=model_name,
            groups=groups
        )
        results.append((model_name, "Session-independence", acc2))

    # Tổng hợp kết quả
    print(f"\n{'='*60}")
    print("TỔNG HỢP KẾT QUẢ")
    print(f"{'='*60}")
    for model_name, protocol, acc in results:
        print(f"{model_name:20s} | {protocol:25s} | Accuracy: {acc:.4f}")

    # ============================================================
    # BƯỚC 2: HYPERPARAMETER TUNING
    # ============================================================
    print("\n\n" + "="*60)
    print("BƯỚC 2: HYPERPARAMETER TUNING")
    print("="*60)

    # Tham số cần thử cho Decision Tree
    dt_param_grid = {
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_leaf': [1, 5, 10, 20],
    }

    # Tham số cần thử cho Random Forest
    rf_param_grid = {
        'n_estimators': [25, 50, 100],
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_leaf': [1, 5, 10, 20],
    }

    tune_results = []

    # --- Decision Tree ---
    best_params, best_score = tune_model(
        DecisionTreeClassifier(random_state=42),
        dt_param_grid, X, y,
        cv=cv_session_dep,
        protocol_name="Session-dependence",
        model_name="DecisionTree"
    )
    tune_results.append(("DecisionTree", "Session-dep", best_params, best_score))

    best_params, best_score = tune_model(
        DecisionTreeClassifier(random_state=42),
        dt_param_grid, X, y,
        cv=cv_session_indep,
        protocol_name="Session-independence",
        model_name="DecisionTree",
        groups=groups
    )
    tune_results.append(("DecisionTree", "Session-indep", best_params, best_score))

    # --- Random Forest ---
    best_params, best_score = tune_model(
        RandomForestClassifier(random_state=42),
        rf_param_grid, X, y,
        cv=cv_session_dep,
        protocol_name="Session-dependence",
        model_name="RandomForest"
    )
    tune_results.append(("RandomForest", "Session-dep", best_params, best_score))

    best_params, best_score = tune_model(
        RandomForestClassifier(random_state=42),
        rf_param_grid, X, y,
        cv=cv_session_indep,
        protocol_name="Session-independence",
        model_name="RandomForest",
        groups=groups
    )
    tune_results.append(("RandomForest", "Session-indep", best_params, best_score))

    # Tổng hợp
    print(f"\n{'='*60}")
    print("TỔNG HỢP TUNING")
    print(f"{'='*60}")
    for model_name, protocol, params, score in tune_results:
        print(f"{model_name:15s} | {protocol:15s} | Acc={score:.4f} | {params}")

    # ============================================================
    # BƯỚC 3: TRAIN MODEL CUỐI CÙNG VÀ LƯU
    # ============================================================
    import joblib

    print("\n\n" + "="*60)
    print("BƯỚC 3: TRAIN MODEL CUỐI CÙNG")
    print("="*60)

    output_model_dir = "04_Models"

    # Model 1: Decision Tree (best params từ session-independence)
    final_dt = DecisionTreeClassifier(
        max_depth=7,
        min_samples_leaf=20,
        random_state=42
    )
    final_dt.fit(X, y)

    dt_path = os.path.join(output_model_dir, "final_model_decision_tree.pkl")
    joblib.dump(final_dt, dt_path)
    print(f"\nDecisionTree trained on {len(X)} samples")
    print(f"  Params: max_depth=7, min_samples_leaf=20")
    print(f"  Saved: {dt_path}")

    # Model 2: Random Forest (best params từ session-independence)
    final_rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        min_samples_leaf=20,
        random_state=42
    )
    final_rf.fit(X, y)

    rf_path = os.path.join(output_model_dir, "final_model_random_forest.pkl")
    joblib.dump(final_rf, rf_path)
    print(f"\nRandomForest trained on {len(X)} samples")
    print(f"  Params: n_estimators=100, max_depth=None, min_samples_leaf=20")
    print(f"  Saved: {rf_path}")

    # Kiểm tra nhanh: load lại model, predict thử 1 dòng
    loaded_dt = joblib.load(dt_path)
    loaded_rf = joblib.load(rf_path)

    sample = X.iloc[[0]]
    print(f"\nKiểm tra load lại model:")
    print(f"  DecisionTree predict: {loaded_dt.predict(sample)[0]}")
    print(f"  RandomForest predict: {loaded_rf.predict(sample)[0]}")
    print(f"  Nhãn thật:            {y.iloc[0]}")

    print(f"\n{'='*60}")
    print("HOÀN TẤT")
    print(f"{'='*60}")
    print(f"2 model đã lưu tại: {output_model_dir}/")
    print(f"  - final_model_decision_tree.pkl")
    print(f"  - final_model_random_forest.pkl")