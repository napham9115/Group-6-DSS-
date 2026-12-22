"""
Bước 2: Huấn luyện & Đánh giá Mô hình Đa lớp Sau tuyển dụng
Input : data/processed/HR_DATA_clean.csv
Output:
  - models/best_model.pkl
  - models/model_metrics.csv
  - Cập nhật cờ is_test=1 vào data/processed/HR_DATA_clean.csv
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

CLEAN_PATH = "data/processed/HR_DATA_clean.csv"
MODEL_PATH = "models/best_model.pkl"
METRICS_PATH = "models/model_metrics.csv"

RANDOM_STATE = 42
NUM_FEATURES = ["tenure_days", "KN"]
CAT_FEATURES = ["work_location", "PT", "SP", "CB", "NG", "HD", "CH"]


def build_preprocessor(num_cols, cat_cols):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def get_models():
    return {
        "Dummy (Most Frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, random_state=RANDOM_STATE),
        "KNN (k=7)": KNeighborsClassifier(n_neighbors=7),
    }


def main():
    os.makedirs("models", exist_ok=True)
    full_df = pd.read_csv(CLEAN_PATH)

    # Lọc tập sau tuyển dụng (bỏ ZA - Tuyển mới)
    df = full_df.loc[full_df["is_post_hire"] == 1].copy()
    cat_cols = [c for c in CAT_FEATURES if c in df.columns]
    feature_cols = NUM_FEATURES + cat_cols

    X = df[feature_cols]
    y = df["target"]

    # Chia 80/20 có phân tầng
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # Đánh dấu cờ is_test = 1 trở lại file sạch để SQLite & Web Demo trên tập chưa học
    full_df["is_test"] = 0
    full_df.loc[X_test.index, "is_test"] = 1
    full_df.to_csv(CLEAN_PATH, index=False, encoding="utf-8-sig")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []
    trained_pipelines = {}

    print(f"Huấn luyện trên {len(X_train)} dòng | Kiểm thử trên {len(X_test)} dòng (không dùng valid_month)")
    for name, clf in get_models().items():
        pipe = Pipeline([
            ("prep", build_preprocessor(NUM_FEATURES, cat_cols)),
            ("clf", clf),
        ])
        cv_scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=["f1_macro", "f1_weighted"], n_jobs=-1
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        results.append({
            "model_name": name,
            "cv_macro_f1_mean": round(cv_scores["test_f1_macro"].mean(), 4),
            "cv_macro_f1_std": round(cv_scores["test_f1_macro"].std(), 4),
            "cv_weighted_f1_mean": round(cv_scores["test_f1_weighted"].mean(), 4),
            "test_accuracy": round(accuracy_score(y_test, y_pred), 4),
            "test_macro_f1": round(f1_score(y_test, y_pred, average="macro"), 4),
            "test_weighted_f1": round(f1_score(y_test, y_pred, average="weighted"), 4),
            "is_selected": 0,
        })
        trained_pipelines[name] = pipe

    metrics_df = pd.DataFrame(results).sort_values("cv_macro_f1_mean", ascending=False).reset_index(drop=True)

    # Chọn mô hình tốt nhất (loại trừ Dummy)
    best_idx = metrics_df.loc[~metrics_df["model_name"].str.startswith("Dummy")].index[0]
    metrics_df.loc[best_idx, "is_selected"] = 1
    best_name = metrics_df.loc[best_idx, "model_name"]
    best_pipe = trained_pipelines[best_name]

    metrics_df.to_csv(METRICS_PATH, index=False, encoding="utf-8-sig")
    joblib.dump(best_pipe, MODEL_PATH)

    print("\n=== BẢNG SO SÁNH MÔ HÌNH (5-FOLD CV & TEST) ===")
    print(metrics_df.to_string(index=False))
    print(f"\n-> Đã lưu mô hình tốt nhất: {best_name} tại {MODEL_PATH}")

    # Báo cáo chi tiết từng lớp trên tập Test
    y_best_pred = best_pipe.predict(X_test)
    print(f"\n=== CLASSIFICATION REPORT ({best_name}) ===")
    print(classification_report(y_test, y_best_pred, zero_division=0))

    # Ablation Test: Kiểm tra độ ảnh hưởng của valid_month
    X_ablation_train = df.loc[X_train.index, NUM_FEATURES + ["valid_month"] + cat_cols]
    X_ablation_test = df.loc[X_test.index, NUM_FEATURES + ["valid_month"] + cat_cols]
    ablation_pipe = Pipeline([
        ("prep", build_preprocessor(NUM_FEATURES + ["valid_month"], cat_cols)),
        ("clf", get_models()[best_name]),
    ])
    ablation_pipe.fit(X_ablation_train, y_train)
    f1_with_month = f1_score(y_test, ablation_pipe.predict(X_ablation_test), average="macro")
    f1_no_month = metrics_df.loc[best_idx, "test_macro_f1"]
    print(f"=== ABLATION TEST (valid_month) ===")
    print(f"Macro F1 KHÔNG có valid_month: {f1_no_month:.4f} | CÓ valid_month: {f1_with_month:.4f}")

    # Subgroup Evaluation theo work_location (chi nhánh >= 20 mẫu trên tập Test)
    if "work_location" in df.columns:
        print("\n=== SUBGROUP EVALUATION THEO WORK_LOCATION ===")
        test_eval = df.loc[X_test.index, ["work_location"]].copy()
        test_eval["y_true"] = y_test.values
        test_eval["y_pred"] = y_best_pred
        for loc, grp in test_eval.groupby("work_location"):
            if len(grp) >= 20:
                mf1 = f1_score(grp["y_true"], grp["y_pred"], average="macro", zero_division=0)
                print(f"  - {loc} (n={len(grp)}): Macro F1 = {mf1:.4f}")


if __name__ == "__main__":
    main()