"""
Bước 1: Kiểm toán và làm sạch dữ liệu HR_DATA.csv
Input : data/raw/HR_DATA.csv
Output: data/processed/HR_DATA_clean.csv
"""

import os
import numpy as np
import pandas as pd

RAW_PATH = "data/raw/HR_DATA.csv"
CLEAN_PATH = "data/processed/HR_DATA_clean.csv"
DROPPED_PATH = "data/processed/audit_dropped_rows.csv"

CAT_COLS = ["work_location", "PT", "SP", "CB", "NG", "HD", "CH"]


def map_target(val: str) -> str:
    prefix = str(val).strip()[:2].upper()
    mapping = {
        "ZG": "ZG - Chấm dứt HĐLĐ",
        "ZC": "ZC - Điều chuyển nội bộ",
        "ZE": "ZE - Đánh giá",
        "ZF": "ZF - Gia hạn Hợp đồng",
        "ZA": "ZA - Tuyển mới",
    }
    return mapping.get(prefix, "ZD/Khác")


def parse_dates(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip().replace(
        {"31/12/9999": np.nan, "9999-12-31": np.nan, "nan": np.nan, "None": np.nan, "": np.nan}
    )
    return pd.to_datetime(s, dayfirst=True, errors="coerce")


def main():
    os.makedirs("data/processed", exist_ok=True)
    df = pd.read_csv(RAW_PATH)
    print(f"Dữ liệu gốc: {df.shape[0]} dòng x {df.shape[1]} cột")

    # 1. Xử lý ngày và tính thâm niên
    df["work_date_dt"] = parse_dates(df["employee_work_date"])
    df["valid_date_dt"] = parse_dates(df["statement_valid_date"])
    df["tenure_days"] = (df["valid_date_dt"] - df["work_date_dt"]).dt.days
    df["valid_month"] = df["valid_date_dt"].dt.month

    # Lưu các dòng lỗi ngày để kiểm toán
    invalid_mask = df["tenure_days"].isna() | (df["tenure_days"] < 0)
    df.loc[invalid_mask].to_csv(DROPPED_PATH, index=False, encoding="utf-8-sig")
    print(f"Đã loại {invalid_mask.sum()} dòng lỗi ngày/thâm niên âm -> lưu tại {DROPPED_PATH}")

    clean_df = df.loc[~invalid_mask].copy()
    clean_df["tenure_days"] = clean_df["tenure_days"].astype(int)
    clean_df["valid_month"] = clean_df["valid_month"].astype(int)

    # 2. Xử lý trùng employee_code (giữ quyết định mới nhất)
    if clean_df["employee_code"].duplicated().any():
        before = len(clean_df)
        clean_df = clean_df.sort_values("valid_date_dt").drop_duplicates(
            subset=["employee_code"], keep="last"
        )
        print(f"Khử trùng employee_code: {before} -> {len(clean_df)} dòng")

    # 3. Chuẩn hóa biến mục tiêu và cờ sau tuyển dụng
    clean_df["target"] = clean_df["statement_type"].apply(map_target)
    clean_df["is_post_hire"] = (~clean_df["target"].str.startswith("ZA")).astype(int)

    # 4. Làm sạch biến số (KN) và biến phân loại
    if "KN" in clean_df.columns:
        clean_df["KN"] = pd.to_numeric(clean_df["KN"], errors="coerce")
        clean_df["KN"] = clean_df["KN"].fillna(clean_df["KN"].median())
    else:
        clean_df["KN"] = 0.0

    present_cats = [c for c in CAT_COLS if c in clean_df.columns]
    for col in present_cats:
        clean_df[col] = clean_df[col].fillna("Unknown").astype(str).str.strip()

    # 5. Chọn cột sạch (loại hoàn toàn cột rò rỉ đáp án & mã ẩn danh)
    keep_cols = ["employee_code", "tenure_days", "valid_month", "KN"] + present_cats + ["target", "is_post_hire"]
    final_df = clean_df[keep_cols].copy()
    final_df["is_test"] = 0  # Sẽ được cập nhật ở bước 02_train_models.py

    assert final_df["employee_code"].nunique() == len(final_df), "Vẫn còn trùng employee_code!"
    final_df.to_csv(CLEAN_PATH, index=False, encoding="utf-8-sig")

    print(f"Hoàn tất! File sạch: {CLEAN_PATH} ({final_df.shape[0]} dòng x {final_df.shape[1]} cột)")
    print("\nPhân bổ biến mục tiêu (tập sau tuyển dụng):")
    print(final_df.loc[final_df["is_post_hire"] == 1, "target"].value_counts())


if __name__ == "__main__":
    main()