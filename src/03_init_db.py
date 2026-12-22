"""
Bước 3: Khởi tạo SQLite Database (db/hr_dss.db) gồm 3 bảng:
  1. employees_hr
  2. model_metrics
  3. prediction_logs
"""

import os
import sqlite3
import pandas as pd

CLEAN_PATH = "data/processed/HR_DATA_clean.csv"
METRICS_PATH = "models/model_metrics.csv"
DB_PATH = "db/hr_dss.db"


def main():
    os.makedirs("db", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)

    # 1. Nạp bảng employees_hr
    emp_df = pd.read_csv(CLEAN_PATH)
    emp_df.to_sql("employees_hr", conn, if_exists="replace", index=False)

    # 2. Nạp bảng model_metrics
    if os.path.exists(METRICS_PATH):
        met_df = pd.read_csv(METRICS_PATH)
        met_df.to_sql("model_metrics", conn, if_exists="replace", index=False)

    # 3. Tạo bảng prediction_logs nếu chưa có
    conn.execute("""
        CREATE TABLE IF NOT EXISTS prediction_logs (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            employee_code TEXT NOT NULL,
            predicted_class TEXT NOT NULL,
            top_probability REAL NOT NULL,
            user_note TEXT
        )
    """)
    conn.commit()

    n_emp = conn.execute("SELECT COUNT(*) FROM employees_hr").fetchone()[0]
    n_test = conn.execute("SELECT COUNT(*) FROM employees_hr WHERE is_test = 1").fetchone()[0]
    conn.close()
    print(f"Khởi tạo thành công {DB_PATH} | Tổng nhân sự: {n_emp} | Tập Test chưa học: {n_test}")


if __name__ == "__main__":
    main()