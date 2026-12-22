"""
Giao diện Web DSS for Employee Mobility Prediction (Streamlit)
"""

from datetime import datetime
import sqlite3
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

DB_PATH = "db/hr_dss.db"
MODEL_PATH = "models/best_model.pkl"
FEATURE_COLS = ["tenure_days", "KN", "work_location", "PT", "SP", "CB", "NG", "HD", "CH"]

st.set_page_config(page_title="DSS Employee Mobility Prediction", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def get_conn():
    return sqlite3.connect(DB_PATH)


def load_table(table_name: str) -> pd.DataFrame:
    with get_conn() as conn:
        return pd.read_sql(f"SELECT * FROM {table_name}", conn)


st.title("DSS for Employee Mobility Prediction")
st.caption("Hệ thống hỗ trợ phân loại xu hướng chuyển dịch nhân sự nội bộ (ML Pipeline + SQLite + Streamlit)")

model = load_model()
emp_df = load_table("employees_hr")

tab1, tab2, tab3 = st.tabs([
    "1. Dữ liệu & Hiệu năng Mô hình",
    "2. Dự báo Hồ sơ (Tập Test)",
    "3. Mô phỏng Kịch bản (What-If)",
])

# ==================== TAB 1: DATABASE & CRUD ====================
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Tổng hồ sơ trong DB", len(emp_df))
    c2.metric("Tập sau tuyển dụng", int((emp_df["is_post_hire"] == 1).sum()))
    c3.metric("Tập Test chưa học (is_test=1)", int((emp_df["is_test"] == 1).sum()))

    st.subheader("Bảng so sánh hiệu năng mô hình (5-Fold CV & Test)")
    try:
        st.dataframe(load_table("model_metrics"), use_container_width=True)
    except Exception:
        st.info("Chưa có bảng model_metrics. Hãy chạy src/02_train_models.py và src/03_init_db.py.")

    st.subheader("Tra cứu & Thêm mới nhân sự")
    loc_filter = st.multiselect("Lọc theo địa điểm (work_location)", sorted(emp_df["work_location"].dropna().unique()))
    view_df = emp_df[emp_df["work_location"].isin(loc_filter)] if loc_filter else emp_df
    st.dataframe(view_df.head(100), use_container_width=True)

    with st.expander("Thêm hồ sơ nhân sự mới vào Database"):
        with st.form("add_emp_form"):
            col_a, col_b, col_c = st.columns(3)
            new_code = col_a.text_input("Mã nhân viên (employee_code)")
            new_tenure = col_b.number_input("Thâm niên (tenure_days)", min_value=0, value=180)
            new_kn = col_c.number_input("KN", value=float(emp_df["KN"].median()))

            new_cats = {}
            cat_cols = ["work_location", "PT", "SP", "CB", "NG", "HD", "CH"]
            cols_ui = st.columns(3)
            for idx, col_name in enumerate(cat_cols):
                opts = sorted(emp_df[col_name].dropna().astype(str).unique().tolist())
                new_cats[col_name] = cols_ui[idx % 3].selectbox(col_name, opts, key=f"add_{col_name}")

            if st.form_submit_button("Lưu vào SQLite"):
                if not new_code.strip():
                    st.error("Vui lòng nhập employee_code.")
                elif new_code.strip() in emp_df["employee_code"].astype(str).values:
                    st.error("Mã nhân viên đã tồn tại trong cơ sở dữ liệu.")
                else:
                    with get_conn() as conn:
                        conn.execute(
                            """
                            INSERT INTO employees_hr
                            (employee_code, tenure_days, valid_month, KN, work_location, PT, SP, CB, NG, HD, CH, target, is_post_hire, is_test)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 1, 1)
                            """,
                            (
                                new_code.strip(), int(new_tenure), datetime.now().month, float(new_kn),
                                new_cats["work_location"], new_cats["PT"], new_cats["SP"],
                                new_cats["CB"], new_cats["NG"], new_cats["HD"], new_cats["CH"],
                            ),
                        )
                        conn.commit()
                    st.success(f"Đã thêm nhân sự {new_code.strip()} vào SQLite (được đánh dấu is_test=1 để thử dự báo ở Tab 2).")
                    st.rerun()

# ==================== TAB 2: PREDICTION ON TEST SET ====================
with tab2:
    st.warning("Lưu ý: Kết quả chỉ mang tính chất hỗ trợ ra quyết định (Conditional Mobility Risk) từ dữ liệu lịch sử 2019 — không phải quyết định HR tự động.")

    only_test = st.checkbox("Chỉ hiển thị hồ sơ tập Test chưa học (is_test = 1)", value=True)
    pool_df = emp_df[emp_df["is_test"] == 1] if only_test else emp_df

    selected_code = st.selectbox("Chọn mã nhân viên cần dự báo", pool_df["employee_code"].astype(str).tolist())
    row = pool_df[pool_df["employee_code"].astype(str) == selected_code].iloc[[0]]

    input_X = row[[c for c in FEATURE_COLS if c in row.columns]]
    probs = model.predict_proba(input_X)[0]
    classes = model.classes_

    prob_df = pd.DataFrame({"Trạng thái chuyển dịch": classes, "Xác suất": probs}).sort_values("Xác suất", ascending=False)
    top_class = prob_df.iloc[0]["Trạng thái chuyển dịch"]
    top_prob = float(prob_df.iloc[0]["Xác suất"])

    c_left, c_right = st.columns([1, 2])
    with c_left:
        st.metric("Dự báo cao nhất", top_class, f"{top_prob * 100:.1f}%")
        st.write("**Thông tin hồ sơ:**")
        st.json(input_X.iloc[0].to_dict())

        note = st.text_input("Ghi chú của HR (tùy chọn)")
        if st.button("Lưu lịch sử dự báo (prediction_logs)"):
            with get_conn() as conn:
                conn.execute(
                    "INSERT INTO prediction_logs (timestamp, employee_code, predicted_class, top_probability, user_note) VALUES (?, ?, ?, ?, ?)",
                    (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), selected_code, top_class, round(top_prob, 4), note),
                )
                conn.commit()
            st.success("Đã lưu vào bảng prediction_logs.")

    with c_right:
        fig = px.bar(
            prob_df,
            x="Xác suất",
            y="Trạng thái chuyển dịch",
            orientation="h",
            text=prob_df["Xác suất"].map(lambda x: f"{x * 100:.1f}%"),
            title=f"Phân phối xác suất chuyển dịch - {selected_code}",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, xaxis_range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Xem nhật ký dự báo gần nhất (prediction_logs)"):
        st.dataframe(load_table("prediction_logs").tail(20), use_container_width=True)

# ==================== TAB 3: WHAT-IF SIMULATOR ====================
with tab3:
    st.info("Lưu ý: Mô phỏng What-If phản ánh tương quan thống kê trong dữ liệu năm 2019, không chứng minh quan hệ nhân–quả.")

    w1, w2, w3 = st.columns(3)
    w_tenure = w1.slider("Thâm niên giả định (tenure_days)", 0, 2000, 365, step=15)
    w_kn = w2.number_input("Giá trị KN giả định", value=float(emp_df["KN"].median()), key="whatif_kn")

    sim_data = {"tenure_days": w_tenure, "KN": w_kn}
    cat_cols = ["work_location", "PT", "SP", "CB", "NG", "HD", "CH"]
    cols_sim = st.columns(3)
    for idx, col_name in enumerate(cat_cols):
        opts = sorted(emp_df[col_name].dropna().astype(str).unique().tolist())
        sim_data[col_name] = cols_sim[idx % 3].selectbox(col_name, opts, key=f"sim_{col_name}")

    sim_df = pd.DataFrame([sim_data])
    sim_probs = model.predict_proba(sim_df)[0]
    sim_res = pd.DataFrame({"Trạng thái chuyển dịch": model.classes_, "Xác suất": sim_probs}).sort_values("Xác suất", ascending=False)

    fig_sim = px.bar(
        sim_res,
        x="Xác suất",
        y="Trạng thái chuyển dịch",
        orientation="h",
        text=sim_res["Xác suất"].map(lambda x: f"{x * 100:.1f}%"),
        title="Kết quả Mô phỏng Kịch bản What-If",
    )
    fig_sim.update_layout(yaxis={"categoryorder": "total ascending"}, xaxis_range=[0, 1])
    st.plotly_chart(fig_sim, use_container_width=True)