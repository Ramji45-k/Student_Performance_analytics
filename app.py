import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
import os
import plotly.express as px

warnings.filterwarnings("ignore")

RESULTS_FILE = "student_results.csv"
model = joblib.load("final_student_performance_model.pkl")
df = pd.read_csv("student_habits_performance.csv")

def load_results():
    if os.path.exists(RESULTS_FILE):
        try:
            data = pd.read_csv(RESULTS_FILE)
            if data.empty:
                return []
            return data.to_dict("records")
        except:
            return []
    return []

def save_results(data):
    pd.DataFrame(data).to_csv(RESULTS_FILE, index=False)

if "results_list" not in st.session_state:
    st.session_state.results_list = load_results()

st.title("Student Performance Prediction")
st.write("Enter student details to predict performance:")

col1, col2 = st.columns(2)
with col1:
    student_id = st.text_input("Enter Student ID")
with col2:
    student_name = st.text_input("Enter Student Name")

col1, col2, col3 = st.columns(3)
with col1:
    study_hours = st.selectbox("Study Hours per Week", list(range(0, 101)), index=10)
with col2:
    attendance = st.selectbox("Attendance Percentage", list(range(0, 101)), index=75)
with col3:
    mental_health = st.selectbox("Mental Health Status", ["Good", "Average", "Poor"])

col4, col5 = st.columns(2)
with col4:
    sleep_hours = st.selectbox("Average Sleep Hours per Night", list(range(0, 25)), index=7)
with col5:
    part_time_job = st.selectbox("Part-time Job", ["Yes", "No"])

ptj_encoded = 1 if part_time_job == "Yes" else 0
mental_health_mapping = {"Good": 1, "Average": 0, "Poor": -1}
mental_health_encoded = mental_health_mapping[mental_health]

if st.button("Predict Performance"):
    if not student_id or not student_name:
        st.error("Please enter both Student ID and Student Name")
    else:
        input_data = np.array([[study_hours, attendance, mental_health_encoded, sleep_hours, ptj_encoded]])
        prediction = model.predict(input_data)[0]
        prediction = max(0, min(100, prediction))

        if prediction >= 80:
            category, color = "GOOD", "#28a745"
        elif prediction >= 60:
            category, color = "AVERAGE", "#ffc107"
        else:
            category, color = "WORST", "#dc3545"

        st.metric("Performance Score", f"{prediction:.2f}/100")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                f"<div style='background-color:{color};padding:20px;border-radius:10px;text-align:center;color:white;font-size:24px;font-weight:bold'>{category}</div>",
                unsafe_allow_html=True
            )
        with col2:
            if category == "GOOD":
                st.success("Excellent performance! Keep it up!")
            elif category == "AVERAGE":
                st.warning("Average performance. Improve study habits.")
            else:
                st.error("Poor performance. Focus more on studies.")

        result_entry = {
            "S.No": len(st.session_state.results_list) + 1,
            "Student ID": student_id,
            "Name": student_name,
            "Study Hours": study_hours,
            "Attendance %": attendance,
            "Mental Health": mental_health,
            "Sleep Hours": sleep_hours,
            "Part-time Job": part_time_job,
            "Score": round(prediction, 2),
            "Category": category
        }

        st.session_state.results_list.append(result_entry)
        save_results(st.session_state.results_list)
        st.success("Result saved successfully!")

filtered_df = pd.DataFrame()

if st.session_state.results_list:
    st.subheader("Results Summary")
    results_df = pd.DataFrame(st.session_state.results_list)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        filter_student_id = st.text_input("Search by Student ID")
    with col2:
        filter_category = st.selectbox("Filter by Category", ["All"] + results_df["Category"].unique().tolist())
    with col3:
        filter_score_min = st.selectbox("Minimum Score", [0, 20, 40, 60, 80])
    with col4:
        filter_score_max = st.selectbox("Maximum Score", [20, 40, 60, 80, 100], index=4)

    filtered_df = results_df.copy()

    if filter_student_id:
        filtered_df = filtered_df[
            filtered_df["Student ID"].astype(str).str.contains(filter_student_id, case=False, na=False)
        ]

    if filter_category != "All":
        filtered_df = filtered_df[filtered_df["Category"] == filter_category]

    filtered_df = filtered_df[
        (filtered_df["Score"] >= filter_score_min) &
        (filtered_df["Score"] <= filter_score_max)
    ]

    st.write(f"Showing {len(filtered_df)} of {len(results_df)} results")

    for idx, row in filtered_df.iterrows():
        cols = st.columns(len(filtered_df.columns) + 1)
        for i, col in enumerate(filtered_df.columns):
            cols[i].write(row[col])

        if cols[-1].button("Delete", key=f"delete_{idx}"):
            st.session_state.results_list = [
                r for r in st.session_state.results_list
                if not (r["Student ID"] == row["Student ID"] and r["Name"] == row["Name"])
            ]
            save_results(st.session_state.results_list)
            st.success("Record deleted")
            st.rerun()

    st.download_button(
        "Download Filtered Results",
        filtered_df.to_csv(index=False),
        "student_performance_results.csv",
        "text/csv"
    )

    if st.button("Clear All Results"):
        st.session_state.results_list = []
        save_results([])
        st.success("All results cleared!")
        st.rerun()
else:
    st.info("No results to display. Please enter student details and predict performance.")

st.subheader("Interactive Performance Dashboard")

if not filtered_df.empty:
    col1, col2 = st.columns(2)
    col1.metric("Average Score", round(filtered_df["Score"].mean(), 2))
    col2.metric("Total Students", len(filtered_df))

    chart_option = st.selectbox(
        "Select Chart Type",
        ["Bar Chart", "Donut Chart", "Line Chart", "Histogram", "Table View"],
        key="chart_selector"
    )

    if chart_option == "Bar Chart":
        fig = px.bar(filtered_df, x="Name", y="Score", color="Category", title="Student Performance Comparison")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_option == "Donut Chart":
        fig = px.pie(filtered_df, names="Category", title="Performance Category Distribution", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)

    elif chart_option == "Line Chart":
        df_line = filtered_df.reset_index()
        fig = px.line(df_line, x="index", y="Score", markers=True, title="Score Trend")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_option == "Histogram":
        fig = px.histogram(filtered_df, x="Score", nbins=10, title="Score Distribution")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_option == "Table View":
        st.dataframe(filtered_df, use_container_width=True)

else:
    st.warning("No data available for visualization.")