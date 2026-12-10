# Student Performance Analytics and Management System

An interactive Streamlit application built with **NumPy**, **Pandas**, **Matplotlib**, **SQLite**, and **Streamlit** to analyze student academic performance, explore score patterns visually, and manage student records through a database-backed interface.

---

## Features

### 1. NumPy & Pandas Analysis
- Loads `StudentPerformanceFactors.csv` (6,607 student records, 20 columns) and displays the first 10 records.
- Displays dataset metadata including shape, column data types, non-null counts, missing value counts, and expandable `info()` / `describe()` summaries.
- Identifies and imputes missing values (`Teacher_Quality`: 78, `Parental_Education_Level`: 90, `Distance_from_Home`: 67) using column mode for categorical features and median for numeric features.
- Computes NumPy metrics on `Exam_Score` and `Hours_Studied` (mean, median, standard deviation, min/max study hours, and count of students scoring above 80).
- Creates two derived features:
  - `Study_Efficiency`: `Exam_Score / Hours_Studied`
  - `Performance_Category`: `Excellent` (>= 80), `Good` (60–79), `Needs Improvement` (< 60)

### 2. Data Exploration & Visualization
- Displays overall cohort KPIs: filtered student count, average exam score, average attendance, and average study hours.
- Interactive multi-select filters for **Gender**, **Parental Involvement**, **Access to Resources**, and **Motivation Level**, plus a **Reset filters** control.
- Four **Matplotlib** visualizations:
  - **Bar chart**: Average exam score by gender.
  - **Pie chart**: Distribution of students across performance categories.
  - **Histogram**: Distribution of exam scores with performance tier coloring, normal curve overlay, and summary stats.
  - **Scatter plot**: Relationship between hours studied and exam score with OLS regression fit and `R²` / correlation `r`.
- Comparative summary table grouped by **Parental Involvement** (`Low`, `Medium`, `High`).
- One-click **Download CSV** export of the filtered student records.

### 3. SQLite Database & CRUD Management
- Automatically initializes `student_performance.db` with a `students` table and seeds all 6,607 cleaned CSV records with unique auto-incremented `student_id` values (`1`–`6607`).
- Uses parameterized SQL queries (`?` placeholders) for all database operations:
  - **Search**: Retrieve student details by `student_id`.
  - **Create**: Add a new student record (`gender`, `age`, `hours_studied`, `attendance`, `exam_score`, and optional background factors) with automatic `study_efficiency` and `performance_category` calculation.
  - **Read**: View live records retrieved from `student_performance.db` with sort order toggle.
  - **Update**: Load a student by `student_id` and save updated fields.
  - **Delete**: Remove a student record by `student_id`, plus an option to reset the database back to the original CSV.

---

## Project Structure

```text
ETE_EXAM/
├── .streamlit/
│   └── config.toml               # Dual light/dark Streamlit dashboard theme
├── app.py                        # Main Streamlit application (Modules 1, 2, and 3)
├── README.md                     # Project documentation
├── StudentPerformanceFactors.csv # Source dataset (6,607 rows, 20 columns)
└── student_performance.db        # SQLite database initialized from the CSV
```

---

## Setup & Run Locally

1. **Install required Python packages:**
   ```bash
   pip install streamlit pandas numpy matplotlib
   ```

2. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

3. Open the local URL shown in your terminal (typically `http://localhost:8501`).
