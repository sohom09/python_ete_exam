from __future__ import annotations

import io
import sqlite3
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "StudentPerformanceFactors.csv"
DB_PATH = BASE_DIR / "student_performance.db"

PARENTAL_ORDER = ["Low", "Medium", "High"]
CATEGORY_ORDER = ["Excellent", "Good", "Needs Improvement"]

DB_COLUMNS = [
    "age",
    "hours_studied",
    "attendance",
    "parental_involvement",
    "access_to_resources",
    "extracurricular_activities",
    "sleep_hours",
    "previous_scores",
    "motivation_level",
    "internet_access",
    "tutoring_sessions",
    "family_income",
    "teacher_quality",
    "school_type",
    "peer_influence",
    "physical_activity",
    "learning_disabilities",
    "parental_education_level",
    "distance_from_home",
    "gender",
    "exam_score",
    "study_efficiency",
    "performance_category",
]

CSV_TO_DB_MAP = {
    "Hours_Studied": "hours_studied",
    "Attendance": "attendance",
    "Parental_Involvement": "parental_involvement",
    "Access_to_Resources": "access_to_resources",
    "Extracurricular_Activities": "extracurricular_activities",
    "Sleep_Hours": "sleep_hours",
    "Previous_Scores": "previous_scores",
    "Motivation_Level": "motivation_level",
    "Internet_Access": "internet_access",
    "Tutoring_Sessions": "tutoring_sessions",
    "Family_Income": "family_income",
    "Teacher_Quality": "teacher_quality",
    "School_Type": "school_type",
    "Peer_Influence": "peer_influence",
    "Physical_Activity": "physical_activity",
    "Learning_Disabilities": "learning_disabilities",
    "Parental_Education_Level": "parental_education_level",
    "Distance_from_Home": "distance_from_home",
    "Gender": "gender",
    "Exam_Score": "exam_score",
    "Study_Efficiency": "study_efficiency",
    "Performance_Category": "performance_category",
}


def compute_study_efficiency(exam_score: float, hours_studied: float) -> float:
    """Return exam score per study hour, guarding against division by zero."""
    if hours_studied <= 0:
        return 0.0
    return round(float(exam_score) / float(hours_studied), 2)


def classify_performance(exam_score: float) -> str:
    """Classify exam score into Excellent, Good, or Needs Improvement."""
    if exam_score >= 80:
        return "Excellent"
    if exam_score >= 60:
        return "Good"
    return "Needs Improvement"


@st.cache_data
def load_raw_dataset(csv_path: str) -> pd.DataFrame:
    """Load the raw student performance CSV dataset."""
    return pd.read_csv(csv_path)


def prepare_clean_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute missing values and derive study_efficiency and performance_category.

    Returns the cleaned/enriched DataFrame and a summary of imputation actions.
    """
    df = raw_df.copy()
    imputation_records: list[dict[str, Any]] = []

    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        if missing_count == 0:
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            fill_value = float(df[col].median())
            strategy = "Median"
        else:
            mode_series = df[col].mode(dropna=True)
            fill_value = str(mode_series.iloc[0]) if not mode_series.empty else "Unknown"
            strategy = "Mode"

        df[col] = df[col].fillna(fill_value)
        imputation_records.append(
            {
                "Column": col,
                "Missing Count": missing_count,
                "Missing (%)": round((missing_count / len(df)) * 100, 2),
                "Strategy": strategy,
                "Fill Value": str(fill_value),
            }
        )

    scores = df["Exam_Score"].to_numpy(dtype=float)
    hours = df["Hours_Studied"].to_numpy(dtype=float)

    df["Study_Efficiency"] = np.round(
        np.where(hours > 0, scores / hours, 0.0),
        2,
    )
    df["Performance_Category"] = np.select(
        [scores >= 80, (scores >= 60) & (scores < 80)],
        ["Excellent", "Good"],
        default="Needs Improvement",
    )

    imputation_df = pd.DataFrame(imputation_records)
    return df, imputation_df


@st.cache_data
def get_cleaned_dataset(csv_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cached wrapper returning the cleaned and enriched dataset."""
    raw_df = load_raw_dataset(csv_path)
    return prepare_clean_dataset(raw_df)


def get_db_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection configured with row factory."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_database(clean_df: pd.DataFrame, db_path: Path = DB_PATH, force_reset: bool = False) -> None:
    """Create the students table and seed it from the cleaned CSV if empty."""
    with get_db_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                student_id INTEGER PRIMARY KEY AUTOINCREMENT,
                age INTEGER,
                hours_studied INTEGER NOT NULL,
                attendance INTEGER NOT NULL,
                parental_involvement TEXT NOT NULL,
                access_to_resources TEXT NOT NULL,
                extracurricular_activities TEXT NOT NULL,
                sleep_hours INTEGER NOT NULL,
                previous_scores INTEGER NOT NULL,
                motivation_level TEXT NOT NULL,
                internet_access TEXT NOT NULL,
                tutoring_sessions INTEGER NOT NULL,
                family_income TEXT NOT NULL,
                teacher_quality TEXT NOT NULL,
                school_type TEXT NOT NULL,
                peer_influence TEXT NOT NULL,
                physical_activity INTEGER NOT NULL,
                learning_disabilities TEXT NOT NULL,
                parental_education_level TEXT NOT NULL,
                distance_from_home TEXT NOT NULL,
                gender TEXT NOT NULL,
                exam_score INTEGER NOT NULL,
                study_efficiency REAL NOT NULL,
                performance_category TEXT NOT NULL
            )
            """
        )

        if force_reset:
            conn.execute("DELETE FROM students")
            conn.execute("DELETE FROM sqlite_sequence WHERE name = ?", ("students",))

        row_count = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        if row_count == 0:
            insert_cols = ["student_id", *DB_COLUMNS]
            placeholders = ", ".join(["?"] * len(insert_cols))
            sql = f"INSERT INTO students ({', '.join(insert_cols)}) VALUES ({placeholders})"

            rows_to_insert = []
            for idx, record in enumerate(clean_df.to_dict(orient="records"), start=1):
                rows_to_insert.append(
                    (
                        idx,
                        None,  # age is not present in the source CSV
                        int(record["Hours_Studied"]),
                        int(record["Attendance"]),
                        str(record["Parental_Involvement"]),
                        str(record["Access_to_Resources"]),
                        str(record["Extracurricular_Activities"]),
                        int(record["Sleep_Hours"]),
                        int(record["Previous_Scores"]),
                        str(record["Motivation_Level"]),
                        str(record["Internet_Access"]),
                        int(record["Tutoring_Sessions"]),
                        str(record["Family_Income"]),
                        str(record["Teacher_Quality"]),
                        str(record["School_Type"]),
                        str(record["Peer_Influence"]),
                        int(record["Physical_Activity"]),
                        str(record["Learning_Disabilities"]),
                        str(record["Parental_Education_Level"]),
                        str(record["Distance_from_Home"]),
                        str(record["Gender"]),
                        int(record["Exam_Score"]),
                        float(record["Study_Efficiency"]),
                        str(record["Performance_Category"]),
                    )
                )

            conn.executemany(sql, rows_to_insert)
        conn.commit()


def fetch_all_students(db_path: Path = DB_PATH, newest_first: bool = True) -> pd.DataFrame:
    """Retrieve all student records from SQLite."""
    order = "DESC" if newest_first else "ASC"
    with get_db_connection(db_path) as conn:
        df = pd.read_sql_query(
            f"SELECT student_id, {', '.join(DB_COLUMNS)} FROM students ORDER BY student_id {order}",
            conn,
        )
    return df


def fetch_student_count(db_path: Path = DB_PATH) -> int:
    """Return total number of student rows in SQLite."""
    with get_db_connection(db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM students").fetchone()[0])


def fetch_student_by_id(student_id: int, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    """Fetch a single student record by student_id using a parameterized query."""
    with get_db_connection(db_path) as conn:
        row = conn.execute(
            f"SELECT student_id, {', '.join(DB_COLUMNS)} FROM students WHERE student_id = ?",
            (int(student_id),),
        ).fetchone()
    return dict(row) if row is not None else None


def insert_student(record: dict[str, Any], db_path: Path = DB_PATH) -> int:
    """Insert a new student record using parameterized SQL and return its generated student_id."""
    efficiency = compute_study_efficiency(record["exam_score"], record["hours_studied"])
    category = classify_performance(record["exam_score"])

    placeholders = ", ".join(["?"] * len(DB_COLUMNS))
    sql = f"INSERT INTO students ({', '.join(DB_COLUMNS)}) VALUES ({placeholders})"
    values = (
        record.get("age"),
        int(record["hours_studied"]),
        int(record["attendance"]),
        str(record["parental_involvement"]),
        str(record["access_to_resources"]),
        str(record["extracurricular_activities"]),
        int(record["sleep_hours"]),
        int(record["previous_scores"]),
        str(record["motivation_level"]),
        str(record["internet_access"]),
        int(record["tutoring_sessions"]),
        str(record["family_income"]),
        str(record["teacher_quality"]),
        str(record["school_type"]),
        str(record["peer_influence"]),
        int(record["physical_activity"]),
        str(record["learning_disabilities"]),
        str(record["parental_education_level"]),
        str(record["distance_from_home"]),
        str(record["gender"]),
        int(record["exam_score"]),
        float(efficiency),
        str(category),
    )

    with get_db_connection(db_path) as conn:
        cursor = conn.execute(sql, values)
        conn.commit()
        return int(cursor.lastrowid)


def update_student(student_id: int, record: dict[str, Any], db_path: Path = DB_PATH) -> int:
    """Update an existing student record by student_id using parameterized SQL."""
    efficiency = compute_study_efficiency(record["exam_score"], record["hours_studied"])
    category = classify_performance(record["exam_score"])

    assignments = ", ".join([f"{col} = ?" for col in DB_COLUMNS])
    sql = f"UPDATE students SET {assignments} WHERE student_id = ?"
    values = (
        record.get("age"),
        int(record["hours_studied"]),
        int(record["attendance"]),
        str(record["parental_involvement"]),
        str(record["access_to_resources"]),
        str(record["extracurricular_activities"]),
        int(record["sleep_hours"]),
        int(record["previous_scores"]),
        str(record["motivation_level"]),
        str(record["internet_access"]),
        int(record["tutoring_sessions"]),
        str(record["family_income"]),
        str(record["teacher_quality"]),
        str(record["school_type"]),
        str(record["peer_influence"]),
        int(record["physical_activity"]),
        str(record["learning_disabilities"]),
        str(record["parental_education_level"]),
        str(record["distance_from_home"]),
        str(record["gender"]),
        int(record["exam_score"]),
        float(efficiency),
        str(category),
        int(student_id),
    )

    with get_db_connection(db_path) as conn:
        cursor = conn.execute(sql, values)
        conn.commit()
        return cursor.rowcount


def delete_student(student_id: int, db_path: Path = DB_PATH) -> int:
    """Delete a student record by student_id using parameterized SQL."""
    with get_db_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM students WHERE student_id = ?",
            (int(student_id),),
        )
        conn.commit()
        return cursor.rowcount


def get_plot_colors() -> dict[str, str]:
    """Return theme-aware colors for Matplotlib figures."""
    is_dark = st.context.theme.type == "dark"
    if is_dark:
        return {
            "bg": "#0F172A",
            "panel": "#1E293B",
            "text": "#FFFFFF",
            "muted": "#CBD5E1",
            "grid": "#475569",
            "primary": "#60A5FA",
            "secondary": "#34D399",
            "accent": "#A78BFA",
            "warning": "#FBBF24",
            "danger": "#F87171",
        }
    return {
        "bg": "#FFFFFF",
        "panel": "#F8FAFC",
        "text": "#0F172A",
        "muted": "#475569",
        "grid": "#E2E8F0",
        "primary": "#1D4ED8",
        "secondary": "#059669",
        "accent": "#7C3AED",
        "warning": "#D97706",
        "danger": "#DC2626",
    }


def style_axes(fig: plt.Figure, ax: plt.Axes, colors: dict[str, str]) -> None:
    """Apply consistent theme-aware styling to Matplotlib figure and axes."""
    fig.patch.set_facecolor(colors["bg"])
    ax.set_facecolor(colors["bg"])
    ax.tick_params(colors=colors["text"], labelsize=9)
    ax.xaxis.label.set_color(colors["text"])
    ax.yaxis.label.set_color(colors["text"])
    ax.title.set_color(colors["text"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(colors["grid"])
    ax.spines["bottom"].set_color(colors["grid"])


def build_gender_bar_chart(filtered_df: pd.DataFrame, colors: dict[str, str]) -> plt.Figure:
    """Build a bar chart comparing average exam scores across genders."""
    gender_stats = (
        filtered_df.groupby("Gender", as_index=False)
        .agg(
            Mean_Score=("Exam_Score", "mean"),
            Count=("Exam_Score", "count"),
        )
        .sort_values("Gender")
    )

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    style_axes(fig, ax, colors)

    x_pos = np.arange(len(gender_stats))
    bar_colors = [colors["secondary"] if g == "Female" else colors["primary"] for g in gender_stats["Gender"]]

    bars = ax.bar(
        x_pos,
        gender_stats["Mean_Score"],
        width=0.48,
        color=bar_colors,
        alpha=0.92,
        edgecolor=colors["text"],
        linewidth=0.8,
        zorder=3,
    )

    y_high = max(100.0, float(gender_stats["Mean_Score"].max()) + 12.0)
    ax.set_ylim(0, y_high)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        [f"{g}\n(n = {int(c):,})" for g, c in zip(gender_stats["Gender"], gender_stats["Count"])],
        fontsize=9.5,
        fontweight="normal",
    )
    ax.set_ylabel("Average Exam Score", fontsize=9.5, color=colors["text"])
    ax.grid(axis="y", color=colors["grid"], linestyle="--", alpha=0.6, zorder=1)
    ax.set_axisbelow(True)

    for bar, mean_val in zip(bars, gender_stats["Mean_Score"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean_val + 1.6,
            f"{mean_val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=colors["text"],
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": colors["panel"],
                "edgecolor": colors["grid"],
                "linewidth": 0.8,
            },
        )

    ax.set_title(
        "Average Exam Score by Gender",
        fontsize=11.5,
        fontweight="bold",
        color=colors["text"],
        pad=12,
        loc="left",
    )

    fig.tight_layout()
    return fig


def build_category_pie_chart(filtered_df: pd.DataFrame, colors: dict[str, str]) -> plt.Figure:
    """Build a pie chart of performance categories with clear non-overlapping labels."""
    cat_counts = (
        filtered_df["Performance_Category"]
        .value_counts()
        .reindex(CATEGORY_ORDER)
        .dropna()
    )
    cat_counts = cat_counts[cat_counts > 0]
    total = int(cat_counts.sum())

    pie_palette = {
        "Excellent": colors["secondary"],
        "Good": colors["primary"],
        "Needs Improvement": colors["danger"],
    }

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    fig.patch.set_facecolor(colors["bg"])
    ax.set_facecolor(colors["bg"])

    percentages = [(cnt / total) * 100 for cnt in cat_counts.values]
    explode = [0.06 if pct < 5.0 else 0.0 for pct in percentages]

    def format_pct(pct: float) -> str:
        return f"{pct:.1f}%" if pct >= 4.0 else ""

    wedges, _, autotexts = ax.pie(
        cat_counts.values,
        labels=None,
        explode=explode,
        autopct=format_pct,
        startangle=140,
        colors=[pie_palette[c] for c in cat_counts.index],
        pctdistance=0.65,
        wedgeprops={"edgecolor": colors["bg"], "linewidth": 2.0},
    )

    for autotext in autotexts:
        autotext.set_color("#FFFFFF")
        autotext.set_fontsize(10)
        autotext.set_fontweight("bold")

    legend_labels = [
        f"{cat}: {int(cnt):,} ({(cnt / total) * 100:.1f}%)"
        for cat, cnt in zip(cat_counts.index, cat_counts.values)
    ]
    legend = ax.legend(
        wedges,
        legend_labels,
        title="Performance Tier",
        loc="center left",
        bbox_to_anchor=(0.96, 0.5),
        frameon=True,
        facecolor=colors["panel"],
        edgecolor=colors["grid"],
        fontsize=8.8,
        labelcolor=colors["text"],
    )
    legend.get_title().set_color(colors["text"])
    legend.get_title().set_fontsize(9)
    legend.get_title().set_fontweight("bold")

    ax.set_title(
        "Performance Category Distribution",
        fontsize=11.5,
        fontweight="bold",
        color=colors["text"],
        pad=12,
        loc="left",
    )
    fig.tight_layout()
    return fig


def build_score_histogram(filtered_df: pd.DataFrame, colors: dict[str, str]) -> plt.Figure:
    """Build a tier-colored histogram of exam scores with threshold markers and summary stats."""
    scores_arr = filtered_df["Exam_Score"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    style_axes(fig, ax, colors)

    min_s = int(np.floor(np.min(scores_arr)))
    max_s = int(np.ceil(np.max(scores_arr)))
    bin_step = 2 if (max_s - min_s) > 25 else 1
    # Align bin edges to include exact 60 and 80 category thresholds
    start_edge = min_s - ((min_s - 60) % bin_step)
    bins = np.arange(start_edge, max_s + bin_step + 1, bin_step)
    if len(bins) < 3:
        bins = np.arange(min_s - 1, max_s + 3, 1)

    counts, edges, patches = ax.hist(
        scores_arr,
        bins=bins,
        edgecolor=colors["bg"],
        linewidth=0.8,
        alpha=0.9,
        zorder=3,
    )

    for patch, left_edge in zip(patches, edges[:-1]):
        if left_edge >= 80:
            patch.set_facecolor(colors["secondary"])
        elif left_edge >= 60:
            patch.set_facecolor(colors["primary"])
        else:
            patch.set_facecolor(colors["danger"])

    mean_val = float(np.mean(scores_arr))
    median_val = float(np.median(scores_arr))
    std_val = float(np.std(scores_arr))

    # Overlay scaled Gaussian curve for distribution shape
    if std_val > 0:
        x_curve = np.linspace(float(edges[0]), float(edges[-1]), 200)
        bin_width = float(edges[1] - edges[0])
        pdf_scaled = (
            (1.0 / (std_val * np.sqrt(2.0 * np.pi)))
            * np.exp(-0.5 * ((x_curve - mean_val) / std_val) ** 2)
            * len(scores_arr)
            * bin_width
        )
        ax.plot(
            x_curve,
            pdf_scaled,
            color=colors["text"],
            linewidth=1.6,
            alpha=0.75,
            label="Normal curve",
            zorder=4,
        )

    ax.axvline(60, color=colors["danger"], linestyle=":", linewidth=1.3, alpha=0.85, zorder=2)
    ax.axvline(80, color=colors["secondary"], linestyle=":", linewidth=1.3, alpha=0.85, zorder=2)
    ax.axvline(
        mean_val,
        color=colors["warning"],
        linestyle="--",
        linewidth=1.8,
        label=f"Mean: {mean_val:.2f}",
        zorder=5,
    )

    max_count = float(np.max(counts)) if len(counts) else 1.0
    ax.set_ylim(0, max_count * 1.18)

    stats_text = (
        f"Mean: {mean_val:.2f}\n"
        f"Median: {median_val:.1f}\n"
        f"Std Dev: {std_val:.2f}\n"
        f"Range: {min_s}–{max_s}"
    )
    ax.text(
        0.97,
        0.95,
        stats_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color=colors["text"],
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": colors["panel"],
            "edgecolor": colors["grid"],
            "linewidth": 0.9,
        },
        zorder=6,
    )

    ax.set_xlabel("Exam Score (colored by performance tier: <60, 60–79, >=80)", fontsize=9, color=colors["text"])
    ax.set_ylabel("Number of Students", fontsize=9.5, color=colors["text"])
    ax.grid(axis="y", color=colors["grid"], linestyle="--", alpha=0.6, zorder=1)
    ax.set_axisbelow(True)

    ax.set_title(
        "Distribution of Exam Scores",
        fontsize=11.5,
        fontweight="bold",
        color=colors["text"],
        pad=18,
        loc="left",
    )
    ax.text(
        0.0,
        1.02,
        "Vertical dotted lines mark 60 (Good) and 80 (Excellent) cutoffs",
        transform=ax.transAxes,
        fontsize=8.5,
        color=colors["muted"],
    )

    leg = ax.legend(loc="upper left", frameon=True, facecolor=colors["panel"], edgecolor=colors["grid"], fontsize=8.5)
    for text in leg.get_texts():
        text.set_color(colors["text"])

    fig.tight_layout()
    return fig


def build_hours_scatter_plot(filtered_df: pd.DataFrame, colors: dict[str, str]) -> plt.Figure:
    """Build a tier-colored scatter plot of hours studied vs. exam score with regression fit."""
    x_hours = filtered_df["Hours_Studied"].to_numpy(dtype=float)
    y_scores = filtered_df["Exam_Score"].to_numpy(dtype=float)
    categories = filtered_df["Performance_Category"].to_numpy()

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    style_axes(fig, ax, colors)

    # Subtle deterministic jitter reduces overplotting on integer study hours
    rng = np.random.default_rng(42)
    x_jittered = x_hours + rng.uniform(-0.22, 0.22, size=len(x_hours))

    tier_styles = [
        ("Good", colors["primary"], 0.30, 16),
        ("Needs Improvement", colors["danger"], 0.72, 24),
        ("Excellent", colors["secondary"], 0.85, 28),
    ]
    for tier, tier_color, alpha_val, size_val in tier_styles:
        mask = categories == tier
        if np.any(mask):
            ax.scatter(
                x_jittered[mask],
                y_scores[mask],
                alpha=alpha_val,
                s=size_val,
                color=tier_color,
                edgecolors="none",
                label=f"{tier} ({int(np.sum(mask)):,})",
                zorder=3,
            )

    ax.axhline(80, color=colors["secondary"], linestyle=":", linewidth=1.2, alpha=0.8, zorder=2)

    subtitle = "Points colored by performance tier"
    if len(x_hours) >= 2 and np.std(x_hours) > 0:
        slope, intercept = np.polyfit(x_hours, y_scores, 1)
        corr = float(np.corrcoef(x_hours, y_scores)[0, 1])
        r_squared = corr ** 2
        x_line = np.linspace(float(np.min(x_hours)), float(np.max(x_hours)), 100)
        y_line = slope * x_line + intercept
        ax.plot(
            x_line,
            y_line,
            color=colors["warning"],
            linewidth=2.2,
            label=f"OLS fit (r = {corr:.2f})",
            zorder=5,
        )
        resid_std = float(np.std(y_scores - (slope * x_hours + intercept)))
        ax.fill_between(
            x_line,
            y_line - resid_std,
            y_line + resid_std,
            color=colors["warning"],
            alpha=0.12,
            zorder=2,
        )
        subtitle = f"Slope: +{slope:.2f} pts/hr  |  R² = {r_squared:.2f}  |  Shaded band: ±1 SD"

    ax.set_xlabel("Hours Studied per Week", fontsize=9.5, color=colors["text"])
    ax.set_ylabel("Exam Score", fontsize=9.5, color=colors["text"])
    ax.grid(True, color=colors["grid"], linestyle="--", alpha=0.5, zorder=1)
    ax.set_axisbelow(True)

    ax.set_title(
        "Hours Studied vs. Exam Score",
        fontsize=11.5,
        fontweight="bold",
        color=colors["text"],
        pad=18,
        loc="left",
    )
    ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.5, color=colors["muted"])

    leg = ax.legend(
        loc="upper right",
        frameon=True,
        facecolor=colors["panel"],
        edgecolor=colors["grid"],
        fontsize=8.2,
        markerscale=1.2,
    )
    for text in leg.get_texts():
        text.set_color(colors["text"])

    fig.tight_layout()
    return fig


def render_module_1(raw_df: pd.DataFrame, clean_df: pd.DataFrame, imputation_df: pd.DataFrame) -> None:
    """Render Module 1: NumPy and Pandas data inspection, cleaning, stats, and feature engineering."""
    st.header("Module 1: NumPy and Pandas Analytics")
    st.caption(
        "Inspect `StudentPerformanceFactors.csv`, handle missing values, compute NumPy statistics, "
        "and engineer `Study_Efficiency` and `Performance_Category`."
    )

    # 1. First 10 student records
    with st.container(border=True):
        st.subheader("First 10 student records")
        st.dataframe(
            raw_df.head(10),
            hide_index=True,
            alt="First 10 student records from StudentPerformanceFactors.csv",
        )

    # 2. Dataset information & missing values
    with st.container(border=True):
        st.subheader("Dataset information and missing values")

        total_missing_before = int(raw_df.isna().sum().sum())
        num_cols = len(raw_df.select_dtypes(include=[np.number]).columns)
        cat_cols = raw_df.shape[1] - num_cols

        with st.grid(4, gap="medium"):
            st.metric("Total records", f"{raw_df.shape[0]:,}", border=True, height="stretch")
            st.metric("Total columns", f"{raw_df.shape[1]}", border=True, height="stretch")
            st.metric(
                "Column types",
                f"{num_cols} numeric / {cat_cols} text",
                border=True,
                height="stretch",
            )
            st.metric(
                "Missing values (raw)",
                f"{total_missing_before:,}",
                border=True,
                height="stretch",
            )

        schema_df = pd.DataFrame(
            {
                "Column": raw_df.columns,
                "Data Type": [str(dtype) for dtype in raw_df.dtypes],
                "Non-Null Count": [int(raw_df[c].notna().sum()) for c in raw_df.columns],
                "Missing Count": [int(raw_df[c].isna().sum()) for c in raw_df.columns],
                "Unique Values": [int(raw_df[c].nunique(dropna=True)) for c in raw_df.columns],
            }
        )

        col_info, col_missing = st.columns([1.3, 1])
        with col_info:
            st.markdown("**Column schema summary**")
            st.dataframe(
                schema_df,
                hide_index=True,
                height=340,
                alt="Schema summary showing data types, non-null counts, and missing counts",
            )
        with col_missing:
            st.markdown("**Missing value handling**")
            if imputation_df.empty:
                st.success("No missing values detected in the dataset.", title="Clean dataset")
            else:
                st.dataframe(
                    imputation_df,
                    hide_index=True,
                    alt="Imputation summary for columns with missing values",
                )
                remaining_missing = int(clean_df.isna().sum().sum())
                st.success(
                    f"Imputed {total_missing_before} missing entries using column mode (categorical) "
                    f"and median (numeric). Remaining missing values: {remaining_missing}.",
                    title="Missing values resolved",
                )

        with st.expander("View raw pandas info() and describe() output"):
            buf = io.StringIO()
            raw_df.info(buf=buf)
            st.code(buf.getvalue(), language="text")
            st.dataframe(
                raw_df.describe(include="all").T.astype(str),
                alt="Descriptive statistics for all dataset columns",
            )

    # 3. NumPy statistical calculations
    with st.container(border=True):
        st.subheader("NumPy statistical summary")
        exam_scores = clean_df["Exam_Score"].to_numpy(dtype=float)
        hours_studied = clean_df["Hours_Studied"].to_numpy(dtype=float)

        mean_score = float(np.mean(exam_scores))
        median_score = float(np.median(exam_scores))
        std_score = float(np.std(exam_scores))
        min_hours = float(np.min(hours_studied))
        max_hours = float(np.max(hours_studied))
        above_80_count = int(np.sum(exam_scores > 80))

        with st.grid(3, gap="medium"):
            st.metric("Mean exam score", f"{mean_score:.2f}", border=True, height="stretch")
            st.metric("Median exam score", f"{median_score:.2f}", border=True, height="stretch")
            st.metric("Std dev of exam score", f"{std_score:.2f}", border=True, height="stretch")
            st.metric("Min hours studied", f"{min_hours:.0f} hrs", border=True, height="stretch")
            st.metric("Max hours studied", f"{max_hours:.0f} hrs", border=True, height="stretch")
            st.metric(
                "Students scoring > 80",
                f"{above_80_count:,}",
                border=True,
                height="stretch",
            )

    # 4. Feature engineering
    with st.container(border=True):
        st.subheader("Engineered features: study efficiency & performance category")
        cat_counts = (
            clean_df["Performance_Category"]
            .value_counts()
            .reindex(CATEGORY_ORDER, fill_value=0)
        )
        with st.grid(3, gap="medium"):
            st.metric(
                "Excellent (Score >= 80)",
                f"{int(cat_counts['Excellent']):,}",
                border=True,
                height="stretch",
            )
            st.metric(
                "Good (Score 60–79)",
                f"{int(cat_counts['Good']):,}",
                border=True,
                height="stretch",
            )
            st.metric(
                "Needs Improvement (Score < 60)",
                f"{int(cat_counts['Needs Improvement']):,}",
                border=True,
                height="stretch",
            )

        preview_cols = [
            "Gender",
            "Hours_Studied",
            "Attendance",
            "Exam_Score",
            "Study_Efficiency",
            "Performance_Category",
        ]
        st.dataframe(
            clean_df[preview_cols].head(15),
            hide_index=True,
            column_config={
                "Study_Efficiency": st.column_config.NumberColumn(
                    "Study_Efficiency", format="%.2f"
                ),
            },
            alt="Preview of dataset with engineered Study_Efficiency and Performance_Category columns",
        )


def render_module_2(clean_df: pd.DataFrame) -> None:
    """Render Module 2: Interactive Data Exploration and Matplotlib Visualizations."""
    st.header("Module 2: Data Exploration and Visualization")
    st.caption(
        "Filter student segments interactively, inspect key KPIs, explore Matplotlib charts, "
        "compare parental involvement groups, and export filtered records."
    )

    gender_options = sorted(clean_df["Gender"].unique().tolist())
    parental_options = [lvl for lvl in PARENTAL_ORDER if lvl in clean_df["Parental_Involvement"].unique()]
    resource_options = [lvl for lvl in PARENTAL_ORDER if lvl in clean_df["Access_to_Resources"].unique()]
    motivation_options = [lvl for lvl in PARENTAL_ORDER if lvl in clean_df["Motivation_Level"].unique()]

    def reset_filters() -> None:
        st.session_state["filter_gender"] = list(gender_options)
        st.session_state["filter_parental"] = list(parental_options)
        st.session_state["filter_resources"] = list(resource_options)
        st.session_state["filter_motivation"] = list(motivation_options)

    st.session_state.setdefault("filter_gender", list(gender_options))
    st.session_state.setdefault("filter_parental", list(parental_options))
    st.session_state.setdefault("filter_resources", list(resource_options))
    st.session_state.setdefault("filter_motivation", list(motivation_options))

    with st.container(border=True):
        header_col, btn_col = st.columns([4, 1], vertical_alignment="center")
        with header_col:
            st.subheader("Interactive filters")
        with btn_col:
            st.button(
                "Reset filters",
                key="reset_filters_btn",
                on_click=reset_filters,
                icon=":material/restart_alt:",
                width="stretch",
            )

        f1, f2, f3, f4 = st.columns(4)
        with f1:
            selected_gender = st.pills(
                "Gender",
                gender_options,
                selection_mode="multi",
                key="filter_gender",
            )
        with f2:
            selected_parental = st.pills(
                "Parental involvement",
                parental_options,
                selection_mode="multi",
                key="filter_parental",
            )
        with f3:
            selected_resources = st.pills(
                "Access to resources",
                resource_options,
                selection_mode="multi",
                key="filter_resources",
            )
        with f4:
            selected_motivation = st.pills(
                "Motivation level",
                motivation_options,
                selection_mode="multi",
                key="filter_motivation",
            )

    filtered_df = clean_df[
        clean_df["Gender"].isin(selected_gender)
        & clean_df["Parental_Involvement"].isin(selected_parental)
        & clean_df["Access_to_Resources"].isin(selected_resources)
        & clean_df["Motivation_Level"].isin(selected_motivation)
    ].copy()

    if filtered_df.empty:
        st.warning(
            "No student records match the current filter combination. Select at least one option in each filter.",
            title="No matching records",
        )
        return

    # Overall statistics
    avg_score = float(filtered_df["Exam_Score"].mean())
    avg_attendance = float(filtered_df["Attendance"].mean())
    avg_hours = float(filtered_df["Hours_Studied"].mean())
    share_pct = (len(filtered_df) / len(clean_df)) * 100

    with st.grid(4, gap="medium"):
        st.metric(
            "Filtered students",
            f"{len(filtered_df):,} ({share_pct:.1f}%)",
            border=True,
            height="stretch",
        )
        st.metric("Average exam score", f"{avg_score:.2f}", border=True, height="stretch")
        st.metric("Average attendance", f"{avg_attendance:.2f}%", border=True, height="stretch")
        st.metric("Average study hours", f"{avg_hours:.2f} hrs", border=True, height="stretch")

    colors = get_plot_colors()

    # Visualizations Row 1: Bar Chart + Pie Chart
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        with st.container(border=True):
            fig = build_gender_bar_chart(filtered_df, colors)
            st.pyplot(fig, width="stretch", alt="Bar chart comparing average exam score across gender")
            plt.close(fig)

    with chart_col2:
        with st.container(border=True):
            fig = build_category_pie_chart(filtered_df, colors)
            st.pyplot(
                fig,
                width="stretch",
                alt="Pie chart showing distribution of students across performance categories",
            )
            plt.close(fig)

    # Visualizations Row 2: Histogram + Scatter Plot
    chart_col3, chart_col4 = st.columns(2)

    with chart_col3:
        with st.container(border=True):
            fig = build_score_histogram(filtered_df, colors)
            st.pyplot(
                fig,
                width="stretch",
                alt="Tier-colored histogram showing distribution of student exam scores and normal curve",
            )
            plt.close(fig)

    with chart_col4:
        with st.container(border=True):
            fig = build_hours_scatter_plot(filtered_df, colors)
            st.pyplot(
                fig,
                width="stretch",
                alt="Scatter plot showing relationship between hours studied and exam scores with OLS trendline",
            )
            plt.close(fig)

    # Comparative summary table by Parental Involvement + CSV download
    with st.container(border=True):
        st.subheader("Comparative summary by parental involvement")
        summary_df = (
            filtered_df.groupby("Parental_Involvement", as_index=False)
            .agg(
                Students=("Exam_Score", "count"),
                Avg_Exam_Score=("Exam_Score", "mean"),
                Median_Exam_Score=("Exam_Score", "median"),
                Min_Exam_Score=("Exam_Score", "min"),
                Max_Exam_Score=("Exam_Score", "max"),
                Avg_Hours_Studied=("Hours_Studied", "mean"),
                Avg_Attendance=("Attendance", "mean"),
            )
        )
        order_rank = {lvl: idx for idx, lvl in enumerate(PARENTAL_ORDER)}
        summary_df["_order"] = summary_df["Parental_Involvement"].map(lambda x: order_rank.get(x, 99))
        summary_df = summary_df.sort_values("_order").drop(columns=["_order"])

        st.dataframe(
            summary_df,
            hide_index=True,
            column_config={
                "Parental_Involvement": "Parental Involvement",
                "Avg_Exam_Score": st.column_config.NumberColumn("Avg Exam Score", format="%.2f"),
                "Median_Exam_Score": st.column_config.NumberColumn("Median Exam Score", format="%.1f"),
                "Avg_Hours_Studied": st.column_config.NumberColumn("Avg Hours Studied", format="%.2f"),
                "Avg_Attendance": st.column_config.NumberColumn("Avg Attendance (%)", format="%.2f"),
            },
            alt="Comparative summary table of exam scores across parental involvement levels",
        )

    with st.container(border=True):
        dl_left, dl_right = st.columns([3, 1], vertical_alignment="center")
        with dl_left:
            st.subheader("Export filtered student records")
            st.caption(f"{len(filtered_df):,} filtered records ready to export.")
        with dl_right:
            csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download CSV",
                data=csv_bytes,
                file_name="filtered_student_performance.csv",
                mime="text/csv",
                icon=":material/download:",
                type="primary",
                width="stretch",
                key="download_filtered_csv",
            )


def render_module_3(clean_df: pd.DataFrame) -> None:
    """Render Module 3: SQLite Database Integration, Search, and CRUD Operations."""
    st.header("Module 3: SQLite Database and Student Records Management")
    st.caption(
        "Manage records stored in `student_performance.db` with parameterized SQL queries: "
        "search by student ID, create new students, update existing records, or delete entries."
    )

    if "db_search_id" not in st.session_state:
        st.session_state["db_search_id"] = None
    if "edit_student_record" not in st.session_state:
        st.session_state["edit_student_record"] = None

    total_db_records = fetch_student_count()

    # Search facility by Student ID
    with st.container(border=True):
        st.subheader("Search student by ID")
        s_col1, s_col2, s_col3 = st.columns([2, 1, 1], vertical_alignment="bottom")
        with s_col1:
            search_id_input = st.number_input(
                "Student ID",
                min_value=1,
                step=1,
                value=1,
                key="search_student_id_input",
            )
        with s_col2:
            search_clicked = st.button(
                "Search",
                key="search_student_btn",
                icon=":material/search:",
                type="primary",
                width="stretch",
            )
        with s_col3:
            clear_clicked = st.button(
                "Clear",
                key="clear_search_btn",
                icon=":material/close:",
                width="stretch",
            )

        if search_clicked:
            st.session_state["db_search_id"] = int(search_id_input)
        if clear_clicked:
            st.session_state["db_search_id"] = None

        active_search_id = st.session_state["db_search_id"]
        if active_search_id is not None:
            found_student = fetch_student_by_id(active_search_id)
            if found_student is None:
                st.warning(
                    f"No student found with Student ID `{active_search_id}`.",
                    title="Student not found",
                )
            else:
                st.success(
                    f"Retrieved record for Student ID `{active_search_id}`.",
                    title="Student found",
                )
                st.dataframe(
                    pd.DataFrame([found_student]),
                    hide_index=True,
                    column_config={
                        "student_id": st.column_config.NumberColumn("Student ID", format="%d"),
                        "age": st.column_config.NumberColumn("Age", format="%d"),
                        "study_efficiency": st.column_config.NumberColumn(
                            "Study Efficiency", format="%.2f"
                        ),
                    },
                    alt=f"Details for student ID {active_search_id}",
                )

    # CRUD operation tabs
    crud_create, crud_update, crud_delete = st.tabs(
        [
            ":material/person_add: Create student",
            ":material/edit: Update student",
            ":material/delete: Delete student",
        ]
    )

    with crud_create:
        with st.form("create_student_form", clear_on_submit=False):
            st.subheader("Add a new student record")
            c1, c2, c3 = st.columns(3)
            with c1:
                new_gender = st.selectbox("Gender", ["Male", "Female"], key="create_gender")
                new_age = st.number_input("Age", min_value=10, max_value=100, value=18, step=1, key="create_age")
            with c2:
                new_hours = st.number_input(
                    "Hours studied", min_value=0, max_value=100, value=20, step=1, key="create_hours"
                )
                new_attendance = st.number_input(
                    "Attendance (%)", min_value=0, max_value=100, value=85, step=1, key="create_attendance"
                )
            with c3:
                new_score = st.number_input(
                    "Exam score", min_value=0, max_value=100, value=75, step=1, key="create_score"
                )
                new_parental = st.selectbox(
                    "Parental involvement", PARENTAL_ORDER, index=1, key="create_parental"
                )

            with st.expander("Additional academic & background attributes"):
                e1, e2, e3 = st.columns(3)
                with e1:
                    new_resources = st.selectbox("Access to resources", PARENTAL_ORDER, index=1, key="create_resources")
                    new_motivation = st.selectbox("Motivation level", PARENTAL_ORDER, index=1, key="create_motivation")
                    new_sleep = st.number_input("Sleep hours", min_value=1, max_value=24, value=7, key="create_sleep")
                    new_prev = st.number_input("Previous scores", min_value=0, max_value=100, value=75, key="create_prev")
                    new_tutoring = st.number_input("Tutoring sessions", min_value=0, max_value=20, value=1, key="create_tutoring")
                with e2:
                    new_extra = st.selectbox("Extracurricular activities", ["Yes", "No"], key="create_extra")
                    new_internet = st.selectbox("Internet access", ["Yes", "No"], key="create_internet")
                    new_income = st.selectbox("Family income", PARENTAL_ORDER, index=1, key="create_income")
                    new_teacher = st.selectbox("Teacher quality", PARENTAL_ORDER, index=1, key="create_teacher")
                    new_school = st.selectbox("School type", ["Public", "Private"], key="create_school")
                with e3:
                    new_peer = st.selectbox("Peer influence", ["Positive", "Neutral", "Negative"], key="create_peer")
                    new_phys = st.number_input("Physical activity", min_value=0, max_value=20, value=3, key="create_phys")
                    new_ld = st.selectbox("Learning disabilities", ["No", "Yes"], key="create_ld")
                    new_ped = st.selectbox(
                        "Parental education level",
                        ["High School", "College", "Postgraduate"],
                        key="create_ped",
                    )
                    new_dist = st.selectbox("Distance from home", ["Near", "Moderate", "Far"], key="create_dist")

            submitted_create = st.form_submit_button(
                "Add student record",
                type="primary",
                icon=":material/add:",
                key="create_submit_btn",
            )
            if submitted_create:
                created_id = insert_student(
                    {
                        "age": int(new_age),
                        "hours_studied": int(new_hours),
                        "attendance": int(new_attendance),
                        "parental_involvement": new_parental,
                        "access_to_resources": new_resources,
                        "extracurricular_activities": new_extra,
                        "sleep_hours": int(new_sleep),
                        "previous_scores": int(new_prev),
                        "motivation_level": new_motivation,
                        "internet_access": new_internet,
                        "tutoring_sessions": int(new_tutoring),
                        "family_income": new_income,
                        "teacher_quality": new_teacher,
                        "school_type": new_school,
                        "peer_influence": new_peer,
                        "physical_activity": int(new_phys),
                        "learning_disabilities": new_ld,
                        "parental_education_level": new_ped,
                        "distance_from_home": new_dist,
                        "gender": new_gender,
                        "exam_score": int(new_score),
                    }
                )
                st.session_state["db_search_id"] = created_id
                st.success(
                    f"Created new student record with Student ID `{created_id}`.",
                    title="Record inserted",
                )
                total_db_records = fetch_student_count()

    with crud_update:
        st.subheader("Modify an existing student record")
        u_col1, u_col2 = st.columns([2, 1], vertical_alignment="bottom")
        with u_col1:
            update_lookup_id = st.number_input(
                "Enter Student ID to load for editing",
                min_value=1,
                step=1,
                value=1,
                key="update_lookup_id",
            )
        with u_col2:
            if st.button(
                "Load student",
                key="load_for_update_btn",
                icon=":material/download_done:",
                width="stretch",
            ):
                loaded = fetch_student_by_id(int(update_lookup_id))
                if loaded is None:
                    st.session_state["edit_student_record"] = None
                    st.warning(
                        f"Student ID `{int(update_lookup_id)}` does not exist.",
                        title="Not found",
                    )
                else:
                    st.session_state["edit_student_record"] = loaded

        edit_rec = st.session_state.get("edit_student_record")
        if edit_rec is not None:
            st.info(
                f"Editing Student ID `{edit_rec['student_id']}` (Current score: {edit_rec['exam_score']}, "
                f"Category: {edit_rec['performance_category']}).",
                title="Loaded record",
            )
            with st.form(f"update_student_form_{edit_rec['student_id']}"):
                uc1, uc2, uc3 = st.columns(3)
                gender_choices = ["Male", "Female"]
                with uc1:
                    upd_gender = st.selectbox(
                        "Gender",
                        gender_choices,
                        index=gender_choices.index(edit_rec["gender"])
                        if edit_rec["gender"] in gender_choices
                        else 0,
                        key="upd_gender",
                    )
                    upd_age = st.number_input(
                        "Age",
                        min_value=10,
                        max_value=100,
                        value=int(edit_rec["age"]) if edit_rec["age"] is not None else 18,
                        step=1,
                        key="upd_age",
                    )
                with uc2:
                    upd_hours = st.number_input(
                        "Hours studied",
                        min_value=0,
                        max_value=100,
                        value=int(edit_rec["hours_studied"]),
                        step=1,
                        key="upd_hours",
                    )
                    upd_attendance = st.number_input(
                        "Attendance (%)",
                        min_value=0,
                        max_value=100,
                        value=int(edit_rec["attendance"]),
                        step=1,
                        key="upd_attendance",
                    )
                with uc3:
                    upd_score = st.number_input(
                        "Exam score",
                        min_value=0,
                        max_value=100,
                        value=int(edit_rec["exam_score"]),
                        step=1,
                        key="upd_score",
                    )
                    upd_parental = st.selectbox(
                        "Parental involvement",
                        PARENTAL_ORDER,
                        index=PARENTAL_ORDER.index(edit_rec["parental_involvement"])
                        if edit_rec["parental_involvement"] in PARENTAL_ORDER
                        else 1,
                        key="upd_parental",
                    )

                uc4, uc5 = st.columns(2)
                with uc4:
                    upd_resources = st.selectbox(
                        "Access to resources",
                        PARENTAL_ORDER,
                        index=PARENTAL_ORDER.index(edit_rec["access_to_resources"])
                        if edit_rec["access_to_resources"] in PARENTAL_ORDER
                        else 1,
                        key="upd_resources",
                    )
                with uc5:
                    upd_motivation = st.selectbox(
                        "Motivation level",
                        PARENTAL_ORDER,
                        index=PARENTAL_ORDER.index(edit_rec["motivation_level"])
                        if edit_rec["motivation_level"] in PARENTAL_ORDER
                        else 1,
                        key="upd_motivation",
                    )

                submitted_update = st.form_submit_button(
                    "Save changes",
                    type="primary",
                    icon=":material/save:",
                    key="update_submit_btn",
                )
                if submitted_update:
                    updated_payload = {
                        **edit_rec,
                        "age": int(upd_age),
                        "gender": upd_gender,
                        "hours_studied": int(upd_hours),
                        "attendance": int(upd_attendance),
                        "exam_score": int(upd_score),
                        "parental_involvement": upd_parental,
                        "access_to_resources": upd_resources,
                        "motivation_level": upd_motivation,
                    }
                    affected = update_student(int(edit_rec["student_id"]), updated_payload)
                    if affected > 0:
                        refreshed = fetch_student_by_id(int(edit_rec["student_id"]))
                        st.session_state["edit_student_record"] = refreshed
                        st.session_state["db_search_id"] = int(edit_rec["student_id"])
                        st.success(
                            f"Updated Student ID `{edit_rec['student_id']}` successfully.",
                            title="Record updated",
                        )
                    else:
                        st.error("Failed to update record; it may have been deleted.")

    with crud_delete:
        st.subheader("Delete a student record")
        d_col1, d_col2 = st.columns([2, 1], vertical_alignment="bottom")
        with d_col1:
            delete_id_input = st.number_input(
                "Student ID to delete",
                min_value=1,
                step=1,
                value=1,
                key="delete_student_id_input",
            )
        with d_col2:
            delete_clicked = st.button(
                "Delete record",
                key="delete_student_btn",
                type="primary",
                icon=":material/delete:",
                width="stretch",
            )

        target_preview = fetch_student_by_id(int(delete_id_input))
        if target_preview is not None:
            st.caption(
                f"Preview — Student ID `{target_preview['student_id']}`: "
                f"{target_preview['gender']}, Hours: {target_preview['hours_studied']}, "
                f"Attendance: {target_preview['attendance']}%, Score: {target_preview['exam_score']} "
                f"({target_preview['performance_category']})."
            )
        else:
            st.caption(f"No student currently exists with ID `{int(delete_id_input)}`.")

        if delete_clicked:
            deleted_rows = delete_student(int(delete_id_input))
            if deleted_rows > 0:
                if st.session_state.get("db_search_id") == int(delete_id_input):
                    st.session_state["db_search_id"] = None
                if (
                    st.session_state.get("edit_student_record") is not None
                    and st.session_state["edit_student_record"]["student_id"] == int(delete_id_input)
                ):
                    st.session_state["edit_student_record"] = None
                st.success(
                    f"Deleted Student ID `{int(delete_id_input)}` from `student_performance.db`.",
                    title="Record deleted",
                )
                total_db_records = fetch_student_count()
            else:
                st.warning(
                    f"No record found with Student ID `{int(delete_id_input)}`.",
                    title="Nothing deleted",
                )

    # Read: Display SQLite student records
    with st.container(border=True):
        top_left, top_right = st.columns([3, 1], vertical_alignment="center")
        with top_left:
            st.subheader("Student records in SQLite database")
            st.caption(f"Showing live records from `student_performance.db` ({total_db_records:,} total rows).")
        with top_right:
            sort_order = st.segmented_control(
                "Order by Student ID",
                ["Newest first", "Oldest first"],
                default="Newest first",
                key="db_sort_order",
            )

        db_df = fetch_all_students(newest_first=(sort_order == "Newest first"))
        st.dataframe(
            db_df,
            hide_index=True,
            height=420,
            column_config={
                "student_id": st.column_config.NumberColumn("Student ID", format="%d", pinned=True),
                "age": st.column_config.NumberColumn("Age", format="%d"),
                "hours_studied": st.column_config.NumberColumn("Hours Studied", format="%d"),
                "attendance": st.column_config.NumberColumn("Attendance (%)", format="%d"),
                "exam_score": st.column_config.NumberColumn("Exam Score", format="%d"),
                "study_efficiency": st.column_config.NumberColumn("Study Efficiency", format="%.2f"),
                "performance_category": st.column_config.TextColumn("Performance Category"),
            },
            alt="All student records retrieved from SQLite database student_performance.db",
        )

    with st.expander("Database maintenance"):
        st.write(
            "Resetting re-creates the `students` table from `StudentPerformanceFactors.csv` "
            "and restores sequential Student IDs starting from `1`."
        )
        if st.button(
            "Reset database to original CSV",
            key="reset_db_btn",
            icon=":material/restore:",
        ):
            init_database(clean_df, force_reset=True)
            st.session_state["db_search_id"] = None
            st.session_state["edit_student_record"] = None
            st.success("Database reset to original CSV records.", title="Database restored")
            st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Student Performance Analytics and Management System",
        page_icon=":material/school:",
        layout="wide",
    )

    if not CSV_PATH.exists():
        st.error(
            f"Required dataset file `{CSV_PATH.name}` was not found in `{BASE_DIR}`.",
            title="Dataset missing",
        )
        st.stop()

    raw_df = load_raw_dataset(str(CSV_PATH))
    clean_df, imputation_df = get_cleaned_dataset(str(CSV_PATH))
    init_database(clean_df)

    with st.sidebar:
        st.header("System Overview")
        st.caption("Powered by NumPy, Pandas, Matplotlib, SQLite & Streamlit")
        st.metric("Source CSV rows", f"{len(raw_df):,}", border=True)
        db_count_slot = st.empty()
        st.divider()
        st.markdown(
            "**Modules**\n"
            "- **Module 1:** NumPy & Pandas preprocessing\n"
            "- **Module 2:** Interactive dashboard & Matplotlib charts\n"
            "- **Module 3:** SQLite CRUD & Student ID search"
        )
        st.caption(f"Dataset: `{CSV_PATH.name}`\nDatabase: `{DB_PATH.name}`")

    st.title("Student Performance Analytics and Management System")
    st.markdown(
        "Analyze academic performance factors, explore visual patterns across student cohorts, "
        "and manage student records in an integrated SQLite database."
    )

    tab1, tab2, tab3 = st.tabs(
        [
            ":material/analytics: 1. NumPy & Pandas Analysis",
            ":material/bar_chart: 2. Exploration & Visualization",
            ":material/database: 3. SQLite Database & CRUD",
        ]
    )

    with tab1:
        render_module_1(raw_df, clean_df, imputation_df)

    with tab2:
        render_module_2(clean_df)

    with tab3:
        render_module_3(clean_df)

    db_count_slot.metric("SQLite DB rows", f"{fetch_student_count():,}", border=True)


if __name__ == "__main__":
    main()
