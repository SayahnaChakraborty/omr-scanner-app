import tempfile
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fpdf import FPDF


def _roll_sort_key(roll_val: str):
    s = str(roll_val).strip()
    return (0, int(s)) if s.isdigit() else (1, s)


def generate_roll_wise_pdf(results_df: pd.DataFrame, exam_title: str = "OMR Examination Results") -> bytes:
    df = results_df.copy()
    df["_sort_key"] = df["Roll No"].apply(_roll_sort_key)
    df = df.sort_values("_sort_key").drop(columns=["_sort_key"]).reset_index(drop=True)

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_fill_color(30, 58, 138)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 12, f"  {exam_title} - Roll Number Wise Marksheet", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    col_widths = [24, 14, 52, 19, 19, 22, 20, 20]
    headers = ["Roll No", "Set", "Student Name", "Correct", "Wrong", "Unattmp.", "Marks", "Pct (%)"]

    pdf.set_fill_color(226, 232, 240)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 9.5)

    for w, h in zip(col_widths, headers):
        pdf.cell(w, 9, h, border=1, align="C", fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "", 9.5)
    for idx, row in df.iterrows():
        if idx % 2 == 1:
            pdf.set_fill_color(248, 250, 252)
            fill = True
        else:
            fill = False

        pdf.cell(col_widths[0], 8, str(row["Roll No"]), border=1, align="C", fill=fill)
        pdf.cell(col_widths[1], 8, str(row["Set"]), border=1, align="C", fill=fill)
        pdf.cell(col_widths[2], 8, f" {str(row['Student Name'])[:26]}", border=1, align="L", fill=fill)
        pdf.cell(col_widths[3], 8, str(row["Correct"]), border=1, align="C", fill=fill)
        pdf.cell(col_widths[4], 8, str(row["Wrong"]), border=1, align="C", fill=fill)
        pdf.cell(col_widths[5], 8, str(row["Unattempted"]), border=1, align="C", fill=fill)

        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(col_widths[6], 8, f"{row['Total Marks']:.2f}", border=1, align="C", fill=fill)
        pdf.set_font("Helvetica", "", 9.5)
        pdf.cell(col_widths[7], 8, f"{row['Percentage']:.1f}%", border=1, align="C", fill=fill)
        pdf.ln()

    return bytes(pdf.output())


def generate_analytics_pdf(
    results_df: pd.DataFrame,
    question_accuracy: pd.Series,
    max_marks: float,
    pass_percentage: float = 40.0,
    exam_title: str = "OMR Examination Analytics"
) -> bytes:
    marks = results_df["Total Marks"].astype(float)
    pcts = results_df["Percentage"].astype(float)

    mean_val = float(marks.mean())
    median_val = float(marks.median())
    mode_series = marks.mode()
    mode_val = ", ".join(f"{m:.2f}" for m in mode_series.tolist()) if not mode_series.empty else "N/A"
    std_val = float(marks.std(ddof=0)) if len(marks) > 1 else 0.0
    var_val = float(marks.var(ddof=0)) if len(marks) > 1 else 0.0

    top_idx = marks.idxmax()
    low_idx = marks.idxmin()
    top_score = float(marks.loc[top_idx])
    top_student = f"{results_df.loc[top_idx, 'Student Name']} (Roll: {results_df.loc[top_idx, 'Roll No']})"
    low_score = float(marks.loc[low_idx])
    low_student = f"{results_df.loc[low_idx, 'Student Name']} (Roll: {results_df.loc[low_idx, 'Roll No']})"

    q1 = float(np.percentile(marks, 25))
    q3 = float(np.percentile(marks, 75))
    iqr = q3 - q1

    passed_count = int((pcts >= pass_percentage).sum())
    total_students = len(results_df)
    pass_rate = (passed_count / total_students * 100.0) if total_students > 0 else 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=160)

    ax1.hist(marks, bins=min(10, max(4, total_students)), color="#2563EB", edgecolor="white", alpha=0.85)
    ax1.axvline(mean_val, color="#DC2626", linestyle="--", linewidth=1.8, label=f"Mean ({mean_val:.2f})")
    ax1.axvline(median_val, color="#16A34A", linestyle="-.", linewidth=1.8, label=f"Median ({median_val:.2f})")
    ax1.set_title("Score Distribution", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Total Marks")
    ax1.set_ylabel("Number of Students")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    q_labels = [f"Q{q}" for q in question_accuracy.index]
    colors = ["#16A34A" if v >= 50 else "#EF4444" for v in question_accuracy.values]
    ax2.bar(q_labels, question_accuracy.values, color=colors, alpha=0.88)
    ax2.set_title("Question-Wise Accuracy (%)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Correct (%)")
    ax2.set_ylim(0, 105)
    ax2.tick_params(axis="x", rotation=45, labelsize=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    tmp_chart = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    fig.savefig(tmp_chart.name, format="png")
    plt.close(fig)
    tmp_chart.close()

    try:
        pdf = FPDF(orientation="P", unit="mm", format="A4")
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        pdf.set_fill_color(15, 118, 110)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 15)
        pdf.cell(0, 12, f"  {exam_title} - Numeric Analytics Report", fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(5)

        metrics = [
            ("Total Students Evaluated", f"{total_students}"),
            ("Maximum Possible Marks", f"{max_marks:.2f}"),
            ("Mean (Average) Score", f"{mean_val:.2f}  ({(mean_val / max_marks * 100):.1f}%)"),
            ("Median Score", f"{median_val:.2f}"),
            ("Mode Score(s)", f"{mode_val}"),
            ("Standard Deviation / Variance", f"SD: {std_val:.2f}   |   Variance: {var_val:.2f}"),
            ("Topmost (Highest) Score", f"{top_score:.2f}  -  {top_student}"),
            ("Lowermost (Lowest) Score", f"{low_score:.2f}  -  {low_student}"),
            ("Score Range (Max - Min)", f"{(top_score - low_score):.2f}"),
            ("Quartiles (Q1 / Q3 / IQR)", f"Q1: {q1:.2f}   |   Q3: {q3:.2f}   |   IQR: {iqr:.2f}"),
            (f"Pass Rate (>= {pass_percentage:.0f}%)", f"{passed_count} / {total_students} Passed  ({pass_rate:.1f}%)"),
        ]

        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(0, 8, "1. Key Statistical Summary", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

        for idx, (label, val) in enumerate(metrics):
            pdf.set_fill_color(241, 245, 249) if idx % 2 == 0 else pdf.set_fill_color(255, 255, 255)
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.cell(72, 8, f"  {label}", border=1, fill=True)
            pdf.set_font("Helvetica", "", 9.5)
            pdf.cell(118, 8, f"  {val}", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

        unique_sets = sorted(results_df["Set"].unique().tolist())
        if len(unique_sets) > 1:
            pdf.ln(5)
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(0, 8, "2. Question Paper Set Breakdown", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)

            set_headers = ["Paper Set", "Students", "Mean Score", "Median Score", "Highest Score", "Lowest Score"]
            set_widths = [30, 26, 33, 33, 34, 34]
            pdf.set_fill_color(226, 232, 240)
            pdf.set_font("Helvetica", "B", 9)
            for w, h in zip(set_widths, set_headers):
                pdf.cell(w, 8, h, border=1, align="C", fill=True)
            pdf.ln()

            pdf.set_font("Helvetica", "", 9)
            for s_name in unique_sets:
                s_marks = results_df[results_df["Set"] == s_name]["Total Marks"].astype(float)
                pdf.cell(set_widths[0], 7.5, f"Set {s_name}", border=1, align="C")
                pdf.cell(set_widths[1], 7.5, f"{len(s_marks)}", border=1, align="C")
                pdf.cell(set_widths[2], 7.5, f"{s_marks.mean():.2f}", border=1, align="C")
                pdf.cell(set_widths[3], 7.5, f"{s_marks.median():.2f}", border=1, align="C")
                pdf.cell(set_widths[4], 7.5, f"{s_marks.max():.2f}", border=1, align="C")
                pdf.cell(set_widths[5], 7.5, f"{s_marks.min():.2f}", border=1, align="C")
                pdf.ln()

        chart_sec_num = "3" if len(unique_sets) > 1 else "2"
        pdf.ln(6)
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, f"{chart_sec_num}. Performance & Question Difficulty Charts", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        pdf.image(tmp_chart.name, x=10, w=190)

        if not question_accuracy.empty:
            easiest_q = question_accuracy.idxmax()
            hardest_q = question_accuracy.idxmin()
            pdf.ln(4)
            pdf.set_font("Helvetica", "", 9.5)
            pdf.cell(
                0, 7,
                f"Easiest Question: Q{easiest_q} ({question_accuracy[easiest_q]:.1f}% correct)   |   "
                f"Hardest Question: Q{hardest_q} ({question_accuracy[hardest_q]:.1f}% correct)",
                new_x="LMARGIN", new_y="NEXT"
            )

        return bytes(pdf.output())
    finally:
        if os.path.exists(tmp_chart.name):
            os.remove(tmp_chart.name)
