import streamlit as st
import pandas as pd
import easyocr
from omr_engine import load_images_from_upload, process_omr_image
from pdf_generator import generate_roll_wise_pdf, generate_analytics_pdf
from sample_generator import create_sample_dataset

st.set_page_config(page_title="OMR Sheet Scanner & Analytics", layout="wide")


@st.cache_resource
def get_ocr_reader():
    try:
        return easyocr.Reader(["en"], gpu=False)
    except Exception:
        return None


def parse_csv_answer_keys(uploaded_csv, num_questions: int) -> dict:
    df = pd.read_csv(uploaded_csv)
    df.columns = [c.strip().lower() for c in df.columns]
    keys_by_set = {}

    if "set" in df.columns:
        for _, row in df.iterrows():
            s_label = str(row["set"]).strip().upper()
            q = int(row["question"])
            if 1 <= q <= num_questions:
                keys_by_set.setdefault(s_label, {})[q] = str(row["answer"]).strip().upper()
    else:
        q_col = df.columns[0]
        a_col = df.columns[1]
        keys_by_set["A"] = {}
        for _, row in df.iterrows():
            q = int(row[q_col])
            if 1 <= q <= num_questions:
                keys_by_set["A"][q] = str(row[a_col]).strip().upper()

    return keys_by_set


def evaluate_students(
    raw_students: list,
    answer_keys: dict,
    num_questions: int,
    marks_correct: float,
    marks_wrong: float
):
    available_sets = sorted(answer_keys.keys())
    default_set = available_sets[0] if available_sets else "A"
    max_marks = float(num_questions) * float(marks_correct)

    records = []
    q_correct_counts = {q: 0 for q in range(1, num_questions + 1)}

    for item in raw_students:
        stu_set = str(item["paper_set"]).strip().upper()
        if stu_set not in answer_keys:
            stu_set = default_set

        active_key = answer_keys.get(stu_set, {})
        stu_ans = item["answers"]

        correct = 0
        wrong = 0
        unattempted = 0

        for q in range(1, num_questions + 1):
            expected = active_key.get(q, "BLANK")
            given = stu_ans.get(q, "BLANK")

            if given == "BLANK":
                unattempted += 1
            elif given == expected and expected not in ("BLANK", "MULTIPLE"):
                correct += 1
                q_correct_counts[q] += 1
            else:
                wrong += 1

        total_score = (correct * marks_correct) - (wrong * marks_wrong)
        pct = (total_score / max_marks * 100.0) if max_marks > 0 else 0.0

        records.append({
            "Source File": item["source_file"],
            "Roll No": item["roll_no"],
            "Set": stu_set,
            "Student Name": item["name"],
            "Correct": correct,
            "Wrong": wrong,
            "Unattempted": unattempted,
            "Total Marks": round(total_score, 2),
            "Percentage": round(pct, 2)
        })

    return pd.DataFrame(records), q_correct_counts, max_marks


with st.sidebar:
    st.header("Exam Settings")
    exam_title = st.text_input("Exam Title", value="Mid-Semester Assessment 2026")
    num_questions = st.number_input("Total Questions", min_value=5, max_value=20, value=20, step=1)
    marks_correct = st.number_input("Marks per Correct Answer", min_value=0.5, max_value=10.0, value=4.0, step=0.5)
    marks_wrong = st.number_input("Negative Marks per Wrong Answer", min_value=0.0, max_value=5.0, value=1.0, step=0.25)
    pass_pct = st.slider("Pass Percentage (%)", min_value=10, max_value=90, value=40, step=5)

    st.divider()
    st.subheader("Quick Test Helper")
    if st.button("Generate Sample OMR Sets & ZIPs", use_container_width=True):
        folder = create_sample_dataset(num_questions=int(num_questions))
        st.success(f"Created `./{folder}/answer_keys_folder.zip` and `./{folder}/student_sheets_folder.zip`")

st.title("OMR Sheet Scanner & Analytics Generator")
st.caption("Upload single files, multiple files, or zipped folders for both Answer Keys (Set A/B/C/D) and Student OMR Sheets.")

col_key, col_sheets = st.columns(2)

with col_key:
    st.subheader("1. Upload Answer Key(s)")
    key_files = st.file_uploader(
        "Upload Answer Key(s) — Single, Multiple Sets, PDF, ZIP folder, or CSV",
        type=["png", "jpg", "jpeg", "pdf", "zip", "csv"],
        accept_multiple_files=True,
        key="answer_key_uploader"
    )

with col_sheets:
    st.subheader("2. Upload Student OMR Sheets")
    student_files = st.file_uploader(
        "Upload Student OMR Sheets — Multiple Images, Multi-page PDF, or ZIP folder",
        type=["png", "jpg", "jpeg", "pdf", "zip"],
        accept_multiple_files=True,
        key="student_sheets_uploader"
    )

if key_files and student_files:
    if st.button("Scan & Evaluate OMR Sheets", type="primary", use_container_width=True):
        with st.spinner("Extracting answer keys, reading paper sets, and scanning student sheets..."):
            ocr_reader = get_ocr_reader()
            answer_keys = {}
            fallback_letters = ["A", "B", "C", "D"]

            for k_file in key_files:
                if k_file.name.lower().endswith(".csv"):
                    csv_keys = parse_csv_answer_keys(k_file, int(num_questions))
                    answer_keys.update(csv_keys)
                else:
                    key_imgs = load_images_from_upload(k_file)
                    for _, bgr_img in key_imgs:
                        key_scan = process_omr_image(
                            bgr_img,
                            num_questions=int(num_questions),
                            extract_identity=False
                        )
                        detected_set = key_scan["paper_set"]
                        if detected_set not in fallback_letters:
                            detected_set = next(
                                (ltr for ltr in fallback_letters if ltr not in answer_keys),
                                "A"
                            )
                        answer_keys[detected_set] = key_scan["answers"]

            if not answer_keys:
                st.error("No valid Answer Key sheets could be decoded.")
                st.stop()

            raw_students = []
            for s_file in student_files:
                pages = load_images_from_upload(s_file)
                for label, bgr_img in pages:
                    scan = process_omr_image(
                        bgr_img,
                        num_questions=int(num_questions),
                        ocr_reader=ocr_reader,
                        extract_identity=True
                    )
                    raw_students.append({
                        "source_file": label,
                        "roll_no": scan["roll_no"],
                        "paper_set": scan["paper_set"],
                        "name": scan["name"],
                        "answers": scan["answers"]
                    })

            if not raw_students:
                st.error("No valid Student OMR sheets could be decoded.")
                st.stop()

            st.session_state["answer_keys"] = answer_keys
            st.session_state["raw_students"] = raw_students
            st.session_state["num_questions"] = int(num_questions)
            st.session_state["marks_correct"] = float(marks_correct)
            st.session_state["marks_wrong"] = float(marks_wrong)

if "raw_students" in st.session_state and st.session_state["raw_students"]:
    st.divider()
    answer_keys = st.session_state["answer_keys"]

    with st.expander(f"Detected Answer Keys ({len(answer_keys)} Set(s) Loaded)", expanded=False):
        key_rows = {}
        for s_label in sorted(answer_keys.keys()):
            key_rows[f"Set {s_label}"] = answer_keys[s_label]
        st.dataframe(pd.DataFrame(key_rows).T, use_container_width=True)

    initial_df, _, _ = evaluate_students(
        st.session_state["raw_students"],
        answer_keys,
        st.session_state["num_questions"],
        st.session_state["marks_correct"],
        st.session_state["marks_wrong"]
    )

    st.subheader("Scanned Results (Editable Before PDF Export)")
    st.info("Verify Student Names, Roll Numbers, or Paper Sets below. Changing a student's Set automatically recalculates their score.")

    edited_meta_df = st.data_editor(
        initial_df,
        use_container_width=True,
        num_rows="fixed",
        column_config={
            "Set": st.column_config.SelectboxColumn(
                "Set",
                options=sorted(answer_keys.keys()),
                required=True
            )
        },
        disabled=["Source File", "Correct", "Wrong", "Unattempted", "Total Marks", "Percentage"]
    )

    for idx, row in edited_meta_df.iterrows():
        st.session_state["raw_students"][idx]["roll_no"] = row["Roll No"]
        st.session_state["raw_students"][idx]["name"] = row["Student Name"]
        st.session_state["raw_students"][idx]["paper_set"] = row["Set"]

    final_df, q_counts, max_marks = evaluate_students(
        st.session_state["raw_students"],
        answer_keys,
        st.session_state["num_questions"],
        st.session_state["marks_correct"],
        st.session_state["marks_wrong"]
    )

    total_students = len(final_df)
    q_accuracy = pd.Series({
        q: (count / total_students * 100.0)
        for q, count in q_counts.items()
    })

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Students Scanned", total_students)
    m2.metric("Mean Marks", f"{final_df['Total Marks'].mean():.2f}")
    m3.metric("Median Marks", f"{final_df['Total Marks'].median():.2f}")
    m4.metric("Topmost Score", f"{final_df['Total Marks'].max():.2f}")

    roll_pdf_bytes = generate_roll_wise_pdf(final_df, exam_title=exam_title)
    analytics_pdf_bytes = generate_analytics_pdf(
        final_df,
        question_accuracy=q_accuracy,
        max_marks=max_marks,
        pass_percentage=float(pass_pct),
        exam_title=exam_title
    )

    st.subheader("Download Final PDF Reports")
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Download PDF 1: Roll-Number Wise Marks",
            data=roll_pdf_bytes,
            file_name="Roll_Number_Wise_Marks.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True
        )
    with dl2:
        st.download_button(
            label="Download PDF 2: Numeric Analytics Report",
            data=analytics_pdf_bytes,
            file_name="Numeric_Analytics_Report.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True
        )
