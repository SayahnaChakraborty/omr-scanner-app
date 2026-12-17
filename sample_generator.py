import os
import zipfile
import random
import cv2
import numpy as np
from omr_engine import CANVAS_W, CANVAS_H, NAME_BOX, SET_BOX, SET_CONFIG, ROLL_CONFIG, ANSWER_CONFIG


def draw_omr_sheet(
    student_name: str = "",
    roll_no: str = "",
    paper_set: str = "",
    answers: dict = None,
    num_questions: int = 20,
    add_slight_tilt: bool = False
) -> np.ndarray:
    img = np.ones((CANVAS_H, CANVAS_W, 3), dtype=np.uint8) * 255
    answers = answers or {}

    anchors = [(50, 50), (950, 50), (950, 1350), (50, 1350)]
    for cx, cy in anchors:
        cv2.rectangle(img, (cx - 20, cy - 20), (cx + 20, cy + 20), (0, 0, 0), -1)

    cv2.putText(img, "STANDARDIZED OMR ANSWER SHEET", (230, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 0), 2)
    cv2.line(img, (80, 95), (920, 95), (0, 0, 0), 2)

    x1, y1, x2, y2 = NAME_BOX
    cv2.putText(img, "STUDENT NAME:", (x1, y1 - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 2)
    if student_name:
        cv2.putText(img, student_name.upper(), (x1 + 14, y1 + 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, (20, 20, 20), 2)

    sx1, sy1, sx2, sy2 = SET_BOX
    cv2.putText(img, "QUESTION PAPER SET:", (sx1, sy1 - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.rectangle(img, (sx1, sy1), (sx2, sy2), (0, 0, 0), 2)
    for idx, label in enumerate(SET_CONFIG["options"]):
        cx = SET_CONFIG["start_x"] + idx * SET_CONFIG["dx"]
        cy = SET_CONFIG["y"]
        if paper_set.upper() == label:
            cv2.circle(img, (cx, cy), SET_CONFIG["radius"], (15, 15, 15), -1)
        else:
            cv2.circle(img, (cx, cy), SET_CONFIG["radius"], (0, 0, 0), 2)
            cv2.putText(img, label, (cx - 7, cy + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 80, 80), 1)

    cv2.putText(img, "ROLL NUMBER", (ROLL_CONFIG["start_x"] - 10, 125),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    padded_roll = roll_no.zfill(ROLL_CONFIG["digits"]) if roll_no else ""
    for col in range(ROLL_CONFIG["digits"]):
        cx = ROLL_CONFIG["start_x"] + col * ROLL_CONFIG["dx"]
        cv2.rectangle(img, (cx - 14, 130), (cx + 14, 148), (120, 120, 120), 1)
        if padded_roll and col < len(padded_roll):
            cv2.putText(img, padded_roll[col], (cx - 6, 145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 2)

        for digit in range(10):
            cy = ROLL_CONFIG["start_y"] + digit * ROLL_CONFIG["dy"]
            is_filled = bool(padded_roll and padded_roll[col] == str(digit))
            if is_filled:
                cv2.circle(img, (cx, cy), ROLL_CONFIG["radius"], (15, 15, 15), -1)
            else:
                cv2.circle(img, (cx, cy), ROLL_CONFIG["radius"], (0, 0, 0), 2)
                cv2.putText(img, str(digit), (cx - 5, cy + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 90, 90), 1)

    cv2.line(img, (80, 460), (920, 460), (0, 0, 0), 2)
    cv2.putText(img, "ANSWERS (DARKEN ONE BUBBLE COMPLETELY)", (270, 490),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    options = ANSWER_CONFIG["options"]
    for q_idx in range(num_questions):
        col_group = q_idx // ANSWER_CONFIG["rows_per_col"]
        row_in_col = q_idx % ANSWER_CONFIG["rows_per_col"]
        base_x = ANSWER_CONFIG["col_x"][col_group]
        cy = ANSWER_CONFIG["start_y"] + row_in_col * ANSWER_CONFIG["dy"]
        q_num = q_idx + 1

        cv2.putText(img, f"Q{q_num:02d}", (base_x - 65, cy + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        selected = answers.get(q_num, "")
        for opt_idx, opt_label in enumerate(options):
            cx = base_x + opt_idx * ANSWER_CONFIG["dx"]
            if selected == opt_label:
                cv2.circle(img, (cx, cy), ANSWER_CONFIG["radius"], (15, 15, 15), -1)
            else:
                cv2.circle(img, (cx, cy), ANSWER_CONFIG["radius"], (0, 0, 0), 2)
                cv2.putText(img, opt_label, (cx - 6, cy + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1)

    if add_slight_tilt:
        angle = random.uniform(-2.5, 2.5)
        rot_mat = cv2.getRotationMatrix2D((CANVAS_W // 2, CANVAS_H // 2), angle, 0.96)
        img = cv2.warpAffine(img, rot_mat, (CANVAS_W, CANVAS_H), borderValue=(235, 235, 235))

    return img


def create_sample_dataset(output_dir: str = "sample_omr_files", num_questions: int = 20):
    keys_dir = os.path.join(output_dir, "answer_keys")
    students_dir = os.path.join(output_dir, "student_sheets")
    os.makedirs(keys_dir, exist_ok=True)
    os.makedirs(students_dir, exist_ok=True)
    options = ["A", "B", "C", "D"]

    blank = draw_omr_sheet(num_questions=num_questions)
    cv2.imwrite(os.path.join(output_dir, "0_blank_printable_omr.png"), blank)

    key_sets = {
        "A": {q: options[(q * 3 + 1) % 4] for q in range(1, num_questions + 1)},
        "B": {q: options[(q * 2 + 3) % 4] for q in range(1, num_questions + 1)},
    }

    keys_zip_path = os.path.join(output_dir, "answer_keys_folder.zip")
    with zipfile.ZipFile(keys_zip_path, "w") as zf:
        for set_label, ans_map in key_sets.items():
            key_img = draw_omr_sheet(
                student_name=f"ANSWER KEY SET {set_label}",
                roll_no="000000",
                paper_set=set_label,
                answers=ans_map,
                num_questions=num_questions
            )
            fname = f"answer_key_set_{set_label}.png"
            fpath = os.path.join(keys_dir, fname)
            cv2.imwrite(fpath, key_img)
            zf.write(fpath, arcname=fname)

    students = [
        ("Aarav Sharma", "240105", "A", 0.90),
        ("Priya Verma", "240101", "B", 0.80),
        ("Rohan Das", "240108", "A", 0.45),
        ("Sneha Nair", "240102", "B", 0.95),
        ("Kabir Sen", "240103", "A", 0.65),
        ("Ananya Roy", "240104", "B", 0.70),
    ]

    students_zip_path = os.path.join(output_dir, "student_sheets_folder.zip")
    with zipfile.ZipFile(students_zip_path, "w") as zf:
        for name, roll, p_set, accuracy in students:
            active_key = key_sets[p_set]
            stu_ans = {}
            for q in range(1, num_questions + 1):
                r = random.random()
                if r < accuracy:
                    stu_ans[q] = active_key[q]
                elif r < accuracy + 0.25:
                    wrong_choices = [o for o in options if o != active_key[q]]
                    stu_ans[q] = random.choice(wrong_choices)

            stu_img = draw_omr_sheet(
                student_name=name,
                roll_no=roll,
                paper_set=p_set,
                answers=stu_ans,
                num_questions=num_questions,
                add_slight_tilt=True
            )
            fname = f"student_{roll}_Set{p_set}_{name.replace(' ', '_')}.png"
            fpath = os.path.join(students_dir, fname)
            cv2.imwrite(fpath, stu_img)
            zf.write(fpath, arcname=fname)

    return output_dir


if __name__ == "__main__":
    folder = create_sample_dataset()
    print(f"Sample OMR files generated in: ./{folder}")
