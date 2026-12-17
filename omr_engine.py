import io
import zipfile
import cv2
import numpy as np
import fitz
from typing import List, Dict, Tuple, Optional

CANVAS_W = 1000
CANVAS_H = 1400

CANONICAL_ANCHORS = np.array([
    [50, 50],
    [950, 50],
    [950, 1350],
    [50, 1350]
], dtype="float32")

NAME_BOX = (90, 145, 520, 215)

SET_BOX = (90, 270, 520, 385)

SET_CONFIG = {
    "start_x": 150,
    "dx": 95,
    "y": 335,
    "radius": 18,
    "options": ["A", "B", "C", "D"]
}

ROLL_CONFIG = {
    "start_x": 590,
    "dx": 52,
    "digits": 6,
    "start_y": 160,
    "dy": 28,
    "radius": 10
}

ANSWER_CONFIG = {
    "col_x": [160, 590],
    "dx": 55,
    "start_y": 520,
    "dy": 75,
    "rows_per_col": 10,
    "radius": 16,
    "options": ["A", "B", "C", "D"]
}


def _decode_bytes_to_images(filename: str, raw_bytes: bytes) -> List[Tuple[str, np.ndarray]]:
    images = []
    lower_name = filename.lower()

    if lower_name.endswith(".pdf"):
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        for page_idx in range(len(doc)):
            page = doc.load_page(page_idx)
            pix = page.get_pixmap(dpi=200)
            img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n
            )
            if pix.n == 4:
                bgr = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
            else:
                bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            images.append((f"{filename} (Page {page_idx + 1})", bgr))
    elif lower_name.endswith((".png", ".jpg", ".jpeg")):
        np_arr = np.frombuffer(raw_bytes, np.uint8)
        bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            images.append((filename, bgr))

    return images


def load_images_from_upload(uploaded_file) -> List[Tuple[str, np.ndarray]]:
    filename = uploaded_file.name
    raw_bytes = uploaded_file.read()
    uploaded_file.seek(0)

    if filename.lower().endswith(".zip"):
        images = []
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            for member in sorted(zf.namelist()):
                base_name = member.split("/")[-1]
                if not base_name or base_name.startswith(".") or "__MACOSX" in member:
                    continue
                if base_name.lower().endswith((".png", ".jpg", ".jpeg", ".pdf")):
                    member_bytes = zf.read(member)
                    images.extend(_decode_bytes_to_images(base_name, member_bytes))
        return images

    return _decode_bytes_to_images(filename, raw_bytes)


def _find_corner_anchors(gray: np.ndarray) -> Optional[np.ndarray]:
    h, w = gray.shape
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    quadrants = {"TL": [], "TR": [], "BR": [], "BL": []}
    min_area = (w * h) * 0.0003
    max_area = (w * h) * 0.015

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_area <= area <= max_area):
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) != 4:
            continue

        x, y, bw, bh = cv2.boundingRect(approx)
        aspect_ratio = bw / float(bh)
        extent = area / float(bw * bh)

        if 0.75 <= aspect_ratio <= 1.35 and extent >= 0.70:
            cx, cy = x + bw / 2.0, y + bh / 2.0
            if cx < w * 0.35 and cy < h * 0.35:
                quadrants["TL"].append((area, (cx, cy)))
            elif cx > w * 0.65 and cy < h * 0.35:
                quadrants["TR"].append((area, (cx, cy)))
            elif cx > w * 0.65 and cy > h * 0.65:
                quadrants["BR"].append((area, (cx, cy)))
            elif cx < w * 0.35 and cy > h * 0.65:
                quadrants["BL"].append((area, (cx, cy)))

    if any(len(v) == 0 for v in quadrants.values()):
        return None

    pts = [
        max(quadrants["TL"], key=lambda item: item[0])[1],
        max(quadrants["TR"], key=lambda item: item[0])[1],
        max(quadrants["BR"], key=lambda item: item[0])[1],
        max(quadrants["BL"], key=lambda item: item[0])[1],
    ]
    return np.array(pts, dtype="float32")


def warp_omr_sheet(bgr_img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    src_pts = _find_corner_anchors(gray)
    if src_pts is not None:
        matrix = cv2.getPerspectiveTransform(src_pts, CANONICAL_ANCHORS)
        return cv2.warpPerspective(bgr_img, matrix, (CANVAS_W, CANVAS_H))
    return cv2.resize(bgr_img, (CANVAS_W, CANVAS_H))


def _bubble_fill_ratio(thresh_inv: np.ndarray, cx: int, cy: int, radius: int) -> float:
    inner_r = max(3, int(radius * 0.75))
    mask = np.zeros(thresh_inv.shape, dtype=np.uint8)
    cv2.circle(mask, (cx, cy), inner_r, 255, -1)

    total_pixels = cv2.countNonZero(mask)
    if total_pixels == 0:
        return 0.0
    filled_pixels = cv2.countNonZero(cv2.bitwise_and(thresh_inv, thresh_inv, mask=mask))
    return filled_pixels / float(total_pixels)


def extract_paper_set(thresh_inv: np.ndarray, fill_threshold: float = 0.42) -> str:
    marked = []
    cy = SET_CONFIG["y"]
    for idx, label in enumerate(SET_CONFIG["options"]):
        cx = SET_CONFIG["start_x"] + idx * SET_CONFIG["dx"]
        ratio = _bubble_fill_ratio(thresh_inv, cx, cy, SET_CONFIG["radius"])
        if ratio >= fill_threshold:
            marked.append(label)

    if len(marked) == 1:
        return marked[0]
    if len(marked) > 1:
        return "MULTIPLE"
    return "UNMARKED"


def extract_roll_number(thresh_inv: np.ndarray, fill_threshold: float = 0.42) -> str:
    digits = []
    for col in range(ROLL_CONFIG["digits"]):
        cx = ROLL_CONFIG["start_x"] + col * ROLL_CONFIG["dx"]
        ratios = []
        for digit in range(10):
            cy = ROLL_CONFIG["start_y"] + digit * ROLL_CONFIG["dy"]
            ratio = _bubble_fill_ratio(thresh_inv, cx, cy, ROLL_CONFIG["radius"])
            ratios.append((ratio, str(digit)))

        best_ratio, best_digit = max(ratios, key=lambda x: x[0])
        digits.append(best_digit if best_ratio >= fill_threshold else "?")
    return "".join(digits)


def extract_student_name(warped_bgr: np.ndarray, ocr_reader=None) -> str:
    if ocr_reader is None:
        return "Student"
    x1, y1, x2, y2 = NAME_BOX
    roi = warped_bgr[y1:y2, x1:x2]
    try:
        results = ocr_reader.readtext(roi, detail=0)
        cleaned = " ".join(results).strip()
        for prefix in ["NAME:", "NAME", "STUDENT NAME:"]:
            if cleaned.upper().startswith(prefix):
                cleaned = cleaned[len(prefix):].strip()
        return cleaned if cleaned else "Unknown"
    except Exception:
        return "Unknown"


def extract_answers(
    thresh_inv: np.ndarray,
    num_questions: int = 20,
    fill_threshold: float = 0.42
) -> Dict[int, str]:
    answers = {}
    options = ANSWER_CONFIG["options"]

    for q_idx in range(num_questions):
        col_group = q_idx // ANSWER_CONFIG["rows_per_col"]
        row_in_col = q_idx % ANSWER_CONFIG["rows_per_col"]

        if col_group >= len(ANSWER_CONFIG["col_x"]):
            break

        base_x = ANSWER_CONFIG["col_x"][col_group]
        cy = ANSWER_CONFIG["start_y"] + row_in_col * ANSWER_CONFIG["dy"]

        marked = []
        for opt_idx, opt_label in enumerate(options):
            cx = base_x + opt_idx * ANSWER_CONFIG["dx"]
            ratio = _bubble_fill_ratio(thresh_inv, cx, cy, ANSWER_CONFIG["radius"])
            if ratio >= fill_threshold:
                marked.append(opt_label)

        q_num = q_idx + 1
        if len(marked) == 1:
            answers[q_num] = marked[0]
        elif len(marked) == 0:
            answers[q_num] = "BLANK"
        else:
            answers[q_num] = "MULTIPLE"

    return answers


def process_omr_image(
    bgr_img: np.ndarray,
    num_questions: int = 20,
    ocr_reader=None,
    extract_identity: bool = True
) -> Dict:
    warped = warp_omr_sheet(bgr_img)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh_inv = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    paper_set = extract_paper_set(thresh_inv)
    roll_no = extract_roll_number(thresh_inv) if extract_identity else "KEY"
    name = extract_student_name(warped, ocr_reader) if extract_identity else "Answer Key"
    answers = extract_answers(thresh_inv, num_questions=num_questions)

    return {
        "paper_set": paper_set,
        "roll_no": roll_no,
        "name": name,
        "answers": answers,
        "warped_preview": warped
    }

