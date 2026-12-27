import hashlib
import io
import re
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageOps

FIELD_NAMES = [
    "1A", "1B", "1C", "1D", "1E", "Part A Total",
    "2A", "2B", "2 Total",
    "3A", "3B", "3 Total", "3 Best Marks",
    "4A", "4B", "4 Total",
    "5A", "5B", "5 Total", "5 Best Marks",
    "6A", "6B", "6 Total",
    "7A", "7B", "7 Total", "7 Best Marks",
    "Part B Total", "Part A + B Total",
]


def orient_and_crop(raw):
    try:
        img = Image.open(io.BytesIO(raw))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception:
        return None, "invalid_image"

    w, h = img.size
    if max(w, h) > 1800:
        scale = 1800 / max(w, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue(), "paper_detected"


def image_hash(image_bytes):
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("L").resize((32, 32), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)
        mean = float(np.mean(arr))
        bits = (arr > mean).flatten()[:64]
        value = 0
        for bit in bits:
            value = (value << 1) | int(bit)
        return f"{value:016x}"
    except Exception:
        return hashlib.sha256(image_bytes).hexdigest()


@lru_cache(maxsize=1)
def _get_ocr():
    try:
        from rapidocr_onnxruntime import RapidOCR
        return RapidOCR(text_score=0.15, box_thresh=0.2, unclip_ratio=2.0)
    except Exception:
        return None


def _run_ocr(image_np):
    ocr = _get_ocr()
    if ocr is None:
        return []
    result, _ = ocr(image_np)
    if not result:
        return []

    tokens = []
    for box, text, score in result:
        txt = str(text).strip()
        if not txt:
            continue
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x1, x2 = float(min(xs)), float(max(xs))
        y1, y2 = float(min(ys)), float(max(ys))
        tokens.append({
            "text": txt,
            "x": (x1 + x2) / 2.0,
            "y": (y1 + y2) / 2.0,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "w": max(1.0, x2 - x1),
            "h": max(1.0, y2 - y1),
            "conf": float(score) if score is not None else 0.9,
        })
    tokens.sort(key=lambda t: (round(t["y"] / 15), t["x"]))
    return tokens


def _orientation_score(tokens):
    """Score how upright the sheet is: horizontal anchors + PART A above PART B above INSTRUCTIONS."""
    pa = next((t for t in tokens if re.search(r"PART\s*[-–]?\s*A\b", t["text"], re.I) and t["w"] > t["h"]), None)
    pb = next((t for t in tokens if re.search(r"PART\s*[-–]?\s*B\b", t["text"], re.I) and t["w"] > t["h"]), None)
    inst = next((t for t in tokens if re.search(r"INSTRUCTIONS", t["text"], re.I) and t["w"] > t["h"]), None)
    horiz_count = sum(1 for t in tokens if t["w"] > t["h"] * 1.1 and len(t["text"]) >= 4)
    score = horiz_count
    if pa and pb and pa["y"] < pb["y"]:
        score += 50
    if pb and inst and pb["y"] < inst["y"]:
        score += 50
    if pa and inst and pa["y"] < inst["y"]:
        score += 30
    return score


def _auto_orient_np(image_np):
    """Try all 4 orientations (0, 90 CW, 90 CCW, 180) and pick the upright one."""
    best_img = image_np
    best_tokens = _run_ocr(image_np)
    best_score = _orientation_score(best_tokens)
    if best_score >= 100:
        return best_img, best_tokens

    for rot in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180):
        rotated = cv2.rotate(image_np, rot)
        rtokens = _run_ocr(rotated)
        sc = _orientation_score(rtokens)
        if sc > best_score:
            best_score = sc
            best_img = rotated
            best_tokens = rtokens
            if best_score >= 100:
                break
    return best_img, best_tokens


def _parse_mark(text):
    t = text.strip().upper().replace("O", "0").replace("I", "1").replace("L", "1").replace("S", "5").replace("G", "6")
    if re.search(r"[A-Z]", t):
        return None
    m = re.fullmatch(r"(\d{1,3}(?:\.\d{1,2})?)", t)
    if not m:
        return None
    val = float(m.group(1))
    return val if 0.0 <= val <= 100.0 else None


def _field_sort_key(name):
    m = re.match(r"^(\d+)([A-Z])$", name)
    if m:
        return (0, int(m.group(1)), m.group(2), "")
    m = re.match(r"^(\d+)\s+Total$", name)
    if m:
        return (0, int(m.group(1)), "Y", name)
    m = re.match(r"^(\d+)\s+Best\s+Marks$", name)
    if m:
        return (0, int(m.group(1)), "Z", name)
    m = re.match(r"^Q(\d+)$", name)
    if m:
        return (0, int(m.group(1)), " ", name)
    if name == "Part A Total":
        return (0, 1, "ZZ", name)
    if name == "Part B Total":
        return (1, 0, "A", name)
    if name in ("Part A + B Total", "Total"):
        return (2, 0, "Z", name)
    return (1, 50, name, name)


def sort_fields(fields):
    return sorted(set(fields), key=_field_sort_key)


def compute_totals(values):
    """Apply exact total rule: Part A = sum(1A..1E); Part B = sum(Part B marks)/2; Total = Part A + Part B (0 if empty)."""
    def num(k):
        v = values.get(k)
        try:
            return float(v) if v not in (None, "", " ") else 0.0
        except (TypeError, ValueError):
            return 0.0

    part_a_keys = ["1A", "1B", "1C", "1D", "1E"]
    part_a = sum(num(k) for k in part_a_keys)

    part_b_sub_keys = ["2A", "2B", "3A", "3B", "4A", "4B", "5A", "5B", "6A", "6B", "7A", "7B"]
    part_b_raw = sum(num(k) for k in part_b_sub_keys)
    part_b = round(part_b_raw / 2.0, 2)
    grand_total = round(part_a + part_b, 2)

    out = dict(values)
    out["Part A Total"] = round(part_a, 2)
    out["Part B Total"] = part_b
    out["Part A + B Total"] = grand_total
    return out


def _clean_cell_norm(crop):
    ch = np.minimum(crop[:, :, 1], crop[:, :, 2])
    p2, p90 = np.percentile(ch, (2, 90))
    if p90 - p2 < 22:
        return None
    norm = np.clip((ch.astype(np.float32) - p2) * (255.0 / max(1.0, p90 - p2)), 0, 255).astype(np.uint8)
    dark = norm < 145
    norm[:, dark.mean(axis=0) > 0.65] = 255
    norm[dark.mean(axis=1) > 0.65, :] = 255
    return norm


def _read_cell_ink(ocr, image_np, x1, y1, x2, y2, tokens):
    """Return (value, confidence, uncertain_flag)."""
    h, w = image_np.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    if x2 - x1 < 12 or y2 - y1 < 10:
        return None, 0.0, False

    for tok in tokens:
        if x1 <= tok["x"] <= x2 and y1 <= tok["y"] <= y2:
            val = _parse_mark(tok["text"])
            if val is not None and tok["conf"] >= 0.45:
                return val, tok["conf"], False

    inset_x = max(4, int((x2 - x1) * 0.08))
    inset_y = max(4, int((y2 - y1) * 0.10))
    crop = image_np[y1 + inset_y:y2 - inset_y, x1 + inset_x:x2 - inset_x]
    if crop.size == 0:
        return None, 0.0, False

    norm = _clean_cell_norm(crop)
    if norm is None:
        return None, 0.0, False

    ys, xs = np.where(norm < 145)
    if len(xs) < 12:
        return None, 0.0, False

    ty1, ty2 = max(0, int(ys.min()) - 4), min(norm.shape[0], int(ys.max()) + 5)
    tx1, tx2 = max(0, int(xs.min()) - 6), min(norm.shape[1], int(xs.max()) + 7)
    tight = norm[ty1:ty2, tx1:tx2]
    if tight.shape[0] < 6 or tight.shape[1] < 4:
        return None, 0.0, False

    scale = 40.0 / max(1, tight.shape[0])
    resized = cv2.resize(tight, (max(24, int(tight.shape[1] * scale)), 40), interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB), 4, 4, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))

    res_det, _ = ocr(padded)
    if res_det:
        for _, txt, sc in res_det:
            val = _parse_mark(str(txt))
            if val is not None:
                conf = float(sc)
                return val, conf, (conf < 0.45)

    res_rec, _ = ocr.text_recognizer([padded])
    if res_rec:
        txt, sc = res_rec[0]
        val = _parse_mark(str(txt))
        conf = float(sc)
        if val is not None:
            return val, conf, (conf < 0.45)

    # Ink was present in the cell, but handwriting could not be understood
    return None, 0.0, True


def _extract_part_ab_grid(image_np, tokens):
    h, w = image_np.shape[:2]
    ocr = _get_ocr()

    part_a_tok = next((t for t in tokens if re.search(r"PART\s*[-–]?\s*A\b", t["text"], re.I)), None)
    part_b_tok = next((t for t in tokens if re.search(r"PART\s*[-–]?\s*B\b", t["text"], re.I)), None)
    if not (part_a_tok and part_b_tok):
        return None

    values = {}
    confidence = {}
    bboxes = {}
    flagged = []

    pa_y = part_a_tok["y"]
    pb_y = part_b_tok["y"]
    pa_header_tokens = [t for t in tokens if pa_y < t["y"] < pa_y + (pb_y - pa_y) * 0.45]
    pa_qno = next((t for t in pa_header_tokens if re.search(r"Q\.?No", t["text"], re.I)), None)
    qno_x = pa_qno["x"] if pa_qno else w * 0.06
    row1_tok = next((t for t in tokens if pa_y < t["y"] < pb_y and abs(t["x"] - qno_x) < w * 0.05 and t["text"].strip() == "1"), None)

    if row1_tok:
        r1_y1 = row1_tok["y"] - (pb_y - row1_tok["y"]) * 0.45
        r1_y2 = min(pb_y - 8, row1_tok["y"] + (pb_y - row1_tok["y"]) * 0.55)
        tot_a_tok = next((t for t in pa_header_tokens if re.search(r"Total", t["text"], re.I)), None)
        left_start = (pa_qno["x2"] if pa_qno else w * 0.10) + w * 0.01
        tot_x1 = (tot_a_tok["x1"] - w * 0.03) if tot_a_tok else w * 0.72
        sub_w = (tot_x1 - left_start) / 5.0
        for idx, sub in enumerate(["1A", "1B", "1C", "1D", "1E"]):
            cx1, cx2 = left_start + idx * sub_w, left_start + (idx + 1) * sub_w
            val, conf, uncertain = _read_cell_ink(ocr, image_np, cx1, r1_y1, cx2, r1_y2, tokens)
            values[sub] = val
            confidence[sub] = round(conf, 3)
            if uncertain:
                flagged.append(sub)
            bboxes[sub] = {"x": int(cx1), "y": int(r1_y1), "width": int(cx2 - cx1), "height": int(r1_y2 - r1_y1)}

    tot_b_lbl = next((t for t in tokens if re.search(r"TOTAL\s*MARKS\s*\(?\s*Part\s*[-–]?\s*B", t["text"], re.I)), None)
    pb_bottom = tot_b_lbl["y1"] if tot_b_lbl else h * 0.60

    pb_qnos = sorted([t for t in tokens if pb_y < t["y"] < pb_y + h * 0.08 and re.search(r"Q\.?No", t["text"], re.I)], key=lambda t: t["x"])
    mid_x = pb_qnos[1]["x1"] - w * 0.02 if len(pb_qnos) >= 2 else w * 0.42
    left_q_x = pb_qnos[0]["x"] if len(pb_qnos) >= 1 else w * 0.05
    right_q_x = pb_qnos[1]["x"] if len(pb_qnos) >= 2 else w * 0.46

    def find_row_toks(qx, nums):
        found = {}
        for t in tokens:
            if pb_y < t["y"] < pb_bottom and abs(t["x"] - qx) < w * 0.045:
                txt = t["text"].strip()
                if txt in nums:
                    found[txt] = t
        return found

    left_rows = find_row_toks(left_q_x, {"2", "4", "6"})
    right_rows = find_row_toks(right_q_x, {"3", "5", "7"})
    row_ys = sorted([t["y"] for t in list(left_rows.values()) + list(right_rows.values())])
    row_h = (row_ys[-1] - row_ys[0]) / 2.0 if len(row_ys) >= 2 else h * 0.055

    lx_start = (pb_qnos[0]["x2"] if pb_qnos else w * 0.09) + w * 0.005
    l_col_w = (mid_x - lx_start) / 3.0
    for qnum in ("2", "4", "6"):
        rtok = left_rows.get(qnum)
        if not rtok:
            continue
        ry1, ry2 = rtok["y"] - row_h * 0.48, rtok["y"] + row_h * 0.48
        for idx, cname in enumerate(["a", "b", "Total"]):
            fname = f"{qnum}{cname.upper()}" if cname in ("a", "b") else f"{qnum} Total"
            cx1, cx2 = lx_start + idx * l_col_w, lx_start + (idx + 1) * l_col_w
            val, conf, uncertain = _read_cell_ink(ocr, image_np, cx1, ry1, cx2, ry2, tokens)
            values[fname] = val
            confidence[fname] = round(conf, 3)
            if uncertain and cname in ("a", "b"):
                flagged.append(fname)

    rx_start = (pb_qnos[1]["x2"] if len(pb_qnos) >= 2 else w * 0.50) + w * 0.005
    best_tok = next((t for t in tokens if pb_y < t["y"] < pb_y + h * 0.08 and re.search(r"Best", t["text"], re.I)), None)
    rx_end = min(w * 0.96, (best_tok["x2"] + w * 0.03) if best_tok else w * 0.94)
    r_col_w = (rx_end - rx_start) / 4.0
    for qnum in ("3", "5", "7"):
        rtok = right_rows.get(qnum)
        if not rtok:
            continue
        ry1, ry2 = rtok["y"] - row_h * 0.48, rtok["y"] + row_h * 0.48
        for idx, cname in enumerate(["a", "b", "Total", "Best"]):
            if cname in ("a", "b"):
                fname = f"{qnum}{cname.upper()}"
            elif cname == "Total":
                fname = f"{qnum} Total"
            else:
                fname = f"{qnum} Best Marks"
            cx1, cx2 = rx_start + idx * r_col_w, rx_start + (idx + 1) * r_col_w
            val, conf, uncertain = _read_cell_ink(ocr, image_np, cx1, ry1, cx2, ry2, tokens)
            values[fname] = val
            confidence[fname] = round(conf, 3)
            if uncertain and cname in ("a", "b"):
                flagged.append(fname)

    values = compute_totals(values)
    return values, confidence, bboxes, flagged


def _extract_roll(image_np, tokens, img_w, img_h):
    ocr = _get_ocr()
    roll_label_re = re.compile(r"(?:regd?\.?\s*no|roll\s*(?:no|number)?|usn|hall\s*ticket)", re.IGNORECASE)
    sig_re = re.compile(r"signature|invigilator|valutor|date|semester|mid\s*no", re.IGNORECASE)

    for idx, tok in enumerate(tokens):
        if roll_label_re.search(tok["text"]):
            after = re.split(r"[:#\-]\s*", tok["text"], maxsplit=1)
            if len(after) == 2:
                cand = re.sub(r"[^A-Z0-9/-]", "", after[1].upper()).strip("/-")
                if len(cand) >= 4 and any(c.isdigit() for c in cand):
                    return cand, tok["conf"]

            # Crop the boxed Regd/Roll strip on the SAME row to the right of the label
            rx1 = int(min(img_w - 10, tok["x2"] + 4))
            rx2 = int(img_w * 0.96)
            ry1 = int(max(0, tok["y1"] - tok["h"] * 0.7))
            ry2 = int(min(img_h, tok["y2"] + tok["h"] * 0.7))
            if rx2 - rx1 > 40 and ry2 - ry1 > 12:
                crop = image_np[ry1:ry2, rx1:rx2]
                norm = _clean_cell_norm(crop)
                if norm is not None:
                    padded = cv2.copyMakeBorder(cv2.cvtColor(norm, cv2.COLOR_GRAY2RGB), 10, 10, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                    res, _ = ocr(padded)
                    if res:
                        # Prefer a single roll-like token (e.g. 26JR5A0501) rather than concatenating unrelated labels
                        cands = [re.sub(r"[^A-Z0-9]", "", str(r[1]).upper()) for r in res]
                        roll_toks = [c for c in cands if len(c) >= 4 and any(ch.isdigit() for ch in c) and not re.match(r"^(MID|SEM|DATE)", c)]
                        if roll_toks:
                            best_roll = max(roll_toks, key=len)
                            return best_roll, float(res[0][2])

            best = None
            best_dist = 1e9
            for j, cand_tok in enumerate(tokens):
                if j == idx or sig_re.search(cand_tok["text"]):
                    continue
                cand = re.sub(r"[^A-Z0-9/-]", "", cand_tok["text"].upper()).strip("/-")
                if len(cand) < 4 or not any(c.isdigit() for c in cand):
                    continue
                dx = cand_tok["x"] - tok["x"]
                dy = cand_tok["y"] - tok["y"]
                if abs(dy) <= max(tok["h"] * 1.8, img_h * 0.04) and 0 < dx <= img_w * 0.55:
                    dist = abs(dx) + abs(dy) * 2
                    if dist < best_dist:
                        best_dist = dist
                        best = (cand, cand_tok["conf"])
            if best:
                return best

    return None, 0.0


def extract_marksheet(image_bytes):
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image_np = np.asarray(img)
    except Exception:
        return {"roll_number": None, "values": {}, "confidence": {}, "flagged": [], "bboxes": {}, "fields": []}

    image_np, tokens = _auto_orient_np(image_np)
    h, w = image_np.shape[:2]

    roll, roll_conf = _extract_roll(image_np, tokens, w, h)

    grid_res = _extract_part_ab_grid(image_np, tokens)
    if grid_res is not None:
        values, confidence, bboxes, flagged = grid_res
        return {
            "roll_number": roll,
            "roll_confidence": round(roll_conf, 3),
            "values": values,
            "confidence": confidence,
            "flagged": flagged,
            "bboxes": bboxes,
            "fields": sort_fields(values.keys()),
        }

    values = compute_totals({})
    return {
        "roll_number": roll,
        "roll_confidence": round(roll_conf, 3),
        "values": values,
        "confidence": {},
        "flagged": [],
        "bboxes": {},
        "fields": sort_fields(values.keys()),
    }
