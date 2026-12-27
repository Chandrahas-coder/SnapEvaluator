"""Conservative OCR and rubric scoring using pretrained TrOCR (not trained on reference sheets)."""
import os
import re
import threading
from difflib import SequenceMatcher
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

_MODEL_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _load_model():
    """Download/cache the published model on first use; never fine-tune on local scans."""
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    model_name = os.getenv("TROCR_MODEL", "microsoft/trocr-base-handwritten")
    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    model.eval()
    return processor, model


def _text_lines(image):
    """Find horizontal text bands and produce line crops suitable for TrOCR."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    row_ink = np.sum(ink > 0, axis=1)
    active = row_ink > max(2, int(gray.shape[1] * 0.008))
    spans, start = [], None
    for index, enabled in enumerate(active):
        if enabled and start is None:
            start = index
        elif not enabled and start is not None:
            if index - start >= 5:
                spans.append((max(0, start - 8), min(gray.shape[0], index + 8)))
            start = None
    if start is not None and gray.shape[0] - start >= 5:
        spans.append((max(0, start - 8), gray.shape[0]))
    merged = []
    for top, bottom in spans:
        if merged and top - merged[-1][1] < 10:
            merged[-1] = (merged[-1][0], bottom)
        else:
            merged.append((top, bottom))
    if not merged:
        merged = [(0, gray.shape[0])]
    lines = []
    for top, bottom in merged[:80]:
        crop = gray[top:bottom, :]
        cols = np.where(np.sum(ink[top:bottom, :] > 0, axis=0) > 0)[0]
        if len(cols):
            crop = crop[:, max(0, int(cols[0]) - 12):min(gray.shape[1], int(cols[-1]) + 13)]
        if crop.shape[0] > 8 and crop.shape[1] > 12:
            lines.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)))
    return lines


def _recognize(image_bytes):
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return [], []
    lines = _text_lines(image)
    processor, model = _load_model()
    texts, confidences = [], []
    with _MODEL_LOCK:
        for line in lines:
            try:
                pixel_values = processor(images=line, return_tensors="pt").pixel_values
                output = model.generate(pixel_values, max_new_tokens=96, output_scores=True, return_dict_in_generate=True)
                text = processor.batch_decode(output.sequences, skip_special_tokens=True)[0].strip()
                scores = output.scores
                confidence = 0.0
                if scores:
                    generated = output.sequences[0, -len(scores):]
                    probs = [float(score[0].softmax(-1)[int(token)]) for score, token in zip(scores, generated)]
                    confidence = sum(probs) / max(1, len(probs))
                if text:
                    texts.append(text)
                    confidences.append(confidence)
            except Exception:
                continue
    return texts, confidences


def _extract_roll(lines):
    joined = " | ".join(lines)
    patterns = [
        r"(?:roll\s*(?:no|number|#)?|registration\s*(?:no|number)?|student\s*id)\s*[:.#\-]?\s*([A-Z0-9][A-Z0-9\-/]{2,})",
        r"(?:रोल\s*(?:नं|नंबर)?|अनुक्रमांक)\s*[:.#\-]?\s*([A-Z0-9][A-Z0-9\-/]{2,})",
    ]
    for pattern in patterns:
        match = re.search(pattern, joined, re.IGNORECASE)
        if match:
            candidate = re.sub(r"[^A-Z0-9/-]", "", match.group(1).upper()).strip("/-")
            if candidate and any(ch.isdigit() for ch in candidate):
                return candidate
    return None


def _normalize(value):
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def evaluate(image_bytes, questions):
    """Return only text-supported answers/scores; uncertain extraction is reviewable."""
    lines, confidences = _recognize(image_bytes)
    threshold = float(os.getenv("ANSWER_CONFIDENCE_THRESHOLD", "0.35"))
    joined = "\n".join(lines)
    roll_number = _extract_roll(lines)
    answers, marks, flags = {}, {}, []
    assigned_lines = set()
    for question in questions:
        qid = str(question["id"])
        # Require an explicit question marker; do not infer answer-to-question order.
        marker = re.compile(rf"(?:^|\b)(?:q(?:uestion)?\s*)?{re.escape(qid)}\s*[).:#\-]", re.IGNORECASE)
        selected = None
        for idx, line in enumerate(lines):
            match = marker.search(line)
            if match:
                selected = (idx, line[match.end():].strip(" :-.") or (lines[idx + 1] if idx + 1 < len(lines) else ""))
                break
        if selected is None:
            answers[qid] = ""
            marks[qid] = 0.0
            flags.append(f"{qid}: answer not confidently identified")
            continue
        index, answer = selected
        assigned_lines.add(index)
        if not answer or confidences[index] < threshold:
            answers[qid] = answer
            marks[qid] = 0.0
            flags.append(f"{qid}: unclear handwriting")
            continue
        answers[qid] = answer
        key_tokens = set(_normalize(question.get("answer", "")).split())
        answer_tokens = set(_normalize(answer).split())
        if not key_tokens or not answer_tokens:
            marks[qid] = 0.0
            flags.append(f"{qid}: insufficient readable answer/key")
            continue
        # Similarity is a transparent baseline, not semantic understanding. Cap by rubric maximum.
        overlap = len(key_tokens & answer_tokens) / len(key_tokens)
        phrase_similarity = SequenceMatcher(None, _normalize(question.get("answer", "")), _normalize(answer)).ratio()
        score = max(overlap, phrase_similarity) * float(question["marks"])
        marks[qid] = round(min(float(question["marks"]), max(0.0, score)), 2)
        if confidences[index] < threshold + 0.15:
            flags.append(f"{qid}: low OCR confidence")
    if not roll_number:
        flags.append("Roll number not identified; enter it manually")
    return {
        "roll_number": roll_number,
        "extracted_text": joined[:6000],
        "answers": answers,
        "marks": marks,
        "flags": flags,
        "confidence": round(sum(confidences) / len(confidences), 3) if confidences else 0.0,
    }
