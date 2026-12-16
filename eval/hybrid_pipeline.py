"""Python mirror of the Android hybrid router, image quality gate, and OCR fast paths."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re

import cv2
import numpy as np


class Route(str, Enum):
    ROUTE_A_REGEX = "route_a_ocr_fast"
    ROUTE_B_OCR_TEXT = "route_b_ocr_text_only"
    ROUTE_C_VISION = "route_c_vision"
    REFUSED_QUALITY = "refused_low_quality"


EXP_PREFIX_RE = re.compile(
    r"(?is)(?:exp(?:iry|\.?|\s*date)?|use\s*by|best\s*before|bb|valid\s*(?:till|upto|up\s*to))"
    r"[\s:.\-\n]{0,16}"
    r"([0-9]{1,2}[ \t/.\-]+[0-9]{2,4}(?:[ \t/.\-]+[0-9]{2,4})?|"
    r"[0-9]{4}[ \t/.\-]+[0-9]{1,2}(?:[ \t/.\-]+[0-9]{1,2})?|"
    r"(?:[0-9]{1,2}[ \t\-]+)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|0ec|oec)[a-z]*[ \t/.\-,]*[0-9]{2,4})"
)

PRICE_RE = re.compile(r"(?i)(?:mrp|rs\.?|inr|₹|\$|€|£)\s*[0-9]+(?:[.,][0-9]{1,2})?")
TAG_SERIAL_RE = re.compile(r"\b(?:[A-Z]{1,4}-?)?[0-9]{3,}[A-Z0-9\-]*\b")
CHOICE_Q_RE = re.compile(r"(?i)\bis\s+(?:this|it)\s+(?:a\s+|an\s+)?([a-z]{3,20})\s+or\s+(?:a\s+|an\s+)?([a-z]{3,20})\b")
EXP_LABEL_RE = re.compile(r"(?i)\b(?:exp(?:iry|\.?|\s*date)?|use\s*by|best\s*before|bb|valid\s*(?:till|upto|up\s*to))\b")
MFG_LABEL_RE = re.compile(r"(?i)\b(?:mfg|mfd|mfg\.?\s*date|manufactur(?:ed|ing)|pkd|packed)\b")
DATE_TOKEN_RE = re.compile(
    r"(?i)\b([0-9]{1,2}[ \t/.\-]+[0-9]{2,4}(?:[ \t/.\-]+[0-9]{2,4})?|"
    r"[0-9]{4}[ \t/.\-]+[0-9]{1,2}(?:[ \t/.\-]+[0-9]{1,2})?|"
    r"(?:[0-9]{1,2}[ \t\-]+)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|0ec|oec)[a-z]*[ \t/.\-,]*[0-9]{2,4})\b"
)

TEXT_KEYWORDS = (
    "read", "expiry", "expiration", "expire", "best before", "date",
    "ingredient", "allergen", "allergy", "price", "cost", "mrp",
    "label", "medicine", "meds", "dosage", "dose", "written", "text", "say",
    "says", "sign", "number", "title", "book", "menu", "receipt", "screen",
    "serial", "model", "tag", "mail", "letter", "error", "message",
    "shampoo", "conditioner", "product", "brand", "bottle", "box", "can", "packet",
)

NAV_KEYWORDS = (
    "clear", "ahead", "crosswalk", "obstacle", "path", "walk",
    "safe", "stairs", "step", "curb", "traffic", "car", "hazard",
    "block", "trip", "color", "wearing", "describe", "going on",
    "left", "right", "which one",
)


@dataclass(frozen=True)
class ImageQuality:
    blur_score: float
    mean_luma: float
    luma_std: float
    is_usable: bool
    reason: str = ""


def check_image_quality(
    image_bgr: np.ndarray,
    blur_threshold: float = 30.0,
) -> ImageQuality:
    """Fast (<2 ms) quality gate catching dark, blank/covered, or blurry frames."""
    small = cv2.resize(image_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_luma = float(np.mean(gray))
    luma_std = float(np.std(gray))

    if mean_luma < 20.0:
        return ImageQuality(blur, mean_luma, luma_std, False, "too dark")
    if mean_luma > 246.0:
        return ImageQuality(blur, mean_luma, luma_std, False, "overexposed or blank")
    if luma_std < 11.0:
        return ImageQuality(blur, mean_luma, luma_std, False, "blank or covered lens")
    if blur_threshold > 0.0 and blur < blur_threshold:
        return ImageQuality(blur, mean_luma, luma_std, False, "too blurry")
    return ImageQuality(blur, mean_luma, luma_std, True, "ok")


def compute_blur_score(image_bgr: np.ndarray) -> float:
    """Return Laplacian variance sharpness score (lower = blurrier)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def is_text_intent(question: str) -> bool:
    q = question.lower()
    t_hits = sum(1 for kw in TEXT_KEYWORDS if kw in q)
    n_hits = sum(1 for kw in NAV_KEYWORDS if kw in q)
    return t_hits > n_hits or (t_hits > 0 and n_hits == 0)


def is_expiry_question(question: str) -> bool:
    q = question.lower()
    return any(k in q for k in ("expir", "best before", "use by", "valid till", "date"))


def is_price_question(question: str) -> bool:
    q = question.lower()
    return any(k in q for k in ("price", "cost", "mrp", "how much"))


def is_complex_reasoning_question(question: str) -> bool:
    q = question.lower()
    return any(
        k in q
        for k in (
            "allergen", "allergy", "ingredient", "safe", "vegan", "gluten",
            "dosage", "dose", "how many", "summarize", "explain", "meaning",
            "warning", "side effect", "who is", "where is it from", "error",
        )
    )


@dataclass(frozen=True)
class SpatialDates:
    exp_date: str | None
    mfg_date: str | None
    all_dates: list[str]


def _extract_year(raw: str) -> int | None:
    m4 = re.search(r"\b(20[1-4][0-9])\b", raw)
    if m4:
        return int(m4.group(1))
    m2 = re.search(r"(?:^|[/.\-\s])([1-4][0-9])$", raw.strip())
    if m2:
        return 2000 + int(m2.group(1))
    return None


def _normalize_dot_matrix_date(raw: str) -> str:
    cleaned = re.sub(r"(?i)\b[0o]ec\b", "DEC", raw)
    cleaned = re.sub(r"\s*,\s*", ".", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_year_month_key(raw: str) -> int | None:
    yr = _extract_year(raw)
    if yr is None:
        return None
    months = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
    }
    low = raw.lower()
    m_name = next((v for k, v in months.items() if k in low), None)
    if m_name is None:
        m_num = re.search(r"\b(0?[1-9]|1[0-2])\b", low)
        m_name = int(m_num.group(1)) if m_num else 0
    return yr * 100 + m_name


def pair_spatial_dates(boxes: list[tuple[float, float, float, str]]) -> SpatialDates:
    """Pair unaligned EXP and MFG labels to row-aligned date boxes.

    boxes: list of (cx, cy, height, text)
    """
    exp_labels = sorted([(cx, cy, h, t) for cx, cy, h, t in boxes if EXP_LABEL_RE.search(t)], key=lambda x: x[1])
    mfg_labels = sorted([(cx, cy, h, t) for cx, cy, h, t in boxes if MFG_LABEL_RE.search(t)], key=lambda x: x[1])
    date_cands: list[tuple[float, float, float, str]] = []
    for cx, cy, h, t in sorted(boxes, key=lambda x: x[1]):
        for m in DATE_TOKEN_RE.finditer(t):
            cand = _normalize_dot_matrix_date(m.group(1))
            yr = _extract_year(cand)
            if (yr is not None and 2015 <= yr <= 2045) or re.search(
                r"(?i)(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)", cand
            ):
                date_cands.append((cx, cy, h, cand))

    def row_aligned(labels):
        best_score = float("inf")
        best_val = None
        for lx, ly, lh, _ in labels:
            max_dy = max(12.0, lh) * 4.5
            for dx_x, dy_y, _dh, dstr in date_cands:
                dx = dx_x - lx
                abs_dy = abs(dy_y - ly)
                if abs_dy > max_dy:
                    continue
                bonus = 0.5 if (dx >= -lh and abs_dy <= lh * 1.4) else 1.2
                score = (abs_dy * 3.0 + abs(dx) * 0.2) * bonus
                if score < best_score:
                    best_score = score
                    best_val = dstr
        return best_val

    mfg_date = None
    exp_date = None

    # Strategy 1: Row-order 1-to-1 matching for two-column labels (e.g. Mfg. Date above Exp. Date)
    ordered = sorted([("MFG", x) for x in mfg_labels] + [("EXP", x) for x in exp_labels], key=lambda p: p[1][1])
    if len(ordered) >= 2 and len(date_cands) >= len(ordered):
        top_y = ordered[0][1][1]
        bot_y = ordered[-1][1][1]
        aligned = [c for c in date_cands if (top_y - c[2] * 2.0) <= c[1] <= (bot_y + c[2] * 2.0)]
        if len(aligned) == len(ordered):
            for idx, (kind, _) in enumerate(ordered):
                if kind == "MFG" and mfg_date is None:
                    mfg_date = aligned[idx][3]
                elif kind == "EXP" and exp_date is None:
                    exp_date = aligned[idx][3]

    # Strategy 2: Row-weighted proximity
    if mfg_date is None and mfg_labels and date_cands:
        mfg_date = row_aligned(mfg_labels)
    if exp_date is None and exp_labels and date_cands:
        exp_date = row_aligned(exp_labels)
    if exp_date is None:
        full_joined = "\n".join(t for _, _, _, t in boxes)
        inline_m = EXP_PREFIX_RE.search(full_joined)
        if inline_m:
            exp_date = _normalize_dot_matrix_date(inline_m.group(1))

    unique_dates = list(dict.fromkeys(d for _, _, _, d in date_cands))
    if (exp_date is None or mfg_date is None or exp_date == mfg_date) and len(unique_dates) >= 2:
        with_keys = sorted(
            [(k, d) for d in unique_dates if (k := _extract_year_month_key(d)) is not None],
            key=lambda x: x[0],
        )
        if len(with_keys) >= 2 and with_keys[0][0] < with_keys[-1][0]:
            mfg_date = with_keys[0][1]
            exp_date = with_keys[-1][1]

    return SpatialDates(exp_date=exp_date, mfg_date=mfg_date, all_dates=unique_dates)


@dataclass(frozen=True)
class OcrExtraction:
    full_text: str
    top_headline: str
    mean_confidence: float
    spatial_dates: SpatialDates = SpatialDates(None, None, [])

    @property
    def has_usable_text(self) -> bool:
        alpha_words = re.findall(r"[A-Za-z]{2,}", self.full_text)
        digits = sum(ch.isdigit() for ch in self.full_text)
        return (len(alpha_words) >= 1 or digits >= 3) and self.mean_confidence >= 0.60


def try_regex_fast_path(
    ocr: OcrExtraction | str,
    question: str,
) -> str | None:
    """High-precision zero-LLM OCR solver for deterministic patterns only."""
    if isinstance(ocr, str):
        ocr_text = ocr
        conf = 0.9
        exp_date = None
    else:
        ocr_text = ocr.full_text
        conf = ocr.mean_confidence
        exp_date = ocr.spatial_dates.exp_date

    if not ocr_text.strip() or conf < 0.65:
        return None

    q_lower = question.lower()

    if is_expiry_question(question):
        if exp_date:
            return exp_date
        m = EXP_PREFIX_RE.search(ocr_text)
        if m:
            return re.sub(r"\s+", " ", m.group(1)).strip()
        return None

    if is_price_question(question):
        m = PRICE_RE.search(ocr_text)
        if m:
            return m.group(0).strip()
        return None

    # Direct A-or-B product disambiguation (e.g. "Is this shampoo or conditioner?")
    choice_m = CHOICE_Q_RE.search(q_lower)
    if choice_m:
        opt_a, opt_b = choice_m.group(1), choice_m.group(2)
        text_lower = ocr_text.lower()
        has_a, has_b = opt_a in text_lower, opt_b in text_lower
        if has_a and not has_b:
            return opt_a
        if has_b and not has_a:
            return opt_b

    return None


@dataclass(frozen=True)
class EvalPrediction:
    answer: str
    route: Route
    latency_ms: float
    blur_score: float
    refused: bool


def is_refusal_answer(answer: str) -> bool:
    """Check whether a response explicitly refuses due to blur/unreadable/uncertain input."""
    a = answer.lower()
    markers = (
        "unanswerable", "unreadable", "too blurry", "blurry", "cannot read",
        "can't read", "cannot see", "can't see", "not visible", "unclear",
        "unable to read", "unable to tell", "not clear", "cannot determine",
        "too dark", "blank or covered",
    )
    return any(m in a for m in markers)


class OptionalOcrEngine:
    """Uses rapidocr-onnxruntime (or pytesseract) on a <=1024px image for fast CPU OCR."""

    def __init__(self, max_side: int = 1024, min_conf: float = 0.55) -> None:
        self.max_side = max_side
        self.min_conf = min_conf
        self._rapid = None
        self._tesseract = None
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._rapid = RapidOCR()
        except ImportError:
            try:
                import pytesseract

                self._tesseract = pytesseract
            except ImportError:
                pass

    def _downscale(self, image_bgr: np.ndarray) -> np.ndarray:
        h, w = image_bgr.shape[:2]
        longest = max(h, w)
        if longest <= self.max_side:
            return image_bgr
        scale = self.max_side / float(longest)
        return cv2.resize(
            image_bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    def extract(self, image_bgr: np.ndarray, enhance_small: bool = False) -> OcrExtraction:
        img = self._downscale(image_bgr)
        if self._rapid is not None:
            res, _ = self._rapid(img)
            kept: list[tuple[float, float, float, float, str, float]] = []
            if res:
                for item in res:
                    if len(item) < 3:
                        continue
                    box, text, conf = item[0], str(item[1]).strip(), float(item[2])
                    if not text or conf < self.min_conf:
                        continue
                    xs = [float(p[0]) for p in box]
                    ys = [float(p[1]) for p in box]
                    cx = (min(xs) + max(xs)) / 2.0
                    cy = (min(ys) + max(ys)) / 2.0
                    bh = max(8.0, max(ys) - min(ys))
                    area = max(1.0, (max(xs) - min(xs)) * bh)
                    kept.append((area, cx, cy, bh, text, conf))

            if enhance_small and (not kept or sum(len(k[4]) for k in kept) < 8):
                h, w = image_bgr.shape[:2]
                y0, y1 = int(h * 0.15), int(h * 0.85)
                x0, x1 = int(w * 0.15), int(w * 0.85)
                crop = image_bgr[y0:y1, x0:x1]
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
                up = cv2.resize(clahe, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                res2, _ = self._rapid(cv2.cvtColor(up, cv2.COLOR_GRAY2BGR))
                if res2:
                    for item in res2:
                        if len(item) < 3:
                            continue
                        box, text, conf = item[0], str(item[1]).strip(), float(item[2])
                        if not text or conf < self.min_conf:
                            continue
                        xs = [float(p[0]) for p in box]
                        ys = [float(p[1]) for p in box]
                        cx = (min(xs) + max(xs)) / 2.0
                        cy = (min(ys) + max(ys)) / 2.0
                        bh = max(8.0, max(ys) - min(ys))
                        area = max(1.0, (max(xs) - min(xs)) * bh)
                        kept.append((area, cx, cy, bh, text, conf))

            if not kept:
                return OcrExtraction("", "", 0.0)
            full_text = "\n".join(k[4] for k in kept)
            top_headline = max(kept, key=lambda x: x[0])[4]
            mean_conf = sum(k[5] for k in kept) / len(kept)
            spatial = pair_spatial_dates([(k[1], k[2], k[3], k[4]) for k in kept])
            return OcrExtraction(full_text, top_headline, mean_conf, spatial)

        if self._tesseract is not None:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            txt = self._tesseract.image_to_string(rgb).strip()
            headline = txt.splitlines()[0].strip() if txt else ""
            return OcrExtraction(txt, headline, 0.75 if txt else 0.0)

        return OcrExtraction("", "", 0.0)

    def recognize(self, image_bgr: np.ndarray) -> str:
        return self.extract(image_bgr).full_text
