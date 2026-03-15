# Receipt OCR + LLM-based extraction ─


from __future__ import annotations
import base64, json, re, os
from datetime import datetime
from pathlib import Path

try:
    import pytesseract
    from PIL import Image
    _TESS_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(_TESS_PATH):
        pytesseract.pytesseract.tesseract_cmd = _TESS_PATH
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False

# Google Gemini
try:
    from google import genai
    from google.genai import types as genai_types
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False


#  Gemini Vision (primary) 

_EXTRACT_PROMPT = (
    "You are a receipt parser. Look at this receipt image and extract a JSON "
    "object with these exact keys:\n"
    "  store_name  (string)\n"
    "  purchase_date  (string YYYY-MM-DD, or null)\n"
    "  currency  (string, e.g. USD/SGD/EUR — infer from symbols like $ € £)\n"
    "  items  (list of objects, each with: name, qty, unit_price, total — all numbers as floats)\n"
    "  total_amount  (float — the receipt grand total)\n\n"
    "Return ONLY valid JSON. No markdown fences, no explanation."
)

def _image_to_base64(path: str) -> tuple[str, str]:
    """Read image file, return (base64_data, mime_type)."""
    ext = Path(path).suffix.lower()
    mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".png": "image/png", ".webp": "image/webp",
                ".gif": "image/gif", ".bmp": "image/bmp"}
    mime = mime_map.get(ext, "image/png")
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode(), mime


def extract_receipt_with_vision(image_path: str) -> dict:
    """Send the image directly to Gemini Vision and get structured JSON."""
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key or not HAS_GEMINI:
        raise RuntimeError("Gemini not available")

    b64, mime = _image_to_base64(image_path)
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
        contents=[
            genai_types.Content(role="user", parts=[
                genai_types.Part.from_text(text=_EXTRACT_PROMPT),
                genai_types.Part.from_bytes(data=base64.b64decode(b64), mime_type=mime),
            ]),
        ],
    )
    text = (resp.text or "").strip()
    # strip markdown fences
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return json.loads(text)


# Tesseract fallback OCR 

def ocr_image(image_path: str) -> str:
    """Run Tesseract OCR on an image file and return raw text."""
    if not HAS_TESSERACT:
        raise RuntimeError("pytesseract / Pillow not installed")
    img = Image.open(image_path)
    return pytesseract.image_to_string(img)


def extract_receipt_with_llm(raw_text: str) -> dict:
    """Ask Gemini to parse raw OCR text into structured JSON."""
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key or not HAS_GEMINI:
        return _extract_receipt_heuristic(raw_text)

    client = genai.Client(api_key=api_key)
    prompt = (
        "You are a receipt parser. Given the raw OCR text of a food receipt, "
        "extract a JSON object with keys: store_name (str), purchase_date (YYYY-MM-DD or null), "
        "currency (str, default SGD), items (list of {name, qty, unit_price, total}), "
        "total_amount (float). Return ONLY valid JSON, nothing else.\n\n"
        f"Receipt text:\n{raw_text}"
    )
    resp = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
        contents=prompt,
    )
    text = (resp.text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return json.loads(text)


#  Regex / heuristic fallback 
_DATE_RE = re.compile(r"(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})")
_MONEY_RE = re.compile(r"\$?\s*(\d+\.\d{2})")


def _extract_receipt_heuristic(raw_text: str) -> dict:
    lines = raw_text.strip().splitlines()
    store_name = lines[0].strip() if lines else "Unknown"

    purchase_date = None
    for line in lines:
        m = _DATE_RE.search(line)
        if m:
            for fmt in ("%d/%m/%Y", "%m/%d/%Y", "%Y-%m-%d", "%d-%m-%Y"):
                try:
                    purchase_date = datetime.strptime(m.group(1), fmt).strftime("%Y-%m-%d")
                    break
                except Exception:
                    continue
            if purchase_date:
                break

    items = []
    total_amount = 0.0
    for line in lines:
        amounts = _MONEY_RE.findall(line)
        if amounts:
            name = _MONEY_RE.sub("", line).strip().strip("-").strip()
            price = float(amounts[-1])
            if name.lower().startswith("total") or name.lower().startswith("grand"):
                total_amount = price
            else:
                items.append({"name": name or "item", "qty": 1, "unit_price": price, "total": price})

    if total_amount == 0 and items:
        total_amount = sum(i["total"] for i in items)

    return {
        "store_name": store_name,
        "purchase_date": purchase_date,
        "currency": "SGD",
        "items": items,
        "total_amount": total_amount,
    }


#  Main entry point 

def process_receipt_image(image_path: str) -> dict:
    # Gemini Vision (send image directly) 
    try:
        structured = extract_receipt_with_vision(image_path)
        structured.setdefault("raw_text", "(extracted via Gemini Vision)")
        return structured
    except Exception as e:
        vision_err = str(e)

    # Tesseract OCR 
    raw_text = ""
    try:
        raw_text = ocr_image(image_path)
        structured = extract_receipt_with_llm(raw_text)
        structured["raw_text"] = raw_text
        return structured
    except Exception:
        pass

    # Tesseract OCR → regex heuristics 
    if raw_text:
        structured = _extract_receipt_heuristic(raw_text)
        structured["raw_text"] = raw_text
        return structured

    #  Nothing worked 
    raise RuntimeError(
        f"Could not process receipt. Gemini Vision error: {vision_err}. "
        "Tesseract not available. Install Tesseract or set GEMINI_API_KEY."
    )
