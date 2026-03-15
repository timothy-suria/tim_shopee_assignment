#  FastAPI application 
from __future__ import annotations
import json, os, shutil, uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from dotenv import load_dotenv

load_dotenv()

from models import Receipt, init_db, get_session, get_engine
from ocr import process_receipt_image, ocr_image, extract_receipt_with_llm
from embeddings import index_receipt
from ai_tools import ask

#  init
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

engine = init_db()

app = FastAPI(title="Food Receipt AI", version="1.0.0")
templates = Jinja2Templates(directory="templates")
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")


# Pages 

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    session = get_session(engine)
    receipts = session.query(Receipt).order_by(Receipt.created_at.desc()).limit(20).all()
    session.close()
    return templates.TemplateResponse("index.html", {"request": request, "receipts": receipts})


#  Upload + OCR + Extract 

@app.post("/upload", response_class=HTMLResponse)
async def upload_receipt(request: Request, file: UploadFile = File(...)):
    # save file
    ext = Path(file.filename or "img.png").suffix
    fname = f"{uuid.uuid4().hex}{ext}"
    dest = UPLOAD_DIR / fname
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # OCR + extraction
    try:
        result = process_receipt_image(str(dest))
    except Exception as e:
        import traceback
        traceback.print_exc()
        # Show the error to the user so it's not a mystery
        receipts = get_session(engine).query(Receipt).order_by(Receipt.created_at.desc()).limit(20).all()
        return templates.TemplateResponse("index.html", {
            "request": request,
            "receipts": receipts,
            "flash": f" Extraction failed: {e}",
        })

    # persist
    session = get_session(engine)
    receipt = Receipt(
        store_name=result.get("store_name"),
        purchase_date=(
            datetime.strptime(result["purchase_date"], "%Y-%m-%d").date()
            if result.get("purchase_date")
            else None
        ),
        total_amount=result.get("total_amount", 0),
        currency=result.get("currency", "SGD"),
        raw_text=result.get("raw_text", ""),
        items_json=json.dumps(result.get("items", [])),
        image_path=str(dest),
    )
    session.add(receipt)
    session.commit()
    receipt_id = receipt.id
    session.refresh(receipt)

    # index in vector store 
    text_for_embed = (
        f"Store: {receipt.store_name}. Date: {receipt.purchase_date}. "
        f"Items: {', '.join(i.get('name','') for i in result.get('items',[]))}. "
        f"Total: {receipt.total_amount}"
    )
    index_receipt(receipt_id, text_for_embed, {
        "store": receipt.store_name,
        "date": str(receipt.purchase_date),
        "total": receipt.total_amount,
    })

    session.close()

    # redirect back
    receipts = get_session(engine).query(Receipt).order_by(Receipt.created_at.desc()).limit(20).all()
    return templates.TemplateResponse("index.html", {
        "request": request,
        "receipts": receipts,
        "flash": f"Receipt #{receipt_id} uploaded & processed ✓",
        "last_result": result,
    })


#  AI Chat endpoint 

@app.post("/chat")
async def chat(request: Request):
    body = await request.json()
    question = body.get("question", "")
    if not question:
        return JSONResponse({"answer": "Please ask a question."})
    try:
        answer = ask(question)
        return JSONResponse({"answer": answer})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse({"answer": f" Error: {e}"}, status_code=200)


#  Health check 

@app.get("/health")
async def health():
    return {"status": "ok"}
