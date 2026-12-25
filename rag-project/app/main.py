import asyncio
import os
import time
from contextlib import asynccontextmanager
from typing import Annotated

import aiofiles
from aiofiles.os import remove
from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile, status
from loguru import logger
from pydantic import BaseModel

from .config import CHUNK_SIZE, COLLECTION, TOP_K, VECTOR_SIZE
from .dependencies import RAGContentDep
from .llm import PROMPT_VERSION, answer_question, model_name
from .rag.extractor import check_text_only, docx_text_extractor, pdf_text_extractor, text_file_extractor
from .rag.service import vector_service
from .rag.transform import get_embedder


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Nạp sẵn embedder khi khởi động để request đầu tiên không bị timeout
    await asyncio.to_thread(get_embedder)
    logger.info(f"Sẵn sàng. LLM = {model_name()} | prompt = {PROMPT_VERSION}")
    yield


app = FastAPI(title="GenAI Service - Hỏi đáp tài liệu tài chính (RAG)", lifespan=lifespan)

DEFAULT_CHUNK_SIZE = 1024 * 1024  # 1 MB (đọc file upload theo từng khối)
MAX_UPLOAD_SIZE = 20 * 1024 * 1024  # giới hạn 20 MB
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Trạng thái nạp tài liệu: {tên file: {"state": processing|done|error, "chunks": int, "detail": str, "warnings": list}}
INDEX_STATUS: dict[str, dict] = {}


async def save_file(file: UploadFile) -> str:
    filepath = os.path.join(UPLOAD_DIR, os.path.basename(file.filename))
    size = 0
    async with aiofiles.open(filepath, "wb") as f:
        while chunk := await file.read(DEFAULT_CHUNK_SIZE):
            size += len(chunk)
            if size > MAX_UPLOAD_SIZE:
                await f.close()
                await remove(filepath)
                raise HTTPException(
                    status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"File too large (max {MAX_UPLOAD_SIZE // 1024 // 1024} MB)",
                )
            await f.write(chunk)
    return filepath


# Tài liệu THUẦN VĂN BẢN (không bảng, hình, biểu đồ): Word (.docx), PDF có lớp text, .txt, .md
EXTRACTORS = {
    ".pdf": pdf_text_extractor,
    ".docx": docx_text_extractor,
    ".txt": text_file_extractor,
    ".md": text_file_extractor,
}
ALLOWED_EXTENSIONS = set(EXTRACTORS)


async def process_document(filepath: str, filename: str) -> None:
    """Đọc/trích text -> chunk -> embedding -> lưu Qdrant, đồng thời cập nhật trạng thái."""
    INDEX_STATUS[filename] = {"state": "processing", "chunks": 0, "detail": "Đang đọc văn bản và tạo embedding...", "warnings": []}
    try:
        ext = os.path.splitext(filename)[1].lower()
        chars = await asyncio.to_thread(EXTRACTORS[ext], filepath)
        if chars == 0:
            if ext == ".pdf":
                raise ValueError(
                    "PDF này không có lớp văn bản (là bản scan/ảnh chụp nên không đọc được chữ). "
                    "Hãy dùng PDF xuất trực tiếp từ Word/Google Docs (chọn được chữ bằng chuột), "
                    "hoặc chuyển nội dung sang file Word (.docx)."
                )
            raise ValueError("Tài liệu không có nội dung văn bản (file rỗng, hoặc chỉ chứa bảng/hình).")
        warnings = await asyncio.to_thread(check_text_only, filepath)
        count = await vector_service.store_file_content_in_db(
            filepath + ".txt", CHUNK_SIZE, COLLECTION, VECTOR_SIZE
        )
        INDEX_STATUS[filename] = {"state": "done", "chunks": count, "detail": f"Đã lưu {count} chunk.", "warnings": warnings}
    except Exception as e:
        logger.exception("process_document failed")
        INDEX_STATUS[filename] = {"state": "error", "chunks": 0, "detail": str(e), "warnings": []}


@app.post("/upload")
async def file_upload_controller(
    file: Annotated[UploadFile, "Text-only document to upload (.docx, .pdf, .txt, .md)"],
    bg_text_processor: BackgroundTasks,
):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            detail=f"Chỉ hỗ trợ file {', '.join(sorted(ALLOWED_EXTENSIONS))}, nhận được '{ext or file.filename}'",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    try:
        filepath = await save_file(file)
        name = os.path.basename(file.filename)
        INDEX_STATUS[name] = {"state": "processing", "chunks": 0, "detail": "Đang xếp hàng...", "warnings": []}
        bg_text_processor.add_task(process_document, filepath, name)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            detail=f"An error occurred while saving file - Error: {e}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
    return {"filename": file.filename, "message": "File uploaded successfully"}


@app.get("/status/{filename}")
async def index_status(filename: str) -> dict:
    return INDEX_STATUS.get(filename, {"state": "unknown", "chunks": 0, "detail": "Chưa upload file này.", "warnings": []})


@app.get("/info")
async def info() -> dict:
    return {"model": model_name(), "backend": "ollama", "top_k": TOP_K, "prompt": PROMPT_VERSION}


class TextRequest(BaseModel):
    prompt: str


@app.post("/generate/text")
async def serve_text_to_text_controller(body: TextRequest, rag_content: RAGContentDep) -> dict:
    if not rag_content["context"]:
        return {
            "response": "Không tìm thấy thông tin liên quan trong tài liệu đã upload.",
            "used_rag": False,
            "context": "",
            "sources": [],
            "model": model_name(),
            "seconds": 0.0,
        }
    t0 = time.perf_counter()
    try:
        answer = await answer_question(body.prompt, rag_content["context"])
    except Exception as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e))
    return {
        "response": answer,
        "used_rag": True,
        "context": rag_content["context"],
        "sources": rag_content["sources"],
        "model": model_name(),
        "seconds": round(time.perf_counter() - t0, 1),  # thời gian sinh câu trả lời của LLM
    }