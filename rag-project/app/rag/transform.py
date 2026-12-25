import asyncio
from typing import AsyncGenerator

import aiofiles

from ..config import CHUNK_OVERLAP, CHUNK_SIZE, EMBED_MODEL
from .chunking import clean, split_text

_tokenizer = None
_model = None


def get_embedder():
    global _tokenizer, _model
    if _model is None:
        from transformers import AutoModel, AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
        _model = AutoModel.from_pretrained(EMBED_MODEL).eval()
    return _tokenizer, _model


async def load(filepath: str, chunk_size: int = CHUNK_SIZE) -> AsyncGenerator[tuple[str, int, str], None]:
    """Loader: đọc file text, làm sạch rồi cắt chunk. Trả về (đơn vị, số thứ tự, chunk).
    - Text trích từ PDF (có ký tự ngắt trang \\f): đơn vị "trang", số = số trang.
    - Văn bản thuần (.txt, .md): đơn vị "đoạn", số = thứ tự chunk trong tài liệu."""
    async with aiofiles.open(filepath, "r", encoding="utf-8") as f:
        text = await f.read()
    if "\f" in text:
        for page_no, page_text in enumerate(text.split("\f"), start=1):
            for chunk in split_text(clean(page_text), chunk_size, CHUNK_OVERLAP):
                yield "trang", page_no, chunk
    else:
        for n, chunk in enumerate(split_text(clean(text), chunk_size, CHUNK_OVERLAP), start=1):
            yield "đoạn", n, chunk


class Embedder:
    """Embedder: BAAI/bge-m3 (đa ngôn ngữ) -> vector 1024 chiều, đã chuẩn hóa."""

    def _encode(self, text: str) -> list[float]:
        import torch

        tokenizer, model = get_embedder()
        with torch.no_grad():
            inputs = tokenizer(
                text, padding=True, truncation=True, max_length=512, return_tensors="pt"
            )
            cls = model(**inputs).last_hidden_state[:, 0]
            vec = torch.nn.functional.normalize(cls, dim=-1)
        return vec[0].tolist()

    async def embed(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._encode, text)


embedder = Embedder()
