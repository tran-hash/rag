from typing import Annotated

from fastapi import Depends, Request
from loguru import logger

from .config import COLLECTION, SCORE_THRESHOLD, TOP_K
from .rag.service import VectorService, vector_service as _vector_service
from .rag.transform import embedder


def get_vector_service() -> VectorService:
    return _vector_service


async def get_rag_content(
    request: Request,
    vector_service: Annotated[VectorService, Depends(get_vector_service)],
) -> dict:
    """Truy hồi các đoạn liên quan. Trả về {"context": str, "sources": [str]}."""
    body = await request.json()
    prompt = body.get("prompt", "")
    query_vector = await embedder.embed(prompt)
    try:
        results = await vector_service.search(
            COLLECTION, query_vector, retrieval_limit=TOP_K, score_threshold=SCORE_THRESHOLD
        )
    except Exception as e:  # collection chưa tồn tại, Qdrant chưa chạy...
        logger.warning(f"RAG search failed: {e}")
        return {"context": "", "sources": []}
    context = "\n---\n".join(r.payload["original_text"] for r in results)
    sources = [f"{r.payload['source']} - {r.payload.get('unit', 'trang')} {r.payload['page']} (độ tương đồng {r.score:.2f})" for r in results]
    return {"context": context, "sources": sources}


RAGContentDep = Annotated[dict, Depends(get_rag_content)]
