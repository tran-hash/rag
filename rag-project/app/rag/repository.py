import uuid

from loguru import logger
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, ScoredPoint, VectorParams

from ..config import QDRANT_HOST, QDRANT_PORT


class VectorRepository:
    def __init__(self, host: str | None = None, port: int | None = None) -> None:
        host = host or QDRANT_HOST
        port = port or QDRANT_PORT
        if host == ":memory:":  # chế độ test, không cần Docker
            self.db_client = AsyncQdrantClient(location=":memory:")
        else:
            self.db_client = AsyncQdrantClient(host=host, port=port)

    async def create_collection(self, collection_name: str, size: int) -> bool:
        vectors_config = VectorParams(size=size, distance=Distance.COSINE)
        response = await self.db_client.get_collections()
        if collection_name in [c.name for c in response.collections]:
            logger.debug(f"Collection {collection_name} already exists")
            return True
        logger.debug(f"Creating collection {collection_name}")
        return await self.db_client.create_collection(
            collection_name=collection_name, vectors_config=vectors_config
        )

    async def delete_collection(self, name: str) -> bool:
        logger.debug(f"Deleting collection {name}")
        return await self.db_client.delete_collection(name)

    async def delete_by_source(self, collection_name: str, source: str) -> None:
        """Xóa các vector cũ của cùng một file (tránh trùng khi upload lại)."""
        await self.db_client.delete(
            collection_name=collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
                )
            ),
        )

    async def create(
        self,
        collection_name: str,
        embedding_vector: list[float],
        original_text: str,
        source: str,
        page: int,
        unit: str = "trang",
    ) -> None:
        await self.db_client.upsert(
            collection_name=collection_name,
            points=[
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=embedding_vector,
                    payload={"source": source, "page": page, "unit": unit, "original_text": original_text},
                )
            ],
        )

    async def search(
        self,
        collection_name: str,
        query_vector: list[float],
        retrieval_limit: int,
        score_threshold: float,
    ) -> list[ScoredPoint]:
        logger.debug(f"Searching for vectors in {collection_name}")
        response = await self.db_client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=retrieval_limit,
            score_threshold=score_threshold,
        )
        return response.points
