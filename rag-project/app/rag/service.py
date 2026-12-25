import os

from loguru import logger

from ..config import CHUNK_SIZE, COLLECTION, VECTOR_SIZE
from .repository import VectorRepository
from .transform import embedder, load


class VectorService(VectorRepository):
    def __init__(self) -> None:
        super().__init__()

    async def store_file_content_in_db(
        self,
        filepath: str,
        chunk_size: int = CHUNK_SIZE,
        collection_name: str = COLLECTION,
        collection_size: int = VECTOR_SIZE,
    ) -> int:
        """Nạp file .txt (đã trích từ PDF) vào Qdrant. Trả về số chunk đã lưu."""
        await self.create_collection(collection_name, collection_size)
        source = os.path.basename(filepath).removesuffix(".txt")  # tên file gốc (pdf/txt/md)
        await self.delete_by_source(collection_name, source)
        logger.debug(f"Inserting {filepath} content into vector db")
        count = 0
        async for unit, number, chunk in load(filepath, chunk_size):
            embedding_vector = await embedder.embed(chunk)
            await self.create(collection_name, embedding_vector, chunk, source, number, unit)
            count += 1
        logger.info(f"Stored {count} chunks from {source}")
        return count


vector_service = VectorService()
