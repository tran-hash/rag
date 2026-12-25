import os

# --- Vector DB / RAG ---
COLLECTION = "fin_docs_bge_m3"        # collection mới: payload có thêm số trang (page)
VECTOR_SIZE = 1024                    # BAAI/bge-m3
EMBED_MODEL = "BAAI/bge-m3"           # embedder đa ngôn ngữ, hỗ trợ tiếng Việt
CHUNK_SIZE = 800                      # ký tự / chunk
CHUNK_OVERLAP = 150                   # ký tự chồng lấn giữa 2 chunk
TOP_K = int(os.getenv("TOP_K", "4"))                          # số chunk lấy ra
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.5"))  # cosine

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))

# --- LLM: Qwen2.5 (bản lượng tử hóa) chạy qua Ollama cục bộ ---
# Mặc định 7B; chọn 14B bằng `python run.py 14b-ollama` hoặc biến môi trường OLLAMA_MODEL
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")