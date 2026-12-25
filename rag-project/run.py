"""Chạy server FastAPI với LLM Qwen2.5-7B (Q4) qua Ollama.

    ollama pull qwen2.5:14b-instruct   # chỉ cần làm 1 lần
    python run.py 7b-ollama           # cổng mặc định 8000
    python run.py 7b-ollama 8002      # chọn cổng khác

Embedding (bge-m3) và Qdrant dùng chung, upload tài liệu 1 lần là đủ.
"""
import os
import subprocess
import sys

PROFILES = {
    "7b-ollama": {"OLLAMA_MODEL": "qwen2.5:7b-instruct"},
    "14b-ollama": {"OLLAMA_MODEL": "qwen2.5:14b-instruct"},
}

if len(sys.argv) not in (2, 3) or sys.argv[1] not in PROFILES:
    print(__doc__)
    sys.exit(1)

port = sys.argv[2] if len(sys.argv) == 3 else "8000"
env = {**os.environ, **PROFILES[sys.argv[1]]}
print(f"Cấu hình: {sys.argv[1]} (cổng {port}) -> {PROFILES[sys.argv[1]]}")
subprocess.run(
    [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", port],
    env=env,
)
