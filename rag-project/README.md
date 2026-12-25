# RAG hỏi đáp tài liệu tài chính dạng văn bản thuần (FastAPI + Qdrant + Streamlit, chạy cục bộ)

Pipeline: file văn bản (.txt, .md; PDF có lớp text vẫn dùng được) -> đọc UTF-8 -> làm sạch -> chunk (800 ký tự, chồng lấn 150) -> embedding
BAAI/bge-m3 (1024 chiều) -> Qdrant (cosine, top-k, ngưỡng 0.5) -> prompt + LLM Qwen2.5-7B/Qwen2.5-14B (Ollama) -> câu trả lời kèm nguồn (tên file, số đoạn; với PDF là số trang).

Tham khảo kiến trúc: Alireza Parandeh, *Building Generative AI Services with FastAPI*.
Khác với sách: embedder đa ngôn ngữ bge-m3, chunk theo dòng có chồng lấn, lưu số đoạn/trang, prompt chặn bịa số liệu,
trạng thái nạp tài liệu, LLM chạy cục bộ qua Ollama.

## Yêu cầu
- Python 3.10+, Docker (cho Qdrant), Ollama (https://ollama.com). RAM khuyến nghị: 16 GB. Không cần GPU.
- Lần chạy đầu sẽ tải bge-m3 (~2 GB) từ Hugging Face.
- Tải LLM: `ollama pull qwen2.5:7b-instruct` (~4.7 GB).

## Chạy
```bash
pip install -r requirements.txt
docker compose up -d            # Qdrant
python run.py 7b-ollama         # đợi log "Sẵn sàng"
streamlit run streamlit_app.py  # terminal khác (giao diện đầy đủ; client.py là bản giao diện đơn giản)
```
Upload file .txt (UTF-8) ở thanh bên, bấm "Nạp tài liệu", đợi báo "Đã nạp xong" rồi mới hỏi.

## Đánh giá
Bộ thử nghiệm: báo cáo "Cập nhật Tình hình Kinh tế Việt Nam, tháng 12/2026" (Ngân hàng Thế giới), 18 câu.
1. Nạp đúng một file PDF của báo cáo qua Streamlit.
2. `python run.py 7b-ollama` (hoặc `14b-ollama`), kiểm tra http://localhost:8000/info
3. `python chay_worldbank.py kq_worldbank.csv`
4. Mở CSV, đọc cột `tra_loi` rồi chấm cột `dung_sai`.
`python diag.py` đo điểm cosine cao nhất của 13 câu để chọn ngưỡng.

Tham số mặc định: TOP_K=4, SCORE_THRESHOLD=0.5, chunk 800/150. Đổi bằng biến môi trường
`TOP_K`, `SCORE_THRESHOLD`, `OLLAMA_MODEL`, `OLLAMA_URL`.
