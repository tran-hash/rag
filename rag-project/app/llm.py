import asyncio
import re

import requests

from .config import OLLAMA_MODEL, OLLAMA_URL

PROMPT_VERSION = "v4-split-2026-12-23"

SYSTEM_PROMPT = (
    "Bạn là trợ lý hỏi đáp tài liệu tài chính (báo cáo thường niên, báo cáo phân tích, văn bản pháp quy). "
    "Trả lời bằng tiếng Việt, ngắn gọn, chính xác. "
    "Mọi số liệu phải lấy từ phần NGỮ CẢNH được cung cấp; không bịa hay suy đoán số liệu. "
    "Giữ nguyên các con số, đơn vị (đồng, tỷ đồng, %), kỳ báo cáo (quý/năm) và điều kiện như trong tài liệu. "
    "Hãy đọc kỹ TẤT CẢ các đoạn trong NGỮ CẢNH, kể cả các bảng số liệu, trước khi kết luận. "
    "Chỉ trả lời 'Tài liệu không đề cập thông tin này.' khi không có đoạn nào chứa thông tin cần hỏi. "
    "Nếu câu hỏi nhắc đến một công ty khác với công ty trong tài liệu, cũng trả lời 'Tài liệu không đề cập thông tin này.' "
    "Khi câu hỏi có nhiều ý, hãy trả lời từng ý có trong ngữ cảnh và chỉ nói còn thiếu cho ý nào không có. "
    "Với câu tra cứu số liệu, chỉ trích đúng chỉ tiêu được hỏi (ví dụ lãi cơ bản trên cổ phiếu khác với lợi nhuận sau thuế; "
    "lợi nhuận hợp nhất khác với lợi nhuận của cổ đông công ty mẹ). "
    "Với câu yêu cầu tính toán, hãy nêu công thức, các số lấy từ ngữ cảnh kèm kỳ báo cáo, rồi kết quả; "
    "nếu ngữ cảnh thiếu số liệu cần thiết, hãy nói rõ còn thiếu số liệu nào."
)

SPLIT_PROMPT = (
    "Tách câu hỏi thành các câu hỏi đơn, mỗi dòng một câu hỏi, giữ nguyên chủ thể và kỳ báo cáo trong từng câu. "
    "Chỉ tách khi câu hỏi hỏi nhiều chỉ tiêu hoặc nhiều kỳ khác nhau (ví dụ 'lần lượt', 'và'). "
    "Nếu câu hỏi đã là câu đơn thì chép lại nguyên văn đúng một dòng. "
    "Chỉ trả về các câu hỏi, không giải thích, không đánh số."
)


def model_name() -> str:
    return f"{OLLAMA_MODEL} (Ollama)"


def _user_message(question: str, context: str) -> str:
    return f"NGỮ CẢNH:\n{context}\n\nCÂU HỎI: {question}"


def _chat(system: str, user: str, num_predict: int = 300) -> str:
    try:
        r = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "options": {"temperature": 0, "num_predict": num_predict, "num_ctx": 4096},
            },
            timeout=900,
        )
    except requests.exceptions.ConnectionError:
        raise RuntimeError("Không kết nối được Ollama (cổng 11434). Hãy cài và chạy Ollama trước.")
    if r.status_code == 404:
        raise RuntimeError(f"Ollama chưa có mô hình '{OLLAMA_MODEL}'. Chạy: ollama pull {OLLAMA_MODEL}")
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def _needs_split(question: str) -> bool:
    """Chỉ gọi bước tách với câu có dấu hiệu nhiều ý, để câu đơn không tốn thêm lượt gọi."""
    q = question.lower()
    return "lần lượt" in q or " và " in q or ";" in q


def _split_question(question: str) -> list[str]:
    if not _needs_split(question):
        return [question]
    try:
        out = _chat(SPLIT_PROMPT, question, num_predict=120)
    except Exception:  # noqa: BLE001 - lỗi ở bước tách thì dùng câu gốc
        return [question]
    qs = [re.sub(r"^[\-•\d\.\)\s]+", "", ln).strip() for ln in out.splitlines() if ln.strip()]
    qs = [q for q in qs if len(q) > 8]
    # Chỉ nhận kết quả tách khi hợp lý: 2 đến 3 câu; ngược lại dùng câu gốc
    return qs if 2 <= len(qs) <= 3 else [question]


def _answer(question: str, context: str) -> str:
    qs = _split_question(question)
    if len(qs) == 1:
        return _chat(SYSTEM_PROMPT, _user_message(question, context))
    parts = [_chat(SYSTEM_PROMPT, _user_message(q, context)) for q in qs]
    return "\n".join(parts)


async def answer_question(question: str, context: str) -> str:
    return await asyncio.to_thread(_answer, question, context)