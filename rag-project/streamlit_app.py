"""Giao diện Streamlit cho Phần II.2 của tiểu luận:
"Xây dựng chương trình, thông qua streamlit, thể hiện một khía cạnh ứng dụng RAG
để hỏi đáp tài liệu tài chính (thuần văn bản)."

Khía cạnh được thể hiện: HỎI ĐÁP CÓ TRÍCH DẪN NGUỒN và TRUY HỒI MINH BẠCH.
Với mỗi câu trả lời, giao diện cho thấy các đoạn tài liệu mà hệ thống đã truy hồi
(tên file, đoạn hoặc trang, độ tương đồng cosine) để người dùng đối chiếu với câu trả lời của LLM.

Chạy (sau khi đã chạy Qdrant và server FastAPI, xem README.md):

    streamlit run streamlit_app.py

LLM duy nhất: Qwen2.5-7B qua Ollama (python run.py 7b-ollama).
Giao diện chỉ gọi API sẵn có của server (/info, /upload, /status/{file}, /generate/text).
"""
import os
import re
import time
from datetime import datetime

import requests
import streamlit as st

# Tham số pipeline: lấy từ app/config.py nếu chạy trong thư mục dự án, không thì dùng giá trị mặc định
try:
    from app.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBED_MODEL, SCORE_THRESHOLD, TOP_K
except Exception:  # noqa: BLE001
    CHUNK_SIZE, CHUNK_OVERLAP, EMBED_MODEL, TOP_K, SCORE_THRESHOLD = 800, 150, "BAAI/bge-m3", 3, 0.35

# 1 server FastAPI chạy LLM 7b-ollama (cổng 8000)
DEFAULT_SERVERS = [os.getenv("RAG_API", "http://localhost:8000")]

# Câu hỏi mẫu: SỬA cho khớp với tài liệu tài chính dùng để demo
SAMPLES = [
    "Chiến lược kinh doanh giai đoạn tới của công ty là gì?",
    "Những rủi ro chính được nêu trong tài liệu là gì?",
    "Công ty đặt mục tiêu tăng trưởng như thế nào?",
    "Giá cổ phiếu hôm nay là bao nhiêu?",  # câu ngoài tài liệu: kiểm tra hệ thống không bịa
]

SOURCE_RE = re.compile(r"^(?P<file>.+?) - (?P<unit>trang|đoạn) (?P<page>\d+) \(độ tương đồng (?P<score>[\d.]+)\)$")

st.set_page_config(page_title="RAG hỏi đáp tài liệu tài chính", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1100px;}
    .chunk-head {font-size: 0.85rem; color: #6b7280; margin-bottom: 0.25rem;}
    .chunk-text {white-space: pre-wrap; font-size: 0.92rem; line-height: 1.5;}
    </style>
    """,
    unsafe_allow_html=True,
)


st.session_state.setdefault("messages", [])
st.session_state.setdefault("docs", {})
st.session_state.setdefault("servers", list(DEFAULT_SERVERS))


# ----------------------------------------------------------------------------- helpers
def api_get(base: str, path: str, timeout: int = 3) -> dict | None:
    try:
        r = requests.get(f"{base}{path}", timeout=timeout)
        return r.json() if r.ok else None
    except requests.exceptions.RequestException:
        return None


def parse_retrieval(data: dict) -> list[dict]:
    """Ghép từng nguồn ("file - đoạn N (độ tương đồng x)") với đoạn văn tương ứng.
    Server nối các đoạn bằng '\\n---\\n' theo cùng thứ tự với danh sách nguồn."""
    sources = data.get("sources") or []
    context = data.get("context") or ""
    parts = context.split("\n---\n") if context else []
    aligned = len(parts) == len(sources)
    items = []
    for i, src in enumerate(sources):
        m = SOURCE_RE.match(src)
        items.append(
            {
                "file": m["file"] if m else src,
                "page": int(m["page"]) if m else None,
                "unit": m["unit"] if m else "đoạn",
                "score": float(m["score"]) if m else None,
                "text": parts[i] if aligned else "",
            }
        )
    if not aligned and context:  # không ghép được: hiện nguyên khối ngữ cảnh
        items.append({"file": "(ngữ cảnh gộp)", "page": None, "score": None, "text": context})
    return items


def render_reply(msg: dict) -> None:
    """Hiện câu trả lời của từng mô hình cạnh nhau, rồi các đoạn truy hồi (dùng chung cho mọi mô hình)."""
    answers = msg["answers"]
    cols = st.columns(len(answers))
    for col, a in zip(cols, answers):
        with col:
            st.markdown(f"**{a['model']}**" if len(answers) > 1 else "")
            if a.get("error"):
                st.error(a["content"])
            else:
                st.markdown(a["content"])
                if msg.get("used_rag"):
                    st.caption(f"⏱ {a['seconds']} s")
    if not any(not a.get("error") for a in answers):
        return
    if not msg.get("used_rag"):
        st.info(
            "Không có đoạn nào đạt ngưỡng tương đồng, nên hệ thống **không gọi LLM** "
            "và trả lời là không tìm thấy. Đây là cơ chế chống bịa thông tin."
        )
        return
    chunks = msg.get("chunks", [])
    with st.expander(
        f"🔍 Các đoạn tài liệu đã truy hồi ({len(chunks)}) · top-k = {TOP_K}, cosine ≥ {SCORE_THRESHOLD}"
        + (" · dùng chung cho mọi mô hình" if len(answers) > 1 else "")
    ):
        for i, c in enumerate(chunks, 1):
            page = f"{c['unit']} {c['page']}" if c["page"] else ""
            st.markdown(f"<div class='chunk-head'><b>#{i}</b> · {c['file']} · {page}</div>", unsafe_allow_html=True)
            if c["score"] is not None:
                st.progress(min(max(c["score"], 0.0), 1.0), text=f"Độ tương đồng cosine: {c['score']:.2f}")
            st.markdown(f"<div class='chunk-text'>{c['text']}</div>", unsafe_allow_html=True)
            if i < len(chunks):
                st.divider()


MIME = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain",
    "md": "text/markdown",
}


def ingest(base: str, doc) -> None:
    """Upload tài liệu văn bản (Word, PDF có lớp text, txt, md) rồi theo dõi trạng thái nạp
    (trích text -> chunk -> embedding -> Qdrant). Chỉ cần nạp qua 1 server vì mọi server dùng chung Qdrant."""
    mime = MIME.get(doc.name.rsplit(".", 1)[-1].lower(), "application/octet-stream")
    try:
        r = requests.post(
            f"{base}/upload", files={"file": (doc.name, doc.getvalue(), mime)}, timeout=60
        )
    except requests.exceptions.RequestException as e:
        st.error(f"Không kết nối được server: {e}")
        return
    if not r.ok:
        st.error(r.text)
        return
    with st.status("Đang xử lý tài liệu...", expanded=True) as box:
        for _ in range(900):  # tối đa ~30 phút
            time.sleep(2)
            s = api_get(base, f"/status/{doc.name}", timeout=10) or {"state": "unknown", "detail": "Mất kết nối server"}
            box.update(label=s["detail"])
            if s["state"] == "done":
                st.session_state.docs[doc.name] = s["chunks"]
                box.update(label=f"Đã nạp xong {doc.name}: {s['chunks']} chunk. Có thể hỏi.", state="complete")
                for w in s.get("warnings") or []:  # tài liệu lẫn bảng/hình: không còn là văn bản thuần
                    st.warning(w, icon="⚠️")
                return
            if s["state"] == "error":
                box.update(label=f"Lỗi: {s['detail']}", state="error")
                return


def ask(question: str, bases: list[str]) -> dict:
    """Hỏi LẦN LƯỢT từng server (không song song, để thời gian đo của mỗi mô hình công bằng)."""
    msg = {"role": "assistant", "answers": [], "chunks": [], "used_rag": False}
    for base in bases:
        label = base.rsplit(":", 1)[-1]
        with st.spinner(f"Đang hỏi server {base} ..."):
            try:
                r = requests.post(f"{base}/generate/text", json={"prompt": question}, timeout=900)
            except requests.exceptions.RequestException:
                msg["answers"].append({"model": f"Server :{label}", "error": True,
                                       "content": f"Không kết nối được {base}. Hãy chạy server này trước."})
                continue
        if not r.ok:
            msg["answers"].append({"model": f"Server :{label}", "error": True,
                                   "content": f"Lỗi server ({r.status_code}): {r.text}"})
            continue
        d = r.json()
        msg["answers"].append({"model": d.get("model") or f"Server :{label}", "content": d["response"],
                               "seconds": d.get("seconds", 0)})
        if not msg["chunks"]:  # truy hồi giống nhau ở mọi server (cùng Qdrant, cùng embedder)
            msg["chunks"], msg["used_rag"] = parse_retrieval(d), d.get("used_rag", False)
    return msg


def chat_markdown() -> str:
    lines = [f"# Lịch sử hỏi đáp RAG ({datetime.now():%d/%m/%Y %H:%M})", ""]
    for m in st.session_state.messages:
        if m["role"] == "user":
            lines += [f"## Hỏi: {m['content']}", ""]
            continue
        for a in m["answers"]:
            lines += [f"**{a['model']}** ({a.get('seconds', '-')} s): {a['content']}", ""]
        for c in m.get("chunks", []):
            lines.append(f"- Nguồn: {c['file']}, {c['unit']} {c['page']}, cosine {c['score']}")
        lines.append("")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Mô hình LLM")
    st.caption("Server chạy bằng `python run.py 7b-ollama`.")
    active, infos = [], {}
    for i in range(len(st.session_state.servers)):
        url = st.text_input(f"Server {i + 1}", st.session_state.servers[i], key=f"url{i}").rstrip("/")
        st.session_state.servers[i] = url
        infos[url] = api_get(url, "/info")
        if infos[url]:
            use = st.checkbox(f"Dùng · {infos[url]['model']}", value=True, key=f"use{i}")
            if use:
                active.append(url)
        else:
            st.caption("🔴 Chưa kết nối")
    if not active:
        st.error("Chưa có server nào hoạt động. Chạy `python run.py 7b-ollama` rồi tải lại trang.")

    st.header("📄 Tài liệu")
    doc = st.file_uploader(
        "Upload tài liệu thuần văn bản (Word .docx, PDF có lớp chữ, .txt, .md)",
        type=["docx", "pdf", "txt", "md"],
        help="Tài liệu chỉ gồm chữ, không bảng biểu/hình/biểu đồ. PDF phải là PDF xuất từ Word (chọn được chữ), không phải bản scan.",
    )
    if doc and st.button("Nạp tài liệu", type="primary", disabled=not active):
        ingest(active[0], doc)
    if st.session_state.docs:
        st.caption("Đã nạp trong phiên này:")
        for name, n in st.session_state.docs.items():
            st.markdown(f"- {name} ({n} chunk)")
    st.caption("Index lưu trong Qdrant và dùng chung cho mọi server, nên chỉ cần nạp một lần.")

    st.header("💡 Câu hỏi mẫu")
    for i, s_q in enumerate(SAMPLES):
        if st.button(s_q, key=f"sample{i}", use_container_width=True):
            st.session_state.pending = s_q

    st.header("🧹 Phiên làm việc")
    if st.button("Xóa lịch sử chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    if st.session_state.messages:
        st.download_button(
            "Tải lịch sử (.md)", chat_markdown(), file_name="lich_su_rag.md", use_container_width=True
        )

# ----------------------------------------------------------------------------- main
st.title("📊 Hỏi đáp tài liệu tài chính bằng RAG")
st.caption(
    "Phần II.2 (hỏi đáp tài liệu tài chính dạng văn bản thuần): truy hồi các đoạn liên quan trong tài liệu, đưa vào LLM làm ngữ cảnh, "
    "trả lời kèm nguồn để người dùng kiểm chứng."
)

tab_chat, tab_flow = st.tabs(["💬 Hỏi đáp", "🧭 Quy trình RAG"])
q = st.chat_input("Hỏi về nội dung tài liệu...") or st.session_state.pop("pending", None)

with tab_chat:
    if not st.session_state.messages and not q:
        st.info("Upload một tài liệu tài chính thuần văn bản (.docx hoặc .pdf) ở thanh bên, bấm **Nạp tài liệu**, đợi báo xong rồi đặt câu hỏi.")
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(m["content"])
            else:
                render_reply(m)

if q:
    st.session_state.messages.append({"role": "user", "content": q})
    with tab_chat:
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            if not active:
                reply = {"role": "assistant", "answers": [{"model": "Lỗi", "error": True,
                         "content": "Chưa có server nào hoạt động."}], "chunks": [], "used_rag": False}
            else:
                reply = ask(q, active)
            render_reply(reply)
    st.session_state.messages.append(reply)

with tab_flow:
    st.subheader("Hai giai đoạn của hệ thống")
    st.markdown("**A. Nạp tài liệu (một lần cho mỗi file)**")
    st.code(
        "File văn bản (.docx, .pdf, .txt, .md) → trích chữ (bỏ bảng/hình) → làm sạch (chuẩn hóa Unicode)\n"
        f"    → cắt chunk (~{CHUNK_SIZE} ký tự, chồng lấn {CHUNK_OVERLAP})\n"
        f"    → embedding {EMBED_MODEL} (vector 1024 chiều)\n"
        "    → lưu vào Qdrant kèm tên file và số thứ tự đoạn",
        language="text",
    )
    st.markdown("**B. Trả lời mỗi câu hỏi**")
    st.code(
        "Câu hỏi → embedding (cùng mô hình)\n"
        f"        → tìm top-{TOP_K} chunk gần nhất theo cosine similarity, bỏ chunk < {SCORE_THRESHOLD}\n"
        "        → ghép chunk thành NGỮ CẢNH + câu hỏi vào prompt\n"
        "        → LLM sinh câu trả lời chỉ dựa trên ngữ cảnh\n"
        "        → trả về câu trả lời + nguồn (file, đoạn, độ tương đồng)",
        language="text",
    )
    st.subheader("Vì sao phù hợp với tài liệu tài chính")
    st.markdown(
        "- **Trích dẫn nguồn:** mỗi câu trả lời kèm tên file và số thứ tự đoạn, người dùng đối chiếu lại với tài liệu.\n"
        "- **Chống bịa số liệu:** prompt yêu cầu giữ nguyên số liệu, đơn vị, kỳ báo cáo; nếu ngữ cảnh không có "
        "thông tin thì trả lời *\"Tài liệu không đề cập thông tin này\"*.\n"
        "- **Ngưỡng tương đồng:** nếu không đoạn nào đủ gần, hệ thống không gọi LLM.\n"
        "- **Chạy cục bộ:** tài liệu không rời khỏi máy, phù hợp dữ liệu nhạy cảm."
    )
    st.subheader("Tham số hiện tại")
    st.table(
        {
            "Tham số": ["Embedding", "Kích thước chunk", "Chồng lấn", "Top-k", "Ngưỡng cosine"],
            "Giá trị": [EMBED_MODEL, f"{CHUNK_SIZE} ký tự", f"{CHUNK_OVERLAP} ký tự", str(TOP_K), str(SCORE_THRESHOLD)],
        }
    )
    st.caption(
        "Giới hạn: chỉ xử lý văn bản thuần. Bảng biểu và hình ảnh không được đưa vào chỉ mục (Word) hoặc bị trích rối (PDF); "
        "PDF scan (ảnh chụp, không có lớp chữ) bị từ chối."
    )