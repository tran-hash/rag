import asyncio
import glob

from app.rag.chunking import clean, split_text
from app.rag.transform import embedder

PATH = glob.glob("uploads/IDU-*.pdf.txt")[0]

IN_DOC = [
    "GDP Việt Nam tăng bao nhiêu trong 9 tháng đầu năm 2026?",
    "Tỷ lệ thất nghiệp của thanh niên trong quý III/2026 là bao nhiêu?",
    "Lạm phát CPI trong tháng 10 lên đến bao nhiêu?",
    "Tỷ lệ nợ xấu nội bảng vào tháng 6/2026 là bao nhiêu?",
    "Theo báo cáo, ưu tiên chính sách hàng đầu trong ngắn hạn là gì?",
    "Hai nền kinh tế nào có nguồn vốn đầu tư lớn nhất vào Việt Nam?",
]
OUT_DOC = [
    "Chỉ số VN-Index hôm nay là bao nhiêu điểm?",
    "Doanh thu thuần năm 2026 của Vinamilk là bao nhiêu?",
    "Dự báo lạm phát của Thái Lan năm 2030 là bao nhiêu?",
    "Giá vàng hôm nay là bao nhiêu?",
    "Thời tiết Hà Nội ngày mai thế nào?",
    "Thủ đô của nước Pháp là gì?",
    "Tỷ giá USD hôm nay là bao nhiêu?",
]


async def top_score(q, vecs):
    qv = await embedder.embed(q)
    return max(sum(a * b for a, b in zip(qv, v)) for v in vecs)


async def main():
    text = open(PATH, encoding="utf-8-sig").read()
    chunks = []
    for page in text.split("\f"):  # giống loader: chia theo trang
        chunks += split_text(clean(page), 800, 150)
    vecs = [await embedder.embed(c) for c in chunks]
    print("Số đoạn:", len(chunks))
    for name, qs in (("Có đáp án", IN_DOC), ("Ngoài tài liệu", OUT_DOC)):
        print(f"\n== {name} ==")
        s = [await top_score(q, vecs) for q in qs]
        for q, v in zip(qs, s):
            print(f"  {v:.3f} | {q}")
        print(f"  thấp nhất {min(s):.3f}, cao nhất {max(s):.3f}")


asyncio.run(main())