import re
import unicodedata


def clean(text: str) -> str:
    """Cleaner: chuẩn hóa Unicode (NFC), bỏ khoảng trắng/ký tự thừa nhưng GIỮ xuống dòng."""
    text = unicodedata.normalize("NFC", text).replace("\u0000", "")
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text: str, max_chars: int = 800, overlap: int = 150) -> list[str]:
    """Cắt theo dòng/đoạn (không cắt giữa chữ), có chồng lấn nhẹ giữa các chunk."""
    lines: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        while len(line) > max_chars:  # dòng quá dài: cắt tại khoảng trắng gần nhất
            cut = line.rfind(" ", 0, max_chars)
            if cut <= 0:
                cut = max_chars
            lines.append(line[:cut].strip())
            line = line[cut:].strip()
        if line:
            lines.append(line)

    chunks: list[str] = []
    cur: list[str] = []
    size = 0
    for line in lines:
        if cur and size + len(line) + 1 > max_chars:
            chunks.append("\n".join(cur))
            tail: list[str] = []
            t = 0
            for prev in reversed(cur):  # giữ lại vài dòng cuối làm phần chồng lấn
                if t + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                t += len(prev) + 1
            cur, size = tail, t
        cur.append(line)
        size += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks
