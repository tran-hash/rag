import codecs
import re

from loguru import logger
from pypdf import PdfReader

# Một dòng "giống dòng bảng số liệu": có từ 2 số định dạng nghìn trở lên (vd 13.113.899.672.272 hoặc (152.995.820.060))
_NUM_TOKEN = re.compile(r"\(?\d{1,3}(?:[.,]\d{3})+\)?")


def pdf_text_extractor(filepath: str) -> int:
    """Hàm ĐỒNG BỘ: trích text từ PDF, ghi ra file .txt cùng tên.
    Mỗi trang kết thúc bằng ký tự ngắt trang \\f để sau này biết số trang của từng chunk.
    Trả về tổng số ký tự trích được (0 nghĩa là PDF scan, không có lớp text)."""
    logger.info(f"Extracting text from {filepath}")
    reader = PdfReader(filepath)
    total = 0
    with open(f"{filepath}.txt", "w", encoding="utf-8") as f:
        for page in reader.pages:
            text = page.extract_text() or ""
            total += len(text.strip())
            f.write(text + "\f")
    logger.info(f"Extraction done -> {filepath}.txt ({total} chars)")
    return total


def docx_text_extractor(filepath: str) -> int:
    """Hàm ĐỒNG BỘ: trích text từ Word (.docx), ghi ra file .txt cùng tên.
    Chỉ lấy các đoạn văn (đúng thứ tự trong tài liệu); BỎ QUA bảng và hình vì hệ thống chỉ xử lý văn bản thuần.
    Word không có số trang cố định nên không chèn ký tự \\f, loader sẽ đánh số theo đoạn (chunk).
    Trả về tổng số ký tự (0 nghĩa là file không có đoạn văn nào)."""
    from docx import Document
    from docx.oxml.ns import qn
    from docx.text.paragraph import Paragraph

    logger.info(f"Reading Word file {filepath}")
    try:
        doc = Document(filepath)
    except Exception as e:  # file hỏng, hoặc .doc cũ đổi đuôi thành .docx
        raise ValueError(f"Không mở được file Word ({e}). Hãy lưu lại dạng .docx (Word: File > Save As > Word Document).")
    lines = []
    for el in doc.element.body.iterchildren():
        if el.tag == qn("w:p"):  # đoạn văn; w:tbl (bảng) bị bỏ qua
            lines.append(Paragraph(el, doc).text)
    text = "\n".join(lines).replace("\f", "\n")
    with open(f"{filepath}.txt", "w", encoding="utf-8") as f:
        f.write(text)
    logger.info(f"Extraction done -> {filepath}.txt ({len(text.strip())} chars)")
    return len(text.strip())


def text_file_extractor(filepath: str) -> int:
    """Hàm ĐỒNG BỘ: đọc file văn bản thuần (.txt, .md), chuẩn hóa về UTF-8 và ghi ra file .txt cùng tên.
    Không có ký tự ngắt trang \\f, nên loader sẽ đánh số theo đoạn (chunk) thay vì theo trang.
    Trả về tổng số ký tự (0 nghĩa là file rỗng)."""
    logger.info(f"Reading text file {filepath}")
    raw = open(filepath, "rb").read()
    try:
        if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            text = raw.decode("utf-16")
        else:
            text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("Không đọc được file. Hãy lưu file ở dạng UTF-8 (Notepad: Save As > Encoding: UTF-8).")
    text = text.replace("\f", "\n")  # tránh nhầm với ký tự ngắt trang của PDF
    with open(f"{filepath}.txt", "w", encoding="utf-8") as f:
        f.write(text)
    return len(text.strip())


# ----------------------------------------------------------------------------- kiểm tra "thuần văn bản"
def check_text_only(filepath: str) -> list[str]:
    """Phát hiện nội dung KHÔNG phải văn bản thuần (bảng, hình, bảng số liệu trong PDF) và trả về danh sách cảnh báo.
    Chỉ cảnh báo, không chặn: phần bảng/hình sẽ không được đưa vào chỉ mục (Word) hoặc bị trích lẫn lộn (PDF)."""
    name = filepath.lower()
    try:
        if name.endswith(".docx"):
            return _check_docx(filepath)
        if name.endswith(".pdf"):
            return _check_pdf(filepath)
    except Exception as e:  # noqa: BLE001 - kiểm tra chỉ mang tính cảnh báo, không được làm hỏng việc nạp tài liệu
        logger.warning(f"check_text_only failed for {filepath}: {e}")
    return []


def _check_docx(filepath: str) -> list[str]:
    from docx import Document
    from docx.oxml.ns import qn

    doc = Document(filepath)
    warnings = []
    n_tables = len(doc.tables)
    n_images = sum(1 for _ in doc.element.body.iter(qn("w:drawing"))) + sum(
        1 for _ in doc.element.body.iter(qn("w:pict"))
    )
    if n_tables:
        warnings.append(f"Tài liệu có {n_tables} bảng. Bảng sẽ bị bỏ qua, chỉ phần văn bản được nạp.")
    if n_images:
        warnings.append(f"Tài liệu có {n_images} hình/biểu đồ. Hình sẽ bị bỏ qua, chỉ phần văn bản được nạp.")
    return warnings


def _check_pdf(filepath: str) -> list[str]:
    reader = PdfReader(filepath)
    warnings = []
    lines = numeric_rows = pages_with_images = 0
    for page in reader.pages:
        text = page.extract_text() or ""
        page_lines = [ln for ln in text.split("\n") if ln.strip()]
        lines += len(page_lines)
        numeric_rows += sum(1 for ln in page_lines if len(_NUM_TOKEN.findall(ln)) >= 2)
        if page_lines:  # trang có chữ lẫn hình (trang scan không có chữ đã bị chặn ở bước trích text)
            try:
                if len(page.images):
                    pages_with_images += 1
            except Exception:  # noqa: BLE001
                pass
    if lines >= 20 and numeric_rows / lines >= 0.10:
        warnings.append(
            f"Khoảng {numeric_rows}/{lines} dòng trông như bảng số liệu. "
            "Bảng trích từ PDF thường bị rối cột, câu trả lời về số liệu có thể sai."
        )
    if pages_with_images:
        warnings.append(f"{pages_with_images} trang có chứa hình. Nội dung hình không được đưa vào chỉ mục.")
    return warnings