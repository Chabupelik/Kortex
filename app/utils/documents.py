from __future__ import annotations

import io
from pathlib import Path

from docx import Document
from openpyxl import load_workbook
from pypdf import PdfReader

_IMAGE_MIME_BY_EXT: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

_TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".log",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".csv",
    ".sql",
    ".xml",
    ".html",
    ".css",
    ".ini",
    ".conf",
    ".sh",
    ".bat",
    ".ps1",
    ".env",
}


def is_image_document(mime_type: str | None, filename: str | None) -> bool:
    if mime_type and mime_type.lower() in {
        "image/jpeg",
        "image/png",
        "image/webp",
    }:
        return True
    ext = Path(filename or "").suffix.lower()
    return ext in _IMAGE_MIME_BY_EXT


def guess_image_mime(mime_type: str | None, filename: str | None) -> str:
    if mime_type and mime_type.lower().startswith("image/"):
        return mime_type.lower()
    ext = Path(filename or "").suffix.lower()
    return _IMAGE_MIME_BY_EXT.get(ext, "image/jpeg")


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8", "cp1251", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _extract_pdf(data: bytes, max_chars: int) -> str:
    reader = PdfReader(io.BytesIO(data))
    parts: list[str] = []
    total = 0
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        block = f"[Стр. {idx}]\n{text}"
        parts.append(block)
        total += len(block)
        if total >= max_chars:
            break
    return "\n\n".join(parts)


def _extract_docx(data: bytes, max_chars: int) -> str:
    doc = Document(io.BytesIO(data))
    parts: list[str] = []
    total = 0
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        parts.append(text)
        total += len(text)
        if total >= max_chars:
            break

    if total < max_chars:
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells)
                if row_text.strip(" |"):
                    parts.append(row_text)
                    total += len(row_text)
                    if total >= max_chars:
                        break
            if total >= max_chars:
                break
    return "\n".join(parts)


def _extract_xlsx(data: bytes, max_chars: int) -> str:
    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    parts: list[str] = []
    total = 0
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            parts.append(f"[Лист: {sheet_name}]")
            for row in ws.iter_rows(values_only=True):
                cells = [str(v).strip() for v in row if v is not None]
                if not cells:
                    continue
                line = " | ".join(cells)
                parts.append(line)
                total += len(line)
                if total >= max_chars:
                    return "\n".join(parts)
    finally:
        wb.close()
    return "\n".join(parts)


def extract_document_text(
    data: bytes,
    filename: str,
    max_chars: int = 5500,
) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        text = _extract_pdf(data, max_chars)
    elif ext == ".docx":
        text = _extract_docx(data, max_chars)
    elif ext in {".xlsx", ".xlsm"}:
        text = _extract_xlsx(data, max_chars)
    elif ext in _TEXT_EXTENSIONS or ext == "":
        text = _decode_text(data)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    cleaned = text.strip()
    if len(cleaned) > max_chars:
        return f"{cleaned[:max_chars].rstrip()}\n…[обрезано]"
    return cleaned
