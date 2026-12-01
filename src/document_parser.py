"""Multi-format resume document parser (TXT, MD, DOCX, PDF) using pure Python."""

from __future__ import annotations

import base64
import io
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path


def extract_text_from_docx_bytes(data: bytes) -> str:
    """Extract text paragraphs from a .docx archive without external packages."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("Invalid DOCX file: missing word/document.xml")
        xml_bytes = zf.read("word/document.xml")

    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for p in root.iter():
        if p.tag.endswith("}p"):
            texts = [t.text for t in p.iter() if t.tag.endswith("}t") and t.text]
            if texts:
                paragraphs.append("".join(texts))
    return "\n".join(paragraphs)


def _decode_pdf_literal_string(raw: bytes) -> str:
    text = raw.decode("latin-1", errors="ignore")
    text = (
        text.replace("\\n", "\n")
        .replace("\\r", "\r")
        .replace("\\t", "\t")
        .replace("\\(", "(")
        .replace("\\)", ")")
        .replace("\\\\", "\\")
    )
    return text


def _scan_pdf_text_operators(stream: bytes) -> list[str]:
    """Linear-time O(N) scanner for PDF literal strings inside Tj / TJ operators."""
    out: list[str] = []
    n = len(stream)
    i = 0
    while i < n:
        ch = stream[i]
        if ch == ord("("):
            # Parse balanced/escaped literal string
            i += 1
            buf = bytearray()
            depth = 1
            while i < n and depth > 0:
                b = stream[i]
                if b == ord("\\") and i + 1 < n:
                    buf.append(b)
                    buf.append(stream[i + 1])
                    i += 2
                    continue
                if b == ord("("):
                    depth += 1
                    buf.append(b)
                elif b == ord(")"):
                    depth -= 1
                    if depth > 0:
                        buf.append(b)
                else:
                    buf.append(b)
                i += 1
            decoded = _decode_pdf_literal_string(bytes(buf)).strip()
            if decoded:
                out.append(decoded)
        else:
            i += 1
    return out


def _decode_pdf_stream(raw_stream: bytes) -> bytes:
    """Decode common PDF stream filters (ASCII85Decode + FlateDecode)."""
    data = raw_stream.strip()
    # Try Adobe ASCII85Decode first if stream looks ASCII85-encoded (often ends with ~>)
    if data.endswith(b"~>") or all(33 <= b <= 117 or b in (9, 10, 13, 32, 122) for b in data[:64]):
        try:
            a85_input = data if data.endswith(b"~>") else data + b"~>"
            data = base64.a85decode(a85_input, adobe=True)
        except Exception:
            pass
    try:
        return zlib.decompress(data)
    except zlib.error:
        return data


def extract_text_from_pdf_bytes(data: bytes) -> str:
    """Extract readable text from PDF content streams (ASCII85/FlateDecode & plain)."""
    chunks: list[str] = []

    streams: list[bytes] = []
    for match in re.finditer(rb"stream\r?\n(.*?)endstream", data, flags=re.DOTALL):
        streams.append(_decode_pdf_stream(match.group(1)))

    if not streams:
        streams = [data]

    for stream in streams:
        if b"Tj" in stream or b"TJ" in stream or b"BT" in stream:
            chunks.extend(_scan_pdf_text_operators(stream))

    cleaned_lines: list[str] = []
    for line in chunks:
        if not cleaned_lines or cleaned_lines[-1] != line:
            cleaned_lines.append(line)
    extracted = "\n".join(cleaned_lines).strip()
    if not extracted:
        raise ValueError("Could not extract readable text from PDF (scanned image PDFs require OCR).")
    return extracted


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    """Dispatch document text extraction based on file extension."""
    ext = Path(filename).suffix.lower()
    if ext in {".txt", ".md", ".csv", ".json"}:
        return data.decode("utf-8", errors="replace")
    if ext == ".docx":
        return extract_text_from_docx_bytes(data)
    if ext == ".pdf":
        return extract_text_from_pdf_bytes(data)
    raise ValueError(f"Unsupported file format '{ext}'. Supported: .txt, .md, .docx, .pdf")
