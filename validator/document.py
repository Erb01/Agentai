"""Read-only ingestion with stable blocks and physical source locations."""

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

from pypdf.errors import PdfReadError


@dataclass(frozen=True)
class Block:
    id: str
    text: str
    section: str
    line_start: int
    line_end: int
    page: int | None = None

    @property
    def location(self) -> str:
        prefix = f"стр. PDF {self.page}, " if self.page else ""
        return f"{prefix}строки {self.line_start}–{self.line_end}; {self.section}"


@dataclass(frozen=True)
class Document:
    name: str
    title: str
    sha256: str
    blocks: list[Block]
    format: str

    def context(self) -> list[dict]:
        return [dict(asdict(b), location=b.location) for b in self.blocks]


def normalized(text: str) -> str:
    return " ".join(text.split())


def source_quote(text: str, quote: str, markdown: bool = False) -> str | None:
    """Map exact rendered Markdown text back to a contiguous original span.

    Only inline emphasis/code markers and whitespace can differ. No fuzzy match,
    punctuation changes, synonyms, ellipses or missing words are accepted.
    """
    def project(value: str) -> tuple[str, list[int]]:
        removed = set()
        if markdown:
            for match in re.finditer(r"\*\*|__|`+", value):
                removed.update(range(match.start(), match.end()))
        chars, positions = [], []
        for i, ch in enumerate(value):
            if i in removed:
                continue
            if ch.isspace():
                if chars and chars[-1] != " ":
                    chars.append(" ")
                    positions.append(i)
            else:
                chars.append(ch)
                positions.append(i)
        if chars and chars[-1] == " ":
            chars.pop()
            positions.pop()
        return "".join(chars), positions

    projected, positions = project(text)
    needle, _ = project(quote)
    if not needle:
        return None
    offset = projected.find(needle)
    if offset < 0:
        return None
    start, end = positions[offset], positions[offset + len(needle) - 1] + 1
    if markdown:
        while start >= 2 and text[start-2:start] in {"**", "__"}:
            start -= 2
        while start > 0 and text[start-1] == "`":
            start -= 1
        while text[end:end+2] in {"**", "__"}:
            end += 2
        while end < len(text) and text[end] == "`":
            end += 1
    return text[start:end]


def _docx(path: Path) -> str:
    # Walk paragraphs/tables in their original order. No external links/macros.
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with ZipFile(path) as z:
        info = z.getinfo("word/document.xml")
        if info.file_size > 8_000_000:
            raise ValueError("DOCX слишком велик после распаковки (лимит XML 8 MB).")
        root = ET.fromstring(z.read(info))
    return "\n\n".join(
        "".join(t.text or "" for t in p.findall(".//w:t", ns))
        for p in root.findall(".//w:body//w:p", ns)
    )


def read_document(path: Path, max_chars: int = 100000) -> Document:
    if not path.is_file():
        raise ValueError(f"Входной файл не найден: {path}")
    if path.stat().st_size > 25_000_000:
        raise ValueError("Входной файл превышает лимит 25 MB.")
    raw = path.read_bytes()
    suffix = path.suffix.lower()
    pages: list[tuple[int | None, str]] = []
    try:
        if suffix in {".md", ".markdown", ".txt"}:
            pages = [(None, raw.decode("utf-8-sig"))]
        elif suffix == ".docx":
            pages = [(None, _docx(path))]
        elif suffix == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(path)
            if reader.is_encrypted and not reader.decrypt(""):
                raise ValueError("PDF защищён паролем. Передайте незашифрованную копию.")
            if not reader.pages:
                raise ValueError("PDF не содержит страниц.")
            for i, page in enumerate(reader.pages, 1):
                text = (page.extract_text(extraction_mode="layout") or "") if page.get("/Contents") else ""
                # Never pretend an unreadable page was reviewed.
                if not text.strip():
                    raise ValueError(f"PDF: страница {i} не содержит извлекаемого текста. "
                                     "Выполните OCR и повторите запуск; OCR не встроен.")
                pages.append((i, text))
        else:
            raise ValueError("Поддерживаются PDF с текстовым слоем, UTF-8 MD/TXT и DOCX.")
    except UnicodeDecodeError as exc:
        raise ValueError("Текст должен быть в UTF-8. Пересохраните исходный файл.") from exc
    except (BadZipFile, ET.ParseError) as exc:
        raise ValueError("Некорректная структура DOCX.") from exc
    except KeyError as exc:
        raise ValueError(f"Некорректная структура {suffix.lstrip('.').upper()}.") from exc
    except PdfReadError as exc:
        raise ValueError("Повреждённый или некорректный PDF.") from exc
    if sum(len(t) for _, t in pages) > max_chars:
        raise ValueError(f"Текст превышает MAX_DOCUMENT_CHARS={max_chars}. "
                         "Обрезка запрещена. Выберите модель с большим контекстом и увеличьте лимит.")
    blocks: list[Block] = []
    section: list[tuple[int, str]] = []
    title = path.stem
    for page_no, text in pages:
        pending: list[str] = []
        start = 1
        fence = False

        def flush(end: int) -> None:
            nonlocal pending
            if pending:
                blocks.append(Block(f"B{len(blocks)+1:04d}", "\n".join(pending),
                                    " / ".join(s for _, s in section) or "Начало документа",
                                    start, end, page_no))
                pending = []

        lines = text.splitlines()
        for i, line in enumerate(lines, 1):
            heading = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line) if not fence else None
            independent = bool(re.match(r"^\s*(?:\||[-*+]\s|\d+[.)]\s)", line))
            is_fence = bool(re.match(r"^\s*(```|~~~)", line))
            if heading:
                flush(i - 1)
                level, name = len(heading[1]), heading[2]
                section = [(l, n) for l, n in section if l < level] + [(level, name)]
                if not blocks and level == 1:
                    title = name
                start = i
                pending = [line]
                flush(i)
            elif is_fence:
                if not fence:
                    flush(i - 1)
                    start = i
                pending.append(line)
                fence = not fence
                if not fence:
                    flush(i)
            elif fence:
                pending.append(line)
            elif not line.strip():
                flush(i - 1)
            else:
                if independent:
                    flush(i - 1)
                if not pending:
                    start = i
                pending.append(line)
                if independent:
                    flush(i)
        flush(len(lines))
    if not blocks:
        raise ValueError("Документ пустой.")
    if any(len(b.text) > 15000 for b in blocks):
        raise ValueError("Один блок текста превышает 15000 символов. Добавьте абзацы в копии входа.")
    return Document(path.name, title, hashlib.sha256(raw).hexdigest(), blocks, suffix)
