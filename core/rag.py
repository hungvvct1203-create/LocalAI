from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Model nhúng đa ngôn ngữ ngữ cảnh dài (512 tokens), chạy ONNX trên CPU (0 MB GPU VRAM).
EMBED_MODEL_NAME = "intfloat/multilingual-e5-small"
EMBED_MODEL_DIM = 384
EMBED_QUERY_PREFIX = "query: "
EMBED_PASSAGE_PREFIX = "passage: "

# Reranker nhẹ chạy ONNX INT8 trên CPU (0 MB GPU VRAM), đa ngôn ngữ (Việt/Anh).
RERANK_MODEL_NAME = "BAAI/bge-reranker-v2-m3-int8"

# Tham số chunking theo cấu trúc tài liệu (~250-300 từ/chunk).
CHUNK_TARGET_WORDS = 280
CHUNK_OVERLAP_WORDS = 45
CHUNK_SCHEMA_VERSION = "v3-fts5"

# Thời gian chờ thử lại khi nạp model ONNX thất bại (thay vì tắt vĩnh viễn).
MODEL_RETRY_COOLDOWN_SEC = 30.0

# Ngưỡng lọc nhiễu mặc định.
DEFAULT_MIN_RRF_SCORE = 0.015
DEFAULT_MIN_BM25_SCORE = 0.65
DEFAULT_MIN_DENSE_SCORE = 0.78
DEFAULT_MIN_RERANK_PROB = 0.30

_CODE_EXTS = {".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".cs", ".go", ".rs", ".cpp", ".c", ".h"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_OCR_LOCK = threading.Lock()
_OCR_ENGINE: Any = None
_OCR_MIN_TEXT_CHARS_PER_PAGE = 30
_OCR_MAX_PDF_PAGES = 30


def _get_ocr_engine() -> Any:
    """Khởi tạo lazy RapidOCR chạy 100% CPU ONNX Runtime (0 MB VRAM GPU)."""
    global _OCR_ENGINE
    if _OCR_ENGINE is not None:
        return _OCR_ENGINE
    with _OCR_LOCK:
        if _OCR_ENGINE is not None:
            return _OCR_ENGINE
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            _OCR_ENGINE = RapidOCR()
            return _OCR_ENGINE
        except Exception as exc:
            logger.warning("Không thể khởi tạo RapidOCR (CPU ONNX): %s", exc)
            return None


def _run_ocr_on_array(img_array: np.ndarray) -> str:
    """Bóc tách văn bản từ mảng ảnh RGB bằng RapidOCR trên CPU."""
    engine = _get_ocr_engine()
    if engine is None:
        return ""
    try:
        result, _elapse = engine(img_array)
        if not result:
            return ""
        lines: list[str] = []
        for item in result:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                txt = str(item[1]).strip()
                if txt:
                    lines.append(txt)
        return "\n".join(lines).strip()
    except Exception as exc:
        logger.warning("Lỗi chạy RapidOCR trên ảnh: %s", exc)
        return ""


def ocr_image_file(file_path: Path) -> str:
    """Đọc ảnh (PNG/JPG/WEBP/BMP/TIFF) và bóc chữ trên CPU bằng Pillow + RapidOCR (0 MB VRAM)."""
    try:
        from PIL import Image  # type: ignore

        with Image.open(file_path) as img:
            rgb = img.convert("RGB")
            arr = np.asarray(rgb)
        return _run_ocr_on_array(arr)
    except Exception as exc:
        logger.warning("Không thể OCR tệp ảnh %s: %s", file_path.name, exc)
        return ""


def extract_pdf_text_with_ocr(
    file_path: Path,
    min_chars_per_page: int = _OCR_MIN_TEXT_CHARS_PER_PAGE,
    max_ocr_pages: int = _OCR_MAX_PDF_PAGES,
    render_scale: float = 2.0,
) -> str:
    """Đọc PDF: ưu tiên bóc chữ trực tiếp qua pypdf; các trang scan/ít chữ tự động OCR bằng pypdfium2 + RapidOCR (CPU, 0 MB VRAM)."""
    page_texts: dict[int, str] = {}
    scanned_indices: list[int] = []
    total_pages = 0

    try:
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        total_pages = len(reader.pages)
        for idx, page in enumerate(reader.pages):
            txt = (page.extract_text() or "").strip()
            if len(txt) >= min_chars_per_page:
                page_texts[idx] = txt
            else:
                if txt:
                    page_texts[idx] = txt
                scanned_indices.append(idx)
    except Exception as exc:
        logger.warning("pypdf đọc %s thất bại (%s), chuyển sang OCR toàn bộ bằng pypdfium2.", file_path.name, exc)
        scanned_indices = []

    # Nếu pypdf không đọc được tổng số trang hoặc có trang scan cần OCR
    if total_pages == 0 or scanned_indices:
        try:
            import pypdfium2 as pdfium  # type: ignore

            pdf_doc = pdfium.PdfDocument(str(file_path))
            try:
                doc_len = len(pdf_doc)
                if total_pages == 0:
                    total_pages = doc_len
                    scanned_indices = list(range(doc_len))
                for idx in scanned_indices[:max_ocr_pages]:
                    if idx < 0 or idx >= doc_len:
                        continue
                    page = pdf_doc[idx]
                    bitmap = page.render(scale=render_scale)
                    pil_img = bitmap.to_pil().convert("RGB")
                    ocr_txt = _run_ocr_on_array(np.asarray(pil_img))
                    if ocr_txt:
                        prev = page_texts.get(idx, "").strip()
                        if len(ocr_txt) > len(prev):
                            page_texts[idx] = f"{ocr_txt}"
            finally:
                pdf_doc.close()
        except Exception as exc:
            logger.warning("Không thể OCR PDF %s bằng pypdfium2: %s", file_path.name, exc)

    if not page_texts:
        return ""

    sections: list[str] = []
    for idx in sorted(page_texts.keys()):
        txt = page_texts[idx].strip()
        if not txt:
            continue
        tag = " (OCR)" if idx in scanned_indices else ""
        sections.append(f"## Trang {idx + 1}{tag}\n{txt}")
    return "\n\n".join(sections)
_WORD_RE = re.compile(r"[\wÀ-ỹ]{2,}", re.UNICODE)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_CODE_BLOCK_START_RE = re.compile(
    r"^(?:async\s+def\s+|def\s+|class\s+|export\s+(?:default\s+)?(?:async\s+)?(?:function|class)\s+|"
    r"(?:async\s+)?function\s+|(?:pub\s+)?(?:fn|struct|impl|enum)\s+)"
)
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|[\s:\-\|]+\|\s*$")


@dataclass
class KnowledgeHit:
    doc_name: str
    chunk_index: int
    content: str
    score: float
    rerank_score: float | None = None


def _tokenize_vi(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def _is_e5_model(model_name: str) -> bool:
    return "e5" in model_name.lower()


def _format_chunk_header(doc_name: str = "", section: str = "") -> str:
    parts: list[str] = []
    if doc_name:
        parts.append(f"Tài liệu: {doc_name}")
    if section:
        parts.append(f"Mục: {section}")
    if not parts:
        return ""
    return f"[{' | '.join(parts)}]\n"


def _split_large_table(lines: list[str], target_words: int) -> list[str]:
    """Chia bảng Markdown lớn theo nhóm dòng nhưng giữ nguyên header + separator ở mỗi phần."""
    if len(lines) <= 2:
        return ["\n".join(lines).strip()]
    has_sep = _TABLE_SEP_RE.match(lines[1]) is not None
    header_lines = lines[:2] if has_sep else lines[:1]
    body_lines = lines[2:] if has_sep else lines[1:]
    header_text = "\n".join(header_lines)
    header_words = len(header_text.split())

    pieces: list[str] = []
    cur_rows: list[str] = []
    cur_words = header_words

    for row in body_lines:
        rw = len(row.split())
        if cur_rows and cur_words + rw > target_words:
            pieces.append("\n".join(header_lines + cur_rows).strip())
            cur_rows = []
            cur_words = header_words
        cur_rows.append(row)
        cur_words += rw

    if cur_rows:
        pieces.append("\n".join(header_lines + cur_rows).strip())
    return pieces or ["\n".join(lines).strip()]


def _split_markdown_blocks(text: str) -> list[tuple[str, str, bool]]:
    """Tách văn bản Markdown thành danh sách (section_title, block_text, is_atomic).

    - Theo dõi heading hiện tại để gắn vào đầu mỗi chunk.
    - Giữ nguyên bảng Markdown (is_atomic=True) và fenced code block (```...```).
    """
    lines = text.splitlines()
    blocks: list[tuple[str, str, bool]] = []
    current_section = ""
    buf: list[str] = []

    def _flush_buf(atomic: bool = False) -> None:
        if buf:
            content = "\n".join(buf).strip()
            if content:
                blocks.append((current_section, content, atomic))
            buf.clear()

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Fenced code block: giữ nguyên khối
        if stripped.startswith("```"):
            _flush_buf()
            code_lines = [line]
            i += 1
            while i < n:
                code_lines.append(lines[i])
                if lines[i].strip().startswith("```"):
                    i += 1
                    break
                i += 1
            blocks.append((current_section, "\n".join(code_lines).strip(), True))
            continue

        # Markdown heading: cập nhật tiêu đề mục hiện tại
        m_head = _MD_HEADING_RE.match(stripped)
        if m_head:
            _flush_buf()
            current_section = m_head.group(2).strip()
            blocks.append((current_section, stripped, False))
            i += 1
            continue

        # Markdown table: gom toàn bộ các dòng liên tiếp dạng | ... |
        if _TABLE_ROW_RE.match(line):
            _flush_buf()
            table_lines = [line]
            i += 1
            while i < n and _TABLE_ROW_RE.match(lines[i]):
                table_lines.append(lines[i])
                i += 1
            blocks.append((current_section, "\n".join(table_lines).strip(), True))
            continue

        # Dòng trống -> kết thúc đoạn văn
        if not stripped:
            _flush_buf()
            i += 1
            continue

        buf.append(line)
        i += 1

    _flush_buf()
    return blocks


def _split_code_blocks(text: str) -> list[tuple[str, str, bool]]:
    """Tách mã nguồn theo ranh giới hàm/class để giữ trọn ngữ cảnh logic."""
    lines = text.splitlines()
    blocks: list[tuple[str, str, bool]] = []
    cur_lines: list[str] = []
    cur_symbol = "Đầu tệp / Imports"

    def _flush() -> None:
        if cur_lines:
            body = "\n".join(cur_lines).strip()
            if body:
                blocks.append((cur_symbol, body, True))
            cur_lines.clear()

    for line in lines:
        is_top_level = bool(line) and not line[0].isspace()
        if is_top_level and _CODE_BLOCK_START_RE.match(line.strip()):
            _flush()
            cur_symbol = line.strip().rstrip(":{ ").strip()
        cur_lines.append(line)
    _flush()
    return blocks


def _chunk_text(
    text: str,
    target_words: int = CHUNK_TARGET_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
    doc_name: str = "",
    is_code: bool = False,
) -> list[str]:
    """Chunking theo cấu trúc tài liệu (heading, bảng, hàm/class code) + gắn header nguồn."""
    cleaned = text.strip()
    if not cleaned:
        return []

    blocks = _split_code_blocks(cleaned) if is_code else _split_markdown_blocks(cleaned)
    if not blocks:
        return []

    chunks: list[str] = []
    cur_section = blocks[0][0]
    cur_parts: list[str] = []
    cur_words = 0

    def _emit_chunk(section: str, parts: list[str]) -> None:
        body = "\n\n".join(p for p in parts if p.strip()).strip()
        if not body:
            return
        header = _format_chunk_header(doc_name=doc_name, section=section)
        chunks.append(f"{header}{body}")

    def _split_long_block(block_text: str, section: str) -> list[str]:
        b_lines = block_text.splitlines()
        if b_lines and _TABLE_ROW_RE.match(b_lines[0]):
            return _split_large_table(b_lines, max(target_words, int(target_words * 1.2)))
        words = block_text.split()
        step = max(50, target_words - overlap)
        out: list[str] = []
        for start in range(0, len(words), step):
            piece = " ".join(words[start : start + target_words]).strip()
            if piece:
                out.append(piece)
        return out

    for sec, block_text, is_atomic in blocks:
        b_words = len(block_text.split())
        if b_words == 0:
            continue

        # Đổi mục heading lớn khi đã tích lũy đủ nội dung -> ngắt chunk sạch theo cấu trúc
        if sec != cur_section and cur_parts and cur_words >= max(60, int(target_words * 0.35)):
            _emit_chunk(cur_section, cur_parts)
            cur_parts = []
            cur_words = 0
            cur_section = sec
        elif not cur_parts:
            cur_section = sec

        # Bảng/hàm code vừa phải -> giữ nguyên không cắt giữa chừng
        atomic_limit = int(target_words * 1.6) if is_atomic else int(target_words * 1.3)
        if b_words > atomic_limit:
            if cur_parts:
                _emit_chunk(cur_section, cur_parts)
                cur_parts = []
                cur_words = 0
            for piece in _split_long_block(block_text, sec):
                _emit_chunk(sec, [piece])
            cur_section = sec
            continue

        if cur_parts and cur_words + b_words > target_words:
            # Nếu block là bảng/code atomic mà vượt target nhưng không vượt atomic_limit,
            # flush chunk trước rồi giữ nguyên block trong chunk mới.
            joined_prev = "\n\n".join(cur_parts)
            _emit_chunk(cur_section, cur_parts)
            cur_parts = []
            cur_words = 0
            if not is_atomic and overlap > 0 and sec == cur_section:
                tail_tokens = joined_prev.split()[-overlap:]
                if tail_tokens:
                    tail_str = " ".join(tail_tokens)
                    cur_parts.append(tail_str)
                    cur_words = len(tail_tokens)
            cur_section = sec

        cur_parts.append(block_text)
        cur_words += b_words

    if cur_parts:
        _emit_chunk(cur_section, cur_parts)

    return chunks


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _normalize_cache_metadata(cache_dir: Path) -> int:
    """Chuẩn hóa dấu '\\' của Windows thành '/' trong các tệp files_metadata.json để fastembed chạy 100% offline trên Linux."""
    fixed_count = 0
    if not cache_dir.exists():
        return 0
    for meta_path in cache_dir.glob("*/files_metadata.json"):
        try:
            raw = meta_path.read_text(encoding="utf-8")
            if "\\" not in raw:
                continue
            data = json.loads(raw)
            if not isinstance(data, dict):
                continue
            changed = False
            normalized: dict[str, Any] = {}
            for k, v in data.items():
                new_k = k.replace("\\", "/") if isinstance(k, str) else k
                if new_k != k:
                    changed = True
                normalized[new_k] = v
            if changed:
                meta_path.write_text(json.dumps(normalized, ensure_ascii=False), encoding="utf-8")
                fixed_count += 1
        except Exception as exc:
            logger.warning("Không thể chuẩn hóa metadata cache %s: %s", meta_path, exc)
    return fixed_count


def _has_local_onnx_model(cache_dir: Path, model_name: str) -> bool:
    """Kiểm tra đã có tệp ONNX của model trên ổ cứng cục bộ hay chưa."""
    if not cache_dir.exists():
        return False
    hf_dir = cache_dir / f"models--{model_name.replace('/', '--')}"
    snapshots_dir = hf_dir / "snapshots"
    if snapshots_dir.exists() and any(snapshots_dir.rglob("*.onnx")):
        return True
    # Dự phòng trường hợp thư mục model được giải nén trực tiếp theo tên rút gọn
    short_name = model_name.split("/")[-1].lower()
    for sub in cache_dir.iterdir():
        if sub.is_dir() and short_name in sub.name.lower():
            if any(sub.rglob("*.onnx")):
                return True
    return False


def _build_fts5_query(tokens: list[str], max_terms: int = 24) -> str:
    """Tạo chuỗi truy vấn FTS5 an toàn (OR các từ khóa đã trích xuất)."""
    seen: set[str] = set()
    terms: list[str] = []
    for tok in tokens:
        clean = tok.replace('"', "").strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        terms.append(f'"{clean}"')
        if len(terms) >= max_terms:
            break
    return " OR ".join(terms)


def _register_custom_embed_model(model_name: str) -> None:
    """Đăng ký intfloat/multilingual-e5-small vào fastembed nếu chưa có trong danh sách mặc định."""
    if model_name != "intfloat/multilingual-e5-small":
        return
    try:
        from fastembed import TextEmbedding  # type: ignore
        from fastembed.common.model_description import ModelSource, PoolingType  # type: ignore

        supported = {m["model"].lower() for m in TextEmbedding.list_supported_models()}
        if model_name.lower() in supported:
            return
        TextEmbedding.add_custom_model(
            model=model_name,
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=ModelSource(hf=model_name),
            dim=EMBED_MODEL_DIM,
            model_file="onnx/model.onnx",
            description="Multilingual E5 Small (512 tokens, 100+ languages, ONNX CPU)",
            size_in_gb=0.47,
        )
    except Exception:
        pass


class LocalKnowledgeRAG:
    """Kho tri thức dài hạn (Local Hybrid RAG v3) chạy 100% trên CPU/ONNX + SQLite FTS5 (0 MB GPU VRAM).

    - Model nhúng mặc định: `intfloat/multilingual-e5-small` (512 tokens, offline `local_files_only=True`).
    - Chunking theo cấu trúc tài liệu (Markdown heading, bảng biểu, hàm/class code) ~250-300 từ + header nguồn.
    - Hybrid Retrieval tốc độ cao: SQLite FTS5 (BM25 tầng C) + Ma trận NumPy float32 trên RAM (`matrix @ query_vec`)
      -> RRF + Reranker CPU offline (`BAAI/bge-reranker-v2-m3-int8`).
    - Tự động phát hiện thay đổi model embedding / schema chunking để rebuild `.rag_index.sqlite` sạch sẽ.
    """

    def __init__(
        self,
        project_root: Path,
        enable_dense: bool = True,
        enable_rerank: bool | None = None,
        embed_model_name: str = EMBED_MODEL_NAME,
        rerank_model_name: str = RERANK_MODEL_NAME,
        retry_cooldown_sec: float = MODEL_RETRY_COOLDOWN_SEC,
    ) -> None:
        self.project_root = project_root.resolve()
        self.knowledge_dir = (self.project_root / "workspace" / "knowledge").resolve()
        self.embed_cache_dir = (self.project_root / "models" / "embeddings").resolve()
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.embed_cache_dir.mkdir(parents=True, exist_ok=True)

        self.db_path = self.knowledge_dir / ".rag_index.sqlite"
        self.embed_model_name = embed_model_name
        self.rerank_model_name = rerank_model_name
        self.enable_dense = enable_dense
        self.enable_rerank = enable_dense if enable_rerank is None else enable_rerank
        self._retry_cooldown_sec = max(0.0, float(retry_cooldown_sec))

        self._embedder: Any = None
        self._embed_last_failed_at: float = 0.0
        self._reranker: Any = None
        self._rerank_last_failed_at: float = 0.0
        self._lock = threading.Lock()
        self._vec_lock = threading.Lock()
        self._vec_cache_valid = False
        self._vec_ids: np.ndarray = np.empty(0, dtype=np.int64)
        self._vec_matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.rebuilt_on_init = False
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _invalidate_vector_cache(self) -> None:
        with self._vec_lock:
            self._vec_cache_valid = False
            self._vec_ids = np.empty(0, dtype=np.int64)
            self._vec_matrix = np.empty((0, 0), dtype=np.float32)

    def _ensure_vector_cache(self) -> tuple[np.ndarray, np.ndarray]:
        """Nạp và giữ ma trận NumPy float32 đã chuẩn hóa của các vector trong RAM (chỉ nạp lại khi dữ liệu thay đổi)."""
        with self._vec_lock:
            if self._vec_cache_valid:
                return self._vec_ids, self._vec_matrix

            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT id, embedding FROM chunks WHERE embedding IS NOT NULL ORDER BY id"
                ).fetchall()

            ids_list: list[int] = []
            vecs_list: list[np.ndarray] = []
            expected_dim: int | None = None
            for r in rows:
                blob = r["embedding"]
                if not blob:
                    continue
                arr = np.frombuffer(blob, dtype=np.float32)
                if arr.size == 0:
                    continue
                if expected_dim is None:
                    expected_dim = arr.size
                elif arr.size != expected_dim:
                    continue
                norm = float(np.linalg.norm(arr))
                if norm > 1e-12 and abs(norm - 1.0) > 1e-3:
                    arr = arr / norm
                ids_list.append(int(r["id"]))
                vecs_list.append(arr)

            if vecs_list:
                self._vec_ids = np.asarray(ids_list, dtype=np.int64)
                self._vec_matrix = np.vstack(vecs_list).astype(np.float32, copy=False)
            else:
                self._vec_ids = np.empty(0, dtype=np.int64)
                self._vec_matrix = np.empty((0, 0), dtype=np.float32)

            self._vec_cache_valid = True
            return self._vec_ids, self._vec_matrix

    def _init_db(self) -> None:
        need_rebuild = False
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS index_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS documents (
                    doc_name TEXT PRIMARY KEY,
                    sha256 TEXT NOT NULL,
                    size_kb REAL NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    indexed_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_name TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    tokens_json TEXT NOT NULL,
                    embedding BLOB,
                    FOREIGN KEY(doc_name) REFERENCES documents(doc_name) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_name);
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    content,
                    tokenize='unicode61'
                );
                """
            )
            meta = {
                row["key"]: row["value"]
                for row in conn.execute("SELECT key, value FROM index_meta").fetchall()
            }
            doc_count = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])

            stored_model = meta.get("embed_model")
            stored_chunk_ver = meta.get("chunk_version")
            if (
                (stored_model is not None and stored_model != self.embed_model_name)
                or (stored_chunk_ver is not None and stored_chunk_ver != CHUNK_SCHEMA_VERSION)
                or (stored_model is None and doc_count > 0)
            ):
                need_rebuild = True
                conn.execute("DELETE FROM chunks_fts")
                conn.execute("DELETE FROM chunks")
                conn.execute("DELETE FROM documents")

            conn.execute(
                "INSERT OR REPLACE INTO index_meta(key, value) VALUES (?, ?)",
                ("embed_model", self.embed_model_name),
            )
            conn.execute(
                "INSERT OR REPLACE INTO index_meta(key, value) VALUES (?, ?)",
                ("chunk_version", CHUNK_SCHEMA_VERSION),
            )

        if need_rebuild:
            self._invalidate_vector_cache()
            self.rebuilt_on_init = True
            self.sync_folder()

    def get_index_meta(self) -> dict[str, str]:
        with self._connect() as conn:
            return {
                row["key"]: row["value"]
                for row in conn.execute("SELECT key, value FROM index_meta").fetchall()
            }

    def rebuild_index(self) -> list[dict[str, Any]]:
        """Xóa sạch chỉ mục cũ và lập chỉ mục lại toàn bộ tài liệu trong workspace/knowledge/."""
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM chunks_fts")
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM documents")
            conn.execute(
                "INSERT OR REPLACE INTO index_meta(key, value) VALUES (?, ?)",
                ("embed_model", self.embed_model_name),
            )
            conn.execute(
                "INSERT OR REPLACE INTO index_meta(key, value) VALUES (?, ?)",
                ("chunk_version", CHUNK_SCHEMA_VERSION),
            )
        self._invalidate_vector_cache()
        return self.sync_folder()

    def _get_embedder(self) -> Any:
        if not self.enable_dense:
            return None
        if self._embedder is not None:
            return self._embedder
        if (
            self._embed_last_failed_at > 0.0
            and (time.monotonic() - self._embed_last_failed_at) < self._retry_cooldown_sec
        ):
            return None
        try:
            from fastembed import TextEmbedding  # type: ignore

            _normalize_cache_metadata(self.embed_cache_dir)
            _register_custom_embed_model(self.embed_model_name)
            has_local = _has_local_onnx_model(self.embed_cache_dir, self.embed_model_name)

            if has_local:
                try:
                    self._embedder = TextEmbedding(
                        model_name=self.embed_model_name,
                        cache_dir=str(self.embed_cache_dir),
                        providers=["CPUExecutionProvider"],
                        local_files_only=True,
                    )
                    self._embed_last_failed_at = 0.0
                    return self._embedder
                except Exception as local_exc:
                    logger.warning(
                        "Nạp offline model embedding %s thất bại (%s), đang tự fallback tải mạng...",
                        self.embed_model_name,
                        local_exc,
                    )

            self._embedder = TextEmbedding(
                model_name=self.embed_model_name,
                cache_dir=str(self.embed_cache_dir),
                providers=["CPUExecutionProvider"],
                local_files_only=False,
            )
            self._embed_last_failed_at = 0.0
            return self._embedder
        except Exception as exc:
            self._embed_last_failed_at = time.monotonic()
            logger.warning(
                "Không thể nạp model embedding %s (sẽ tự thử lại sau %.0fs): %s",
                self.embed_model_name,
                self._retry_cooldown_sec,
                exc,
            )
            return None

    def _get_reranker(self) -> Any:
        if not self.enable_rerank:
            return None
        if self._reranker is not None:
            return self._reranker
        if (
            self._rerank_last_failed_at > 0.0
            and (time.monotonic() - self._rerank_last_failed_at) < self._retry_cooldown_sec
        ):
            return None
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder  # type: ignore

            _normalize_cache_metadata(self.embed_cache_dir)
            has_local = _has_local_onnx_model(self.embed_cache_dir, self.rerank_model_name)

            if has_local:
                try:
                    self._reranker = TextCrossEncoder(
                        model_name=self.rerank_model_name,
                        cache_dir=str(self.embed_cache_dir),
                        providers=["CPUExecutionProvider"],
                        local_files_only=True,
                    )
                    self._rerank_last_failed_at = 0.0
                    return self._reranker
                except Exception as local_exc:
                    logger.warning(
                        "Nạp offline model reranker %s thất bại (%s), đang tự fallback tải mạng...",
                        self.rerank_model_name,
                        local_exc,
                    )

            self._reranker = TextCrossEncoder(
                model_name=self.rerank_model_name,
                cache_dir=str(self.embed_cache_dir),
                providers=["CPUExecutionProvider"],
                local_files_only=False,
            )
            self._rerank_last_failed_at = 0.0
            return self._reranker
        except Exception as exc:
            self._rerank_last_failed_at = time.monotonic()
            logger.warning(
                "Không thể nạp model reranker %s (sẽ tự thử lại sau %.0fs): %s",
                self.rerank_model_name,
                self._retry_cooldown_sec,
                exc,
            )
            return None

    def _prepare_texts_for_embed(self, texts: list[str], is_query: bool) -> list[str]:
        if not _is_e5_model(self.embed_model_name):
            return texts
        prefix = EMBED_QUERY_PREFIX if is_query else EMBED_PASSAGE_PREFIX
        return [t if t.startswith(prefix) else f"{prefix}{t}" for t in texts]

    def _encode_texts(self, texts: list[str], is_query: bool = False) -> list[bytes | None]:
        if not texts:
            return []
        embedder = self._get_embedder()
        if embedder is None:
            return [None] * len(texts)
        try:
            prepared = self._prepare_texts_for_embed(texts, is_query=is_query)
            vecs = list(embedder.embed(prepared))
            out: list[bytes | None] = []
            for v in vecs:
                arr = np.asarray(v, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                if norm > 0:
                    arr = arr / norm
                out.append(arr.tobytes())
            return out
        except Exception:
            return [None] * len(texts)

    def _rerank_candidates(
        self,
        query_text: str,
        hits: list[KnowledgeHit],
        min_rerank_prob: float = DEFAULT_MIN_RERANK_PROB,
    ) -> list[KnowledgeHit]:
        if not hits:
            return []
        reranker = self._get_reranker()
        if reranker is None:
            return hits
        try:
            docs = [h.content for h in hits]
            raw_scores = list(reranker.rerank(query_text, docs))
            reranked: list[KnowledgeHit] = []
            for h, raw_sc in zip(hits, raw_scores):
                prob = _sigmoid(float(raw_sc))
                if prob >= min_rerank_prob:
                    h.rerank_score = round(prob, 4)
                    reranked.append(h)
            reranked.sort(key=lambda x: x.rerank_score if x.rerank_score is not None else x.score, reverse=True)
            return reranked
        except Exception:
            return hits

    @staticmethod
    def extract_text_from_file(file_path: Path) -> str:
        ext = file_path.suffix.lower()
        if ext in {".txt", ".md", ".py", ".js", ".ts", ".json", ".yaml", ".yml", ".csv", ".html"}:
            if ext == ".csv":
                try:
                    import pandas as pd  # type: ignore

                    df = pd.read_csv(file_path)
                    return (
                        f"# Bảng CSV {file_path.name} ({len(df)} dòng, cột: {', '.join(map(str, df.columns))})\n\n"
                        + df.head(200).to_csv(index=False)
                    )
                except Exception:
                    pass
            return file_path.read_text(encoding="utf-8", errors="replace")

        if ext in {".xlsx", ".xls"}:
            try:
                import pandas as pd  # type: ignore

                sheets = pd.read_excel(file_path, sheet_name=None)
                parts = []
                for s_name, df in sheets.items():
                    parts.append(
                        f"## Sheet: {s_name} ({len(df)} dòng, cột: {', '.join(map(str, df.columns))})\n"
                        + df.head(150).to_csv(index=False)
                    )
                return "\n\n".join(parts)
            except Exception:
                pass

        if ext in IMAGE_EXTENSIONS:
            ocr_text = ocr_image_file(file_path)
            if ocr_text:
                return f"# Nội dung ảnh (OCR CPU — 0 MB VRAM): {file_path.name}\n\n{ocr_text}"
            return ""

        if ext == ".pdf":
            pdf_text = extract_pdf_text_with_ocr(file_path)
            if pdf_text:
                return pdf_text

        try:
            from markitdown import MarkItDown  # type: ignore

            res = MarkItDown().convert(str(file_path))
            return res.text_content or ""
        except Exception:
            return file_path.read_text(encoding="utf-8", errors="replace")

    def ingest_bytes(self, raw_filename: str, data: bytes) -> dict[str, Any]:
        clean_name = Path(raw_filename).name.strip()
        clean_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", clean_name)
        if not clean_name or clean_name.startswith("."):
            raise ValueError("Tên tệp tri thức không hợp lệ.")
        target = (self.knowledge_dir / clean_name).resolve()
        if not target.is_relative_to(self.knowledge_dir):
            raise PermissionError("Đường dẫn nằm ngoài thư mục kho tri thức.")
        target.write_bytes(data)
        return self.ingest_file(target)

    def ingest_file(self, file_path: Path) -> dict[str, Any]:
        resolved = file_path.resolve()
        if not resolved.is_relative_to(self.knowledge_dir):
            raise PermissionError("Chỉ lập chỉ mục tệp bên trong workspace/knowledge.")
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp: {resolved}")

        raw_bytes = resolved.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        size_kb = round(len(raw_bytes) / 1024, 1)
        doc_name = resolved.name
        is_code = resolved.suffix.lower() in _CODE_EXTS

        with self._lock:
            with self._connect() as conn:
                existing = conn.execute(
                    "SELECT sha256, chunk_count FROM documents WHERE doc_name = ?",
                    (doc_name,),
                ).fetchone()
                if existing and existing["sha256"] == sha:
                    return {
                        "doc_name": doc_name,
                        "size_kb": size_kb,
                        "chunk_count": int(existing["chunk_count"]),
                        "cached": True,
                    }

            text = self.extract_text_from_file(resolved).strip()
            chunks = _chunk_text(text, doc_name=doc_name, is_code=is_code) if text else []
            embeddings = self._encode_texts(chunks, is_query=False) if chunks else []

            with self._connect() as conn:
                conn.execute(
                    "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_name = ?)",
                    (doc_name,),
                )
                conn.execute("DELETE FROM chunks WHERE doc_name = ?", (doc_name,))
                conn.execute("DELETE FROM documents WHERE doc_name = ?", (doc_name,))
                conn.execute(
                    "INSERT INTO documents(doc_name, sha256, size_kb, chunk_count, indexed_at) VALUES (?, ?, ?, ?, ?)",
                    (doc_name, sha, size_kb, len(chunks), time.time()),
                )
                for idx, ch_text in enumerate(chunks):
                    toks = _tokenize_vi(ch_text)
                    emb_blob = embeddings[idx] if idx < len(embeddings) else None
                    cur = conn.execute(
                        "INSERT INTO chunks(doc_name, chunk_index, content, tokens_json, embedding) VALUES (?, ?, ?, ?, ?)",
                        (doc_name, idx + 1, ch_text, json.dumps(toks, ensure_ascii=False), emb_blob),
                    )
                    conn.execute(
                        "INSERT INTO chunks_fts(rowid, content) VALUES (?, ?)",
                        (cur.lastrowid, ch_text),
                    )
            self._invalidate_vector_cache()

        return {
            "doc_name": doc_name,
            "size_kb": size_kb,
            "chunk_count": len(chunks),
            "cached": False,
        }

    def sync_folder(self) -> list[dict[str, Any]]:
        """Tự động lập chỉ mục mọi tệp người dùng chép trực tiếp vào workspace/knowledge/."""
        if not self.knowledge_dir.exists():
            return []
        disk_files = {
            p.name: p
            for p in self.knowledge_dir.iterdir()
            if p.is_file() and not p.name.startswith(".")
        }
        removed_any = False
        with self._connect() as conn:
            db_docs = {row["doc_name"] for row in conn.execute("SELECT doc_name FROM documents").fetchall()}
            removed = db_docs - set(disk_files.keys())
            for r_name in removed:
                conn.execute(
                    "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_name = ?)",
                    (r_name,),
                )
                conn.execute("DELETE FROM chunks WHERE doc_name = ?", (r_name,))
                conn.execute("DELETE FROM documents WHERE doc_name = ?", (r_name,))
                removed_any = True
        if removed_any:
            self._invalidate_vector_cache()

        for f_path in disk_files.values():
            try:
                self.ingest_file(f_path)
            except Exception:
                continue
        return self.list_documents()

    def remove_document(self, doc_name: str) -> list[dict[str, Any]]:
        clean = Path(doc_name).name
        target = (self.knowledge_dir / clean).resolve()
        if target.is_relative_to(self.knowledge_dir) and target.exists():
            target.unlink()
        with self._lock, self._connect() as conn:
            conn.execute(
                "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_name = ?)",
                (clean,),
            )
            conn.execute("DELETE FROM chunks WHERE doc_name = ?", (clean,))
            conn.execute("DELETE FROM documents WHERE doc_name = ?", (clean,))
        self._invalidate_vector_cache()
        return self.list_documents()

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_name, size_kb, chunk_count, indexed_at FROM documents ORDER BY indexed_at DESC"
            ).fetchall()
        return [
            {
                "doc_name": r["doc_name"],
                "size_kb": r["size_kb"],
                "chunk_count": r["chunk_count"],
                "indexed_at": r["indexed_at"],
            }
            for r in rows
        ]

    def query(
        self,
        query_text: str,
        top_k: int = 4,
        min_score: float = DEFAULT_MIN_RRF_SCORE,
        min_bm25_score: float = DEFAULT_MIN_BM25_SCORE,
        min_dense_score: float = DEFAULT_MIN_DENSE_SCORE,
        min_rerank_prob: float = DEFAULT_MIN_RERANK_PROB,
    ) -> list[KnowledgeHit]:
        """Truy xuất Hybrid v3: SQLite FTS5 (BM25 tầng C) + Ma trận Vector trên RAM (`matrix @ q_vec`) + Reranker CPU."""
        q_clean = query_text.strip()
        if not q_clean:
            return []

        candidate_k = max(top_k * 3, 10) if self.enable_rerank else top_k
        pool_k = max(candidate_k * 3, 40)

        with self._connect() as conn:
            n_docs = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            if n_docs == 0:
                return []

            # 1. Truy xuất BM25 tầng C qua SQLite FTS5
            bm25_ranked_ids: list[int] = []
            q_tokens = _tokenize_vi(q_clean)
            fts_query = _build_fts5_query(q_tokens)
            if fts_query:
                try:
                    fts_rows = conn.execute(
                        "SELECT rowid AS chunk_id, bm25(chunks_fts) AS raw_bm25 "
                        "FROM chunks_fts WHERE chunks_fts MATCH ? "
                        "ORDER BY raw_bm25 LIMIT ?",
                        (fts_query, pool_k),
                    ).fetchall()
                    for r in fts_rows:
                        cid = int(r["chunk_id"])
                        pos_score = -float(r["raw_bm25"])
                        # Khi kho chỉ có 1-2 chunk, SQLite FTS5 kẹp IDF xuống ~1e-6;
                        # vẫn giữ các đoạn đã khớp MATCH nếu đạt ngưỡng BM25 hoặc kho rất nhỏ.
                        if pos_score >= min_bm25_score or (n_docs <= 2 and pos_score > 0.0):
                            bm25_ranked_ids.append(cid)
                except sqlite3.OperationalError as exc:
                    logger.warning("Truy vấn FTS5 lỗi (%s), bỏ qua nhánh BM25.", exc)

        # 2. Truy xuất Dense Vector bằng nhân ma trận 1 phát trên RAM (matrix @ query_vec)
        dense_ranked_ids: list[int] = []
        vec_ids, vec_matrix = self._ensure_vector_cache()
        if vec_matrix.shape[0] > 0:
            q_emb_list = self._encode_texts([q_clean], is_query=True)
            if q_emb_list and q_emb_list[0] is not None:
                q_vec = np.frombuffer(q_emb_list[0], dtype=np.float32)
                if q_vec.shape[0] == vec_matrix.shape[1]:
                    dense_scores = vec_matrix @ q_vec
                    if dense_scores.size > 0 and float(np.max(dense_scores)) >= min_dense_score:
                        valid_mask = dense_scores >= min_dense_score
                        valid_indices = np.flatnonzero(valid_mask)
                        if valid_indices.size > 0:
                            valid_scores = dense_scores[valid_indices]
                            if valid_indices.size > pool_k:
                                part = np.argpartition(-valid_scores, pool_k - 1)[:pool_k]
                                top_local = part[np.argsort(-valid_scores[part])]
                            else:
                                top_local = np.argsort(-valid_scores)
                            dense_ranked_ids = [int(vec_ids[valid_indices[i]]) for i in top_local]

        # 3. Kết hợp Reciprocal Rank Fusion (RRF) trên tập ứng viên gọn
        rrf_scores: dict[int, float] = {}
        for rank, cid in enumerate(bm25_ranked_ids, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (40 + rank))
        for rank, cid in enumerate(dense_ranked_ids, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.15 / (40 + rank))

        if not rrf_scores:
            return []

        ranked_cids = sorted(
            ((cid, sc) for cid, sc in rrf_scores.items() if sc >= min_score),
            key=lambda item: item[1],
            reverse=True,
        )[:candidate_k]

        if not ranked_cids:
            return []

        # Chỉ đọc nội dung của đúng top candidate_k đoạn từ SQLite
        placeholders = ",".join("?" for _ in ranked_cids)
        target_ids = [cid for cid, _ in ranked_cids]
        with self._connect() as conn:
            chunk_rows = conn.execute(
                f"SELECT id, doc_name, chunk_index, content FROM chunks WHERE id IN ({placeholders})",
                target_ids,
            ).fetchall()
        row_map = {int(r["id"]): r for r in chunk_rows}

        candidates: list[KnowledgeHit] = []
        for cid, sc in ranked_cids:
            r = row_map.get(cid)
            if r is None:
                continue
            candidates.append(
                KnowledgeHit(
                    doc_name=r["doc_name"],
                    chunk_index=int(r["chunk_index"]),
                    content=r["content"],
                    score=round(float(sc), 4),
                )
            )

        if not candidates:
            return []

        # 4. Reranker nhẹ trên CPU (tự fallback về danh sách đã lọc ngưỡng nếu tắt/lỗi)
        final_hits = self._rerank_candidates(q_clean, candidates, min_rerank_prob=min_rerank_prob)
        return final_hits[:top_k]

    def format_rag_context(self, query_text: str, top_k: int = 3) -> str:
        hits = self.query(query_text, top_k=top_k)
        if not hits:
            return ""
        blocks = ["[TRI THỨC ĐÃ HỌC TỪ TÀI LIỆU CÁ NHÂN CỦA NGƯỜI DÙNG (ưu tiên bám sát và trích dẫn tên tệp)]:"]
        for h in hits:
            score_info = f"rerank={h.rerank_score:.2f}" if h.rerank_score is not None else f"score={h.score:.3f}"
            blocks.append(f"--- Nguồn: {h.doc_name} (Đoạn #{h.chunk_index}, {score_info}) ---\n{h.content}")
        return "\n\n".join(blocks)
