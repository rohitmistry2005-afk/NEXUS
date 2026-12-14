"""Layered security and format validation for uploaded documents."""

from __future__ import annotations

import codecs
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from backend.app.audio.audio_validator import AudioValidator
from backend.app.audio.contracts import SUPPORTED_AUDIO_EXTENSIONS
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    AudioValidationError,
    DocumentPageLimitExceededError,
    DocumentTooLargeError,
    EmptyDocumentError,
    EncryptedDocumentError,
    InvalidDocumentFormatError,
    UnsafeDocumentArchiveError,
    UnsupportedDocumentTypeError,
    UnsupportedEncodingError,
    VideoValidationError,
)
from backend.app.core.security import validate_upload_filename_safety
from backend.app.video.contracts import SUPPORTED_VIDEO_EXTENSIONS
from backend.app.video.video_validator import VideoValidator
from backend.app.vision.image_validator import SUPPORTED_IMAGE_EXTENSIONS, ImageValidator

SUPPORTED_EXTENSIONS: dict[str, tuple[str, str]] = {
    ".pdf": ("pdf", "application/pdf"),
    ".docx": (
        "docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ),
    ".txt": ("txt", "text/plain"),
    ".md": ("markdown", "text/markdown"),
    ".markdown": ("markdown", "text/markdown"),
    ".csv": ("csv", "text/csv"),
    ".tsv": ("tsv", "text/tab-separated-values"),
    ".xlsx": (
        "xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ),
    **{ext: ("image", mime) for ext, mime in SUPPORTED_IMAGE_EXTENSIONS.items()},
    **{ext: ("audio", mime) for ext, mime in SUPPORTED_AUDIO_EXTENSIONS.items()},
    **{ext: ("video", mime) for ext, mime in SUPPORTED_VIDEO_EXTENSIONS.items()},
}

_UNSAFE_ARCHIVE_SUFFIXES = {
    ".exe",
    ".dll",
    ".bat",
    ".cmd",
    ".ps1",
    ".vbs",
    ".js",
    ".scr",
    ".msi",
    ".com",
    ".pif",
    ".jar",
    ".sh",
}


@dataclass(frozen=True)
class ValidationReport:
    document_type: str
    canonical_media_type: str
    file_extension: str
    file_size_bytes: int
    detected_encoding: str | None = None
    page_count: int | None = None
    warnings: list[str] = field(default_factory=list)


class DocumentValidator:
    """Performs layered extension, size, signature, archive, encoding, and parser validation."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def max_bytes_for_type(self, document_type: str) -> int:
        mb_map = {
            "pdf": self._settings.max_pdf_size_mb,
            "docx": self._settings.max_docx_size_mb,
            "txt": self._settings.max_text_size_mb,
            "markdown": self._settings.max_text_size_mb,
            "image": self._settings.max_image_upload_mb,
            "csv": self._settings.max_csv_size_mb,
            "tsv": self._settings.max_csv_size_mb,
            "xlsx": self._settings.max_xlsx_size_mb,
            "audio": self._settings.max_audio_upload_mb,
            "video": self._settings.max_video_upload_mb,
        }
        return int(mb_map[document_type] * 1024 * 1024)

    def check_extension(self, filename: str) -> tuple[str, str, str]:
        if "\x00" in filename or any(ord(ch) < 32 for ch in filename):
            raise InvalidDocumentFormatError(
                "Filename contains forbidden control characters or null bytes."
            )
        if self._settings.strict_upload_filename_validation:
            validate_upload_filename_safety(filename)
        ext = Path(filename).suffix.lower()
        if ext in (".xlsm", ".xlsb"):
            raise UnsupportedDocumentTypeError(
                f"Macro-enabled or binary spreadsheet '{ext}' is rejected for security.",
                details={"extension": ext},
            )
        if ext not in SUPPORTED_EXTENSIONS:
            raise UnsupportedDocumentTypeError(
                f"Unsupported file extension '{ext or '(none)'}'.",
                details={"supported_extensions": sorted(SUPPORTED_EXTENSIONS.keys())},
            )
        doc_type, canonical_mime = SUPPORTED_EXTENSIONS[ext]
        if doc_type == "image" and not self._settings.vision_enabled:
            raise UnsupportedDocumentTypeError(
                "Image upload is disabled because NEXUS_VISION_ENABLED=false.",
                details={"extension": ext},
            )
        if doc_type in ("csv", "tsv", "xlsx") and not self._settings.structured_enabled:
            raise UnsupportedDocumentTypeError(
                "Structured spreadsheet upload is disabled because NEXUS_STRUCTURED_ENABLED=false.",
                details={"extension": ext},
            )
        if doc_type == "audio" and not self._settings.audio_enabled:
            raise UnsupportedDocumentTypeError(
                "Audio upload is disabled because NEXUS_AUDIO_ENABLED=false.",
                details={"extension": ext},
            )
        if doc_type == "video" and not self._settings.video_enabled:
            raise UnsupportedDocumentTypeError(
                "Video upload is disabled because NEXUS_VIDEO_ENABLED=false.",
                details={"extension": ext},
            )
        return ext, doc_type, canonical_mime

    def validate_file(
        self,
        file_path: Path,
        *,
        original_filename: str,
    ) -> ValidationReport:
        ext, doc_type, canonical_mime = self.check_extension(original_filename)
        if not file_path.exists() or not file_path.is_file():
            raise InvalidDocumentFormatError("Uploaded staging file is missing.")

        size_bytes = file_path.stat().st_size
        if size_bytes == 0:
            raise EmptyDocumentError("Uploaded file is empty (0 bytes).")

        max_bytes = self.max_bytes_for_type(doc_type)
        if size_bytes > max_bytes:
            raise DocumentTooLargeError(
                f"File exceeds maximum allowed size for {doc_type.upper()} ({max_bytes} bytes).",
                details={"file_size_bytes": size_bytes, "max_bytes": max_bytes},
            )

        if doc_type == "pdf":
            return self._validate_pdf(file_path, ext, canonical_mime, size_bytes)
        if doc_type == "docx":
            return self._validate_docx(file_path, ext, canonical_mime, size_bytes)
        if doc_type == "image":
            return self._validate_image(file_path, ext, canonical_mime, size_bytes)
        if doc_type == "audio":
            try:
                meta = AudioValidator(self._settings).validate_audio_file(
                    file_path, original_filename=original_filename
                )
            except AudioValidationError as exc:
                raise InvalidDocumentFormatError(exc.message, details=exc.details) from exc
            return ValidationReport(
                document_type="audio",
                canonical_media_type=meta.media_type or canonical_mime,
                file_extension=ext,
                file_size_bytes=size_bytes,
                page_count=1,
                warnings=meta.warnings,
            )
        if doc_type == "video":
            try:
                vmeta = VideoValidator(self._settings).validate_video_file(
                    file_path, original_filename=original_filename
                )
            except VideoValidationError as exc:
                raise InvalidDocumentFormatError(exc.message, details=exc.details) from exc
            return ValidationReport(
                document_type="video",
                canonical_media_type=vmeta.media_type or canonical_mime,
                file_extension=ext,
                file_size_bytes=size_bytes,
                page_count=1,
                warnings=vmeta.warnings,
            )
        if doc_type in ("csv", "tsv"):
            from backend.app.structured.csv_processor import decode_delimited_bytes

            _txt, enc = decode_delimited_bytes(file_path.read_bytes())
            return ValidationReport(
                document_type=doc_type,
                canonical_media_type=canonical_mime,
                file_extension=ext,
                file_size_bytes=size_bytes,
                detected_encoding=enc,
            )
        if doc_type == "xlsx":
            from backend.app.structured.excel_processor import validate_xlsx_archive

            warnings = validate_xlsx_archive(file_path, self._settings)
            return ValidationReport(
                document_type="xlsx",
                canonical_media_type=canonical_mime,
                file_extension=ext,
                file_size_bytes=size_bytes,
                warnings=warnings,
            )
        return self._validate_text(file_path, doc_type, ext, canonical_mime, size_bytes)

    def _validate_image(
        self, file_path: Path, ext: str, canonical_mime: str, size_bytes: int
    ) -> ValidationReport:
        info = ImageValidator(self._settings).validate_file(file_path, expected_extension=ext)
        return ValidationReport(
            document_type="image",
            canonical_media_type=info.media_type or canonical_mime,
            file_extension=ext,
            file_size_bytes=size_bytes,
            page_count=1,
        )

    def _validate_pdf(
        self, file_path: Path, ext: str, canonical_mime: str, size_bytes: int
    ) -> ValidationReport:
        with file_path.open("rb") as fh:
            header = fh.read(1024)
        if b"%PDF-" not in header:
            raise InvalidDocumentFormatError("File does not contain a valid PDF header signature.")

        doc = None
        try:
            doc = pymupdf.open(str(file_path))
            if doc.is_encrypted or doc.needs_pass:
                raise EncryptedDocumentError(
                    "Encrypted or password-protected PDF documents are not supported."
                )
            page_count = int(doc.page_count)
            if page_count <= 0:
                raise EmptyDocumentError("PDF contains zero pages.")
            if page_count > self._settings.max_pdf_pages:
                raise DocumentPageLimitExceededError(
                    f"PDF page count ({page_count}) exceeds limit "
                    f"({self._settings.max_pdf_pages}).",
                    details={"page_count": page_count, "max_pages": self._settings.max_pdf_pages},
                )
        except (EncryptedDocumentError, EmptyDocumentError, DocumentPageLimitExceededError):
            raise
        except Exception as exc:
            raise InvalidDocumentFormatError(
                "Malformed or unreadable PDF document.",
                details={"reason": exc.__class__.__name__},
            ) from exc
        finally:
            if doc is not None:
                doc.close()

        return ValidationReport(
            document_type="pdf",
            canonical_media_type=canonical_mime,
            file_extension=ext,
            file_size_bytes=size_bytes,
            page_count=page_count,
        )

    def _validate_docx(
        self, file_path: Path, ext: str, canonical_mime: str, size_bytes: int
    ) -> ValidationReport:
        with file_path.open("rb") as fh:
            magic = fh.read(4)
        if magic[:2] != b"PK":
            raise InvalidDocumentFormatError("DOCX file is not a valid ZIP-based Office container.")

        try:
            with zipfile.ZipFile(file_path, "r") as zf:
                infos = zf.infolist()
                if len(infos) > self._settings.docx_max_entries:
                    raise UnsafeDocumentArchiveError(
                        "DOCX archive entry count exceeds safety limit.",
                        details={
                            "entries": len(infos),
                            "max_entries": self._settings.docx_max_entries,
                        },
                    )

                names = {info.filename for info in infos}
                if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                    raise InvalidDocumentFormatError(
                        "Archive is missing required DOCX components "
                        "([Content_Types].xml / word/document.xml)."
                    )

                total_declared = 0
                total_observed = 0
                for info in infos:
                    entry_name = info.filename
                    norm_name = entry_name.replace("\\", "/")
                    if (
                        norm_name.startswith("/")
                        or ":" in norm_name
                        or ".." in Path(norm_name).parts
                    ):
                        raise UnsafeDocumentArchiveError(
                            "DOCX archive contains unsafe path traversal entry.",
                            details={"entry": entry_name},
                        )

                    lower_name = norm_name.lower()
                    if any(lower_name.endswith(s) for s in _UNSAFE_ARCHIVE_SUFFIXES) or (
                        "vbaproject.bin" in lower_name
                    ):
                        raise UnsafeDocumentArchiveError(
                            "DOCX archive contains prohibited executable or macro entry.",
                            details={"entry": entry_name},
                        )

                    if info.file_size > self._settings.docx_max_entry_bytes:
                        raise UnsafeDocumentArchiveError(
                            "DOCX entry exceeds maximum individual decompressed size.",
                            details={"entry": entry_name, "size_bytes": info.file_size},
                        )

                    total_declared += info.file_size
                    if total_declared > self._settings.docx_max_uncompressed_bytes:
                        raise UnsafeDocumentArchiveError(
                            "DOCX cumulative uncompressed size exceeds safety limit."
                        )

                    if info.compress_size > 0:
                        ratio = info.file_size / info.compress_size
                        if ratio > self._settings.docx_max_compression_ratio:
                            raise UnsafeDocumentArchiveError(
                                "DOCX archive compression ratio exceeds safety threshold.",
                                details={"entry": entry_name, "ratio": round(ratio, 2)},
                            )

                    # Read boundedly to verify actual decompressed size & reject XXE declarations
                    entry_bytes = 0
                    prefix_buf = bytearray()
                    with zf.open(info, "r") as member:
                        while True:
                            chunk = member.read(65536)
                            if not chunk:
                                break
                            if len(prefix_buf) < 2048:
                                prefix_buf.extend(chunk[: 2048 - len(prefix_buf)])
                            entry_bytes += len(chunk)
                            total_observed += len(chunk)
                            if entry_bytes > self._settings.docx_max_entry_bytes:
                                raise UnsafeDocumentArchiveError(
                                    "DOCX entry actual decompressed size exceeds limit."
                                )
                            if total_observed > self._settings.docx_max_uncompressed_bytes:
                                raise UnsafeDocumentArchiveError(
                                    "DOCX cumulative actual decompressed size exceeds limit."
                                )

                    if lower_name.endswith(".xml") or lower_name.endswith(".rels"):
                        header_text = bytes(prefix_buf).upper()
                        if b"<!ENTITY" in header_text or b"<!DOCTYPE" in header_text:
                            raise UnsafeDocumentArchiveError(
                                "DOCX XML entry contains prohibited DOCTYPE/ENTITY declaration."
                            )
        except (
            InvalidDocumentFormatError,
            UnsafeDocumentArchiveError,
        ):
            raise
        except zipfile.BadZipFile as exc:
            raise InvalidDocumentFormatError("Corrupted DOCX ZIP container.") from exc
        except Exception as exc:
            raise InvalidDocumentFormatError(
                "Malformed DOCX document.",
                details={"reason": exc.__class__.__name__},
            ) from exc

        return ValidationReport(
            document_type="docx",
            canonical_media_type=canonical_mime,
            file_extension=ext,
            file_size_bytes=size_bytes,
        )

    def _validate_text(
        self,
        file_path: Path,
        doc_type: str,
        ext: str,
        canonical_mime: str,
        size_bytes: int,
    ) -> ValidationReport:
        raw = file_path.read_bytes()
        decoded, encoding = decode_text_bytes(raw)
        if not decoded.strip():
            raise EmptyDocumentError("Text document contains no non-whitespace content.")
        return ValidationReport(
            document_type=doc_type,
            canonical_media_type=canonical_mime,
            file_extension=ext,
            file_size_bytes=size_bytes,
            detected_encoding=encoding,
        )


def decode_text_bytes(raw: bytes) -> tuple[str, str]:
    """Decode bounded text bytes strictly (UTF-8-BOM, UTF-16 BOM, UTF-8), rejecting binary."""
    if not raw:
        raise EmptyDocumentError("Text document is empty.")

    if raw.startswith(codecs.BOM_UTF8):
        try:
            text = raw.decode("utf-8-sig")
            if "\x00" in text:
                raise InvalidDocumentFormatError("Binary null bytes detected in text file.")
            return text, "utf-8-sig"
        except UnicodeDecodeError as exc:
            raise UnsupportedEncodingError("Malformed UTF-8 BOM text stream.") from exc

    if raw.startswith(codecs.BOM_UTF16_LE) or raw.startswith(codecs.BOM_UTF16_BE):
        try:
            text = raw.decode("utf-16")
            if "\x00" in text:
                raise InvalidDocumentFormatError("Binary null bytes detected in UTF-16 text file.")
            return text, "utf-16"
        except UnicodeDecodeError as exc:
            raise UnsupportedEncodingError("Malformed UTF-16 text stream.") from exc

    # Reject binary payloads disguised as .txt/.md
    if b"\x00" in raw:
        raise InvalidDocumentFormatError("Binary content detected in text document.")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UnsupportedEncodingError(
            "Unsupported or malformed text encoding; UTF-8 or UTF-16 with BOM is required."
        ) from exc

    # Heuristic check for non-text binary control bytes
    control_count = sum(1 for ch in text[:4096] if ord(ch) < 32 and ch not in "\n\r\t")
    if control_count > 8:
        raise InvalidDocumentFormatError("Binary control characters detected in text file.")

    return text, "utf-8"
