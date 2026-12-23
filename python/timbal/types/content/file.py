import base64
import email
import io
from pathlib import Path
from typing import Any, Literal, Self
from urllib.parse import unquote, urlparse

# `override` was introduced in Python 3.12; use `typing_extensions` for compatibility with older versions
try:
    from typing import override
except ImportError:
    from typing_extensions import override

from pydantic import PrivateAttr, model_validator

from ...errors import ImageProcessingError, PDFProcessingError
from ..file import File
from .base import BaseContent
from .text import TextContent


def _get_logger():
    import structlog
    return structlog.get_logger("timbal.types.content")


AVAILABLE_ENCODINGS = [
    "utf-8",
    "cp1252",
    "iso-8859-1",
    "utf-16",
]


def validate_pdf(pdf: File) -> None:
    """Validate that a PDF file can be opened.

    Raises:
        PDFProcessingError: If the PDF file is corrupted or cannot be opened.
    """
    try:
        import fitz
    except ImportError as e:
        raise ImportError(
            "pymupdf is required to read PDF files. "
            "Install it with: pip install 'timbal[documents]'"
        ) from e
    pdf.seek(0)
    try:
        doc = fitz.Document(stream=pdf.read())
        doc.close()
    except Exception as e:
        raise PDFProcessingError(f"Invalid or corrupted PDF file: {e}") from e
    finally:
        pdf.seek(0)  # Reset pointer for subsequent reads


_IMAGE_MAGIC: list[bytes] = [
    b"\xff\xd8\xff",        # JPEG
    b"\x89PNG\r\n\x1a\n",  # PNG
    b"GIF87a",              # GIF87a
    b"GIF89a",              # GIF89a
    b"BM",                  # BMP
    b"II\x2a\x00",         # TIFF (little-endian)
    b"MM\x00\x2a",         # TIFF (big-endian)
]


def validate_image(image: File) -> None:
    """Validate that an image file has a recognised header.

    Checks the file's magic bytes against known image format signatures.
    Catches empty files, wrong-extension files, and completely unrecognisable
    data before making an API call. Mid-file corruption is left to the LLM
    API to report.

    Raises:
        ImageProcessingError: If the file is empty or has an unrecognised header.
    """
    image.seek(0)
    try:
        header = image.read(16)
    finally:
        image.seek(0)

    if not header:
        raise ImageProcessingError("Image file is empty.")

    for magic in _IMAGE_MAGIC:
        if header.startswith(magic):
            return

    # WebP: "RIFF" at 0..4 and "WEBP" at 8..12
    if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return

    raise ImageProcessingError(
        "Unrecognised image format. "
        "Supported formats: JPEG, PNG, GIF, WebP, BMP, TIFF."
    )


def pdf_to_images(pdf: File, dpi: int = 200) -> list[File]:
    """Convert a PDF file to a list of images files.

    Raises:
        PDFProcessingError: If the PDF file is corrupted or cannot be opened.
    """
    import tempfile
    from pathlib import Path

    try:
        import fitz
    except ImportError as e:
        raise ImportError(
            "pymupdf is required to read PDF files. "
            "Install it with: pip install 'timbal[documents]'"
        ) from e
    pdf.seek(0)  # Ensure the pointer is at the start of the file
    try:
        doc = fitz.Document(stream=pdf.read())
    except Exception as e:
        # Catch all fitz/pymupdf errors (FileDataError, FzErrorFormat, etc.)
        raise PDFProcessingError(f"Failed to open PDF file: {e}") from e
    pages = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72))
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            tmp_path = Path(f.name)
        pix.save(tmp_path)
        pix_file = File(tmp_path)
        pages.append(pix_file)
    return pages


# Custom document properties are metadata, never cell values. Some writers emit entries
# openpyxl rejects (a property with no name), and that fails the whole workbook.
_XLSX_CUSTOM_PROPS = "docProps/custom.xml"


def _without_custom_props(data: bytes) -> bytes:
    import zipfile

    src = zipfile.ZipFile(io.BytesIO(data))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            if item.filename != _XLSX_CUSTOM_PROPS:
                dst.writestr(item, src.read(item.filename))
    return out.getvalue()


def _extract_xlsx_content(xlsx: File) -> str:
    import csv

    try:
        from openpyxl import load_workbook
    except ImportError as e:
        raise ImportError(
            "openpyxl is required to read Excel files. "
            "Install it with: pip install 'timbal[documents]'"
        ) from e

    data = xlsx.read()
    try:
        wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception:
        wb = load_workbook(io.BytesIO(_without_custom_props(data)), read_only=True, data_only=True)

    def sheet_csv(ws: Any) -> str:
        output = io.StringIO()
        writer = csv.writer(output)
        for row in ws.iter_rows(values_only=True):
            writer.writerow(["" if v is None else str(v) for v in row])
        return output.getvalue()

    sheets = wb.worksheets
    if len(sheets) == 1:
        return sheet_csv(sheets[0])
    return "\n".join(f"## Sheet: {ws.title}\n{sheet_csv(ws)}" for ws in sheets)


def _extract_docx_content(docx: File) -> str:
    try:
        from docx import Document
    except ImportError as e:
        raise ImportError(
            "python-docx is required to read Word documents. "
            "Install it with: pip install 'timbal[documents]'"
        ) from e

    doc = Document(io.BytesIO(docx.read()))
    text_content = []
    # Process document elements in order to maintain structure
    for element in doc.element.body:
        if element.tag.endswith("p"):
            paragraph = doc.paragraphs[len([e for e in doc.element.body[:doc.element.body.index(element)] if e.tag.endswith("p")])]
            if paragraph.text.strip():
                text_content.append(paragraph.text.strip())
        elif element.tag.endswith("tbl"):
            table = doc.tables[len([e for e in doc.element.body[:doc.element.body.index(element)] if e.tag.endswith('tbl')])]
            table_content = []
            for row in table.rows:
                row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_text:
                    table_content.append(",".join(row_text))
            text_content.append("\n".join(table_content))
    text_content = "\n".join(text_content)
    return text_content


def _attachment_text(extract: Any, file: File, kind: str) -> str:
    """The extracted text of a document attachment, or a FILE ERROR note for the model when it cannot be read."""
    try:
        return extract(file)
    except ImportError:
        raise
    except Exception as e:
        _get_logger().warning(
            "attachment_extraction_error",
            kind=kind,
            error=str(e),
            file=str(file),
            description="Attachment could not be read, returning error message to LLM",
        )
        return (
            f"[FILE ERROR: The {kind} could not be read. The file may be corrupted or use features "
            f"the reader does not support. Original error: {e}]"
        )


def _extract_email_body(raw_email_content: str) -> str:
    """Extract only the body content from an EML email, excluding headers and metadata."""
    msg = email.message_from_string(raw_email_content)

    # Extract body text, preferring plain text over HTML
    body = ""

    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            if content_type == "text/plain":
                payload = part.get_payload(decode=True)
                if payload:
                    try:
                        body = payload.decode(part.get_content_charset() or 'utf-8')
                        break  # Prefer plain text
                    except (UnicodeDecodeError, LookupError):
                        for encoding in AVAILABLE_ENCODINGS:
                            try:
                                body = payload.decode(encoding)
                                break
                            except UnicodeDecodeError:
                                continue
            elif content_type == "text/html" and not body:
                # Fallback to HTML if no plain text found
                payload = part.get_payload(decode=True)
                if payload:
                    try:
                        body = payload.decode(part.get_content_charset() or 'utf-8')
                    except (UnicodeDecodeError, LookupError):
                        for encoding in AVAILABLE_ENCODINGS:
                            try:
                                body = payload.decode(encoding)
                                break
                            except UnicodeDecodeError:
                                continue
    else:
        # Single part message
        payload = msg.get_payload(decode=True)
        if payload:
            try:
                body = payload.decode(msg.get_content_charset() or 'utf-8')
            except (UnicodeDecodeError, LookupError):
                for encoding in AVAILABLE_ENCODINGS:
                    try:
                        body = payload.decode(encoding)
                        break
                    except UnicodeDecodeError:
                        continue

    return body.strip() if body else ""


def _extract_email_attachments(raw_email_content: str) -> list[dict[str, Any]]:
    """Extract attachments from an EML email."""
    msg = email.message_from_string(raw_email_content)
    attachments = []

    if msg.is_multipart():
        for part in msg.walk():
            # Skip the main message part
            if part.get_content_maintype() == 'multipart':
                continue

            # Check if this part has a filename (attachment)
            filename = part.get_filename()
            if filename:
                content_type = part.get_content_type()
                payload = part.get_payload(decode=True)
                content_id = part.get('Content-ID')

                if payload:
                    # Create a temporary file-like object for the attachment
                    attachment_data = {
                        'filename': filename,
                        'content_type': content_type,
                        'data': payload,
                        'size': len(payload)
                    }
                    if content_id:
                        # Remove angle brackets from Content-ID
                        attachment_data['content_id'] = content_id.strip('<>')
                    attachments.append(attachment_data)

    return attachments


def _safe_file_name(file: File) -> str | None:
    """Best-effort filename extraction from a File without triggering the fetcher.

    Reading ``file.name`` directly goes through ``File.__wrapped__``, which loads
    the file (disk read for local paths, network round-trip for URLs). This walks
    the source metadata instead so construction stays cheap.
    """
    scheme = object.__getattribute__(file, "__source_scheme__")
    source = object.__getattribute__(file, "__source__")

    if scheme == "local_path":
        return Path(source).name or None

    if scheme == "url":
        path = urlparse(source).path
        name = path.rsplit("/", 1)[-1] if "/" in path else path
        return unquote(name) or None

    if scheme == "bytes":
        fileobj = object.__getattribute__(file, "__fileobj__")
        return getattr(fileobj, "name", None)

    return None


def _responses_audio_type(mime: str, data: bytes) -> str:
    """Choose the canonical audio type for an inline Responses attachment."""
    # File extensions and HTTP servers can label audio-only recordings as generic containers.
    # Check the track headers before treating an ambiguous WebM or Ogg file as audio.
    if mime in {"video/webm", "application/ogg"}:
        header = data[:65536]
        if mime == "video/webm":
            audio = (b"A_OPUS", b"A_VORBIS")
            video = (b"V_VP8", b"V_VP9", b"V_AV1")
            media_type = "audio/webm"
        else:
            audio = (b"OpusHead", b"\x01vorbis", b"\x7fFLAC", b"Speex   ")
            video = (b"\x80theora", b"BBCD")
            media_type = "audio/ogg"
        if any(codec in header for codec in video) or not any(codec in header for codec in audio):
            raise ValueError(f"Expected an audio-only recording, got video or unknown tracks in {mime}")
        return media_type

    media_type = {
        "audio/x-wav": "audio/wav",
        "audio/mp3": "audio/mpeg",
        "audio/mp4a-latm": "audio/mp4",
        "audio/x-m4a": "audio/mp4",
    }.get(mime, mime)
    if media_type not in {"audio/wav", "audio/mpeg", "audio/mp4", "audio/webm", "audio/ogg"}:
        raise ValueError(f"Unsupported audio format: {mime}")
    return media_type


class FileContent(BaseContent):
    """File content type for chat messages."""
    type: Literal["file"] = "file"
    file: File
    name: str | None = None
    _cached_openai_responses_input: Any | None = PrivateAttr(default=None)
    _cached_openai_chat_completions_input: Any | None = PrivateAttr(default=None)
    _cached_anthropic_input: Any | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _default_name(self) -> Self:
        if self.name is None:
            self.name = _safe_file_name(self.file)
        elif object.__getattribute__(self.file, "__source_scheme__") == "bytes":
            fileobj = object.__getattribute__(self.file, "__fileobj__")
            if fileobj is not None and not hasattr(fileobj, "name"):
                fileobj.name = self.name
        return self

    @override
    def to_openai_responses_input(self, **kwargs: Any) -> dict[str, Any] | list[dict[str, Any]]:
        """See base class."""
        if self._cached_openai_responses_input is not None:
            return self._cached_openai_responses_input

        # Accessing the stream loads lazy URLs and can replace the inferred type with the HTTP header.
        current_position = self.file.tell()
        if current_position != 0:
            self.file.seek(0)
        mime = self.file.__content_type__.partition(";")[0].strip().lower()
        if mime in {"application/octet-stream", "binary/octet-stream"}:
            extension = (self.file.__source_extension__ or "").lower()
            mime = {".webm": "video/webm", ".ogg": "application/ogg"}.get(extension, mime)

        if self.file.__source_extension__ == ".xlsx":
            openai_responses_input = {
                "type": "input_text",
                "text": _attachment_text(_extract_xlsx_content, self.file, "spreadsheet"),
            }
            self._cached_openai_responses_input = openai_responses_input
            return openai_responses_input

        elif self.file.__source_extension__ == ".eml":
            raise NotImplementedError("TODO - Parse EML files into openai responses api.")

        elif self.file.__source_extension__ == ".docx":
            content = _attachment_text(_extract_docx_content, self.file, "Word document")
            openai_responses_input = {
                "type": "input_text",
                "text": content,
            }
            self._cached_openai_responses_input = openai_responses_input
            return openai_responses_input

        elif mime and mime.startswith("image/"):
            # Validate image before sending to OpenAI to avoid API errors
            try:
                validate_image(self.file)
            except ImageProcessingError as e:
                _get_logger().warning(
                    "image_validation_error",
                    error=str(e),
                    file=str(self.file),
                    description="Image file validation failed, returning error message to LLM",
                )
                error_input = {
                    "type": "input_text",
                    "text": f"[FILE ERROR: The image file could not be processed. The file may be corrupted, empty, or in an unsupported format. Original error: {e}]",
                }
                self._cached_openai_responses_input = error_input
                return error_input
            url = self.file.to_data_url()
            openai_responses_input = {
                "type": "input_image",
                "image_url": url,
            }
            self._cached_openai_responses_input = openai_responses_input
            return openai_responses_input

        elif mime == "application/pdf":
            # Validate PDF before sending to OpenAI to avoid API errors
            try:
                validate_pdf(self.file)
            except PDFProcessingError as e:
                _get_logger().warning(
                    "pdf_validation_error",
                    error=str(e),
                    file=str(self.file),
                    description="PDF file validation failed, returning error message to LLM",
                )
                error_input = {
                    "type": "input_text",
                    "text": f"[FILE ERROR: The PDF file could not be processed. The file may be corrupted, empty, or in an unsupported format. Original error: {e}]",
                }
                self._cached_openai_responses_input = error_input
                return error_input
            url = self.file.to_data_url()
            openai_responses_input = {
                "type": "input_file",
                # OpenAI requires a string filename. _safe_file_name() returns
                # None for data URLs and anonymous BytesIO, so fall back to a
                # deterministic generic name based on the source extension.
                "filename": self.name or f"document{self.file.__source_extension__ or '.pdf'}",
                "file_data": url,
            }
            self._cached_openai_responses_input = openai_responses_input
            return openai_responses_input

        elif mime.startswith("audio/") or mime in {"video/webm", "application/ogg"}:
            data = self.file.read()
            media_type = _responses_audio_type(mime, data)
            encoded = base64.b64encode(data).decode("ascii")
            return {"type": "input_audio", "audio_url": f"data:{media_type};base64,{encoded}"}

        # Attempt to decode the binary content into a string guessing the encoding.
        raw_bytes = self.file.read()
        content = None
        for encoding in AVAILABLE_ENCODINGS:
            try:
                content = raw_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if content is None:
            raise ValueError(f"Could not decode file {self.file} with any of: {AVAILABLE_ENCODINGS}")
        openai_responses_input = {
            "type": "input_text",
            "text": content,
        }
        self._cached_openai_responses_input = openai_responses_input
        return openai_responses_input


    @override
    def to_openai_chat_completions_input(self, **kwargs: Any) -> dict[str, Any] | list[dict[str, Any]]:
        """See base class."""
        if self._cached_openai_chat_completions_input is not None:
            return self._cached_openai_chat_completions_input

        mime = self.file.__content_type__

        # Ensure the file pointer is at the start of the file if we need to read it.
        current_position = self.file.tell()
        if current_position != 0:
            self.file.seek(0)

        if self.file.__source_extension__ == ".xlsx":
            openai_input = {
                "type": "text",
                "text": _attachment_text(_extract_xlsx_content, self.file, "spreadsheet"),
            }
            self._cached_openai_chat_completions_input = openai_input
            return openai_input

        elif self.file.__source_extension__ == ".docx":
            content = _attachment_text(_extract_docx_content, self.file, "Word document")
            openai_input = {
                "type": "text",
                "text": content,
            }
            self._cached_openai_chat_completions_input = openai_input
            return openai_input

        elif mime and mime.startswith("image/"):
            # Validate image before sending to OpenAI to avoid API errors
            try:
                validate_image(self.file)
            except ImageProcessingError as e:
                _get_logger().warning(
                    "image_validation_error",
                    error=str(e),
                    file=str(self.file),
                    description="Image file validation failed, returning error message to LLM",
                )
                error_input = {
                    "type": "text",
                    "text": f"[FILE ERROR: The image file could not be processed. The file may be corrupted, empty, or in an unsupported format. Original error: {e}]",
                }
                self._cached_openai_chat_completions_input = error_input
                return error_input
            url = self.file.to_data_url()
            return {
                "type": "image_url",
                "image_url": {"url": url},
            }

        elif mime == "application/pdf":
            # TODO Review openai sdk "file" type
            # OpenAI internally gets an image of each page and complements it with the extracted text.
            # ? For all the use cases we've used, extracting just the images has worked well.
            try:
                pages = pdf_to_images(self.file)
            except PDFProcessingError as e:
                # Handle corrupted or invalid PDF files gracefully
                _get_logger().warning(
                    "pdf_processing_error",
                    error=str(e),
                    file=str(self.file),
                    description="PDF file could not be processed, returning error message to LLM",
                )
                error_input = {
                    "type": "text",
                    "text": f"[FILE ERROR: The PDF file could not be processed. The file may be corrupted, empty, or in an unsupported format. Original error: {e}]",
                }
                self._cached_openai_chat_completions_input = error_input
                return error_input
            _get_logger().info(
                "pdf_to_images",
                n_pages=len(pages),
                description=".to_openai_chat_completions_input() implicitly converting input pdf to images...",
            )
            pages_input = []
            for page in pages:
                url = page.to_data_url()
                pages_input.append({
                    "type": "image_url",
                    "image_url": {"url": url},
                })
            self._cached_openai_chat_completions_input = pages_input
            return pages_input

        elif self.file.__source_extension__ == ".eml":
            # EML files are text-based email files - extract body content and attachments
            raw_bytes = self.file.read()
            raw_content = None
            for encoding in AVAILABLE_ENCODINGS:
                try:
                    raw_content = raw_bytes.decode(encoding)
                    break
                except UnicodeDecodeError:
                    continue
            if raw_content is None:
                raise ValueError(f"Could not decode EML file {self.file} with any of: {AVAILABLE_ENCODINGS}")
            # Extract email body content and attachments
            body_content = _extract_email_body(raw_content)
            attachments = _extract_email_attachments(raw_content)
            msg = email.message_from_string(raw_content)
            processed_attachments = set()
            attachment_counter = 1
            openai_input = []
            if msg.is_multipart():
                for part in msg.walk():
                    content_id = part.get('Content-ID')
                    if content_id:
                        # Remove angle brackets from Content-ID
                        cid = content_id.strip('<>')
                        # Find matching attachment
                        for i, attachment in enumerate(attachments):
                            if attachment.get('content_id') == cid and i not in processed_attachments:
                                # Replace CID reference with descriptive placeholder
                                filename = attachment['filename']
                                placeholder = f"[File {attachment_counter}: {filename}]"
                                # Replace CID reference in body
                                cid_pattern = f"[cid:{cid}]"
                                body_content = body_content.replace(cid_pattern, placeholder)
                                # Add the attachment as FileContent
                                attachment_file = io.BytesIO(attachment['data'])
                                attachment_file.name = attachment['filename']
                                extension = f".{attachment['filename'].split('.')[-1]}" if '.' in attachment['filename'] else None
                                file_obj = File(attachment_file, extension=extension)
                                converted = FileContent(
                                    file=file_obj, name=attachment["filename"]
                                ).to_openai_chat_completions_input()
                                if isinstance(converted, list):
                                    openai_input.extend(converted)
                                else:
                                    openai_input.append(converted)
                                processed_attachments.add(i)
                                attachment_counter += 1
                                break
            # Process attachments without CID references (like standalone PDFs)
            for i, attachment in enumerate(attachments):
                if not attachment.get('content_id') and i not in processed_attachments:
                    filename = attachment['filename']
                    placeholder = f"[File {attachment_counter}: {filename}]"
                    # Add placeholder to body content
                    body_content += f"\n\n{placeholder}"
                    # Add the attachment as FileContent
                    attachment_file = io.BytesIO(attachment['data'])
                    attachment_file.name = attachment['filename']
                    extension = f".{attachment['filename'].split('.')[-1]}" if '.' in attachment['filename'] else None
                    file_obj = File(attachment_file, extension=extension)
                    converted = FileContent(
                        file=file_obj, name=attachment["filename"]
                    ).to_openai_chat_completions_input()
                    if isinstance(converted, list):
                        openai_input.extend(converted)
                    else:
                        openai_input.append(converted)
                    processed_attachments.add(i)
                    attachment_counter += 1
            openai_input.append(TextContent(text=body_content).to_openai_chat_completions_input())
            self._cached_openai_chat_completions_input = openai_input
            return openai_input

        elif mime and mime.startswith("audio/"):
            # Some gpt models accept audio files as input. If the user is using a model that doesn't have this capability, the sdk will raise an error
            if self.file.__source_scheme__ == "data":
                base64_data = self.file.__source__.split(",", 1)[1]
            else:
                base64_data = base64.b64encode(self.file.read()).decode("utf-8")
            if "mp3" not in mime and "wav" not in mime:
                raise ValueError(f"Unsupported audio format: {mime}. Must be one of: mp3, wav")
            return {
                "type": "input_audio",
                "input_audio": {
                    "data": base64_data,
                    "format": "wav" if "wav" in mime else "mp3",
                },
            }

        # Attempt to decode the binary content into a string guessing the encoding.
        raw_bytes = self.file.read()
        content = None
        for encoding in AVAILABLE_ENCODINGS:
            try:
                content = raw_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if content is None:
            raise ValueError(f"Could not decode file {self.file} with any of: {AVAILABLE_ENCODINGS}")
        openai_input = {
            "type": "text",
            "text": content,
        }
        self._cached_openai_chat_completions_input = openai_input
        return openai_input


    @override
    def to_anthropic_input(self, **kwargs: Any) -> dict[str, Any] | list[dict[str, Any]]:
        """See base class."""
        if self._cached_anthropic_input is not None:
            return self._cached_anthropic_input

        mime = self.file.__content_type__

        # Ensure the file pointer is at the start of the file if we need to read it.
        current_position = self.file.tell()
        if current_position != 0:
            self.file.seek(0)

        if self.file.__source_extension__ == ".xlsx":
            anthropic_input = {
                "type": "text",
                "text": _attachment_text(_extract_xlsx_content, self.file, "spreadsheet"),
            }
            self._cached_anthropic_input = anthropic_input
            return anthropic_input

        elif self.file.__source_extension__ == ".docx":
            content = _attachment_text(_extract_docx_content, self.file, "Word document")
            anthropic_input = {
                "type": "text",
                "text": content,
            }
            self._cached_anthropic_input = anthropic_input
            return anthropic_input

        elif mime and mime.startswith("image/"):
            # Validate image before sending to Anthropic to avoid API errors
            try:
                validate_image(self.file)
            except ImageProcessingError as e:
                _get_logger().warning(
                    "image_validation_error",
                    error=str(e),
                    file=str(self.file),
                    description="Image file validation failed, returning error message to LLM",
                )
                error_input = {
                    "type": "text",
                    "text": f"[FILE ERROR: The image file could not be processed. The file may be corrupted, empty, or in an unsupported format. Original error: {e}]",
                }
                self._cached_anthropic_input = error_input
                return error_input
            url = self.file.to_data_url()
            if url.startswith("data:"):
                base64_data = url.split(",", 1)[1]
                return {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": mime,
                        "data": base64_data,
                    }
                }
            else:
                return {
                    "type": "image",
                    "source": {
                        "type": "url",
                        "url": url,
                    }
                }

        elif mime == "application/pdf":
            # TODO Review this one
            url = self.file.to_data_url()
            if url.startswith("data:"):
                base64_data = url.split(",", 1)[1]
                return {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": mime,
                        "data": base64_data,
                    }
                }
            else:
                return {
                    "type": "document",
                    "source": {
                        "type": "url",
                        "url": url,
                    }
                }

        elif self.file.__source_extension__ == ".eml":
            # EML files are text-based email files - extract body content and attachments
            raw_bytes = self.file.read()
            raw_content = None
            for encoding in AVAILABLE_ENCODINGS:
                try:
                    raw_content = raw_bytes.decode(encoding)
                    break
                except UnicodeDecodeError:
                    continue
            if raw_content is None:
                raise ValueError(f"Could not decode EML file {self.file} with any of: {AVAILABLE_ENCODINGS}")
            # Extract email body content and attachments
            body_content = _extract_email_body(raw_content)
            attachments = _extract_email_attachments(raw_content)
            msg = email.message_from_string(raw_content)
            processed_attachments = set()
            attachment_counter = 1
            anthropic_input = []
            if msg.is_multipart():
                for part in msg.walk():
                    content_id = part.get('Content-ID')
                    if content_id:
                        # Remove angle brackets from Content-ID
                        cid = content_id.strip('<>')
                        # Find matching attachment
                        for i, attachment in enumerate(attachments):
                            if attachment.get('content_id') == cid and i not in processed_attachments:
                                # Replace CID reference with descriptive placeholder
                                filename = attachment['filename']
                                placeholder = f"[File {attachment_counter}: {filename}]"
                                # Replace CID reference in body
                                cid_pattern = f"[cid:{cid}]"
                                body_content = body_content.replace(cid_pattern, placeholder)
                                # Add the attachment as FileContent
                                attachment_file = io.BytesIO(attachment['data'])
                                attachment_file.name = attachment['filename']
                                extension = f".{attachment['filename'].split('.')[-1]}" if '.' in attachment['filename'] else None
                                # Ensure the filename has the correct extension for MIME type detection
                                if extension and not attachment['filename'].endswith(extension):
                                    attachment_file.name = attachment['filename'] + extension
                                file_obj = File(attachment_file, extension=extension)
                                converted = FileContent(
                                    file=file_obj, name=attachment["filename"]
                                ).to_anthropic_input()
                                if isinstance(converted, list):
                                    anthropic_input.extend(converted)
                                else:
                                    anthropic_input.append(converted)

                                processed_attachments.add(i)
                                attachment_counter += 1
                                break
            # Process attachments without CID references (like standalone PDFs)
            for i, attachment in enumerate(attachments):
                if not attachment.get('content_id') and i not in processed_attachments:
                    filename = attachment['filename']
                    placeholder = f"[File {attachment_counter}: {filename}]"
                    # Add placeholder to body content
                    body_content += f"\n\n{placeholder}"
                    # Add the attachment as FileContent
                    attachment_file = io.BytesIO(attachment['data'])
                    attachment_file.name = attachment['filename']
                    extension = f".{attachment['filename'].split('.')[-1]}" if '.' in attachment['filename'] else None
                    # Ensure the filename has the correct extension for MIME type detection
                    if extension and not attachment['filename'].endswith(extension):
                        attachment_file.name = attachment['filename'] + extension
                    file_obj = File(attachment_file, extension=extension)
                    converted = FileContent(
                        file=file_obj, name=attachment["filename"]
                    ).to_anthropic_input()
                    if isinstance(converted, list):
                        anthropic_input.extend(converted)
                    else:
                        anthropic_input.append(converted)
                    processed_attachments.add(i)
                    attachment_counter += 1
            # Add text content at the beginning
            anthropic_input.insert(0, TextContent(text=body_content).to_anthropic_input())
            self._cached_anthropic_input = anthropic_input
            return anthropic_input

        # Attempt to decode the binary content into a string guessing the encoding.
        raw_bytes = self.file.read()
        content = None
        for encoding in AVAILABLE_ENCODINGS:
            try:
                content = raw_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if content is None:
            raise ValueError(f"Could not decode file {self.file} with any of: {AVAILABLE_ENCODINGS}")
        anthropic_input = {
            "type": "text",
            "text": content,
        }
        self._cached_anthropic_input = anthropic_input
        return anthropic_input
