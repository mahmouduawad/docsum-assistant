"""Streamlit interface for DocSum Assistant."""

from __future__ import annotations

import html
import logging
import tempfile
import uuid
from pathlib import Path

import streamlit as st

from src.chat import DocumentChatSession
from src.config import SettingsError
from src.language import detect_language
from src.pdf_loader import PDFReadError, load_pdf
from src.summarizer import GeminiQuotaError, summarize_document
from src.ui_helpers import (
    document_fingerprint,
    message_content_to_text,
    resolve_output_language,
    summary_to_markdown,
    summary_to_text,
)


logger = logging.getLogger(__name__)


SUMMARY_TYPE_LABELS = {
    "Short": "short",
    "Detailed": "detailed",
    "Key Points": "key_points",
}


st.set_page_config(
    page_title="DocSum Assistant",
    page_icon="📄",
    layout="wide",
)


CUSTOM_CSS = """
<style>
    .main .block-container { max-width: 1120px; padding-top: 2rem; }
    .docsum-rtl {
        direction: rtl;
        text-align: right;
        unicode-bidi: plaintext;
        white-space: pre-wrap;
        line-height: 1.9;
    }
    .docsum-ltr {
        direction: ltr;
        text-align: left;
        unicode-bidi: plaintext;
        white-space: pre-wrap;
        line-height: 1.7;
    }
    .keyword-wrap { display: flex; flex-wrap: wrap; gap: .45rem; margin-top: .35rem; }
    .keyword-chip {
        display: inline-block;
        border: 1px solid rgba(128,128,128,.45);
        border-radius: 999px;
        padding: .2rem .7rem;
        font-size: .88rem;
        unicode-bidi: plaintext;
    }
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
        unicode-bidi: plaintext;
        text-align: start;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_directional_text(value: str, language: str, *, tag: str = "div") -> None:
    """Render untrusted document/model text safely with language direction."""
    direction_class = "docsum-rtl" if language == "ar" else "docsum-ltr"
    safe_value = html.escape(value).replace("\n", "<br>")
    st.markdown(
        f'<{tag} class="{direction_class}">{safe_value}</{tag}>',
        unsafe_allow_html=True,
    )


def render_summary(summary: object) -> None:
    """Display the structured Pydantic summary and keyword chips."""
    language = summary.language
    render_directional_text(summary.title, language, tag="h2")

    if language == "ar":
        st.caption(f"نوع المستند: {summary.document_type}")
        st.markdown("### الملخص")
        render_directional_text(summary.short_summary, language)
        st.markdown("### النقاط الرئيسية")
    else:
        st.caption(f"Document type: {summary.document_type}")
        st.markdown("### Summary")
        render_directional_text(summary.short_summary, language)
        st.markdown("### Key Points")

    for point in summary.key_points:
        render_directional_text(f"• {point}", language)

    st.markdown("### " + ("الكلمات المفتاحية" if language == "ar" else "Keywords"))
    chips = "".join(
        f'<span class="keyword-chip">{html.escape(keyword)}</span>'
        for keyword in summary.keywords
    )
    st.markdown(f'<div class="keyword-wrap">{chips}</div>', unsafe_allow_html=True)


def _show_quota_error(error: GeminiQuotaError) -> None:
    """Display the bilingual quota message supplied by the backend."""
    st.warning(str(error))


def _summarize_uploaded_file(
    file_bytes: bytes,
    filename: str,
    language_choice: str,
    summary_type: str,
) -> dict:
    """Run PDF extraction, language selection, summarization, and chat setup."""
    temp_path: Path | None = None
    progress = st.progress(0, text="Preparing PDF / تجهيز ملف PDF...")

    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_file:
            temp_file.write(file_bytes)
            temp_file.flush()
            temp_path = Path(temp_file.name)

        with st.spinner("Reading PDF and checking OCR / جاري قراءة الملف..."):
            progress.progress(15, text="Extracting PDF text / استخراج النص...")
            pdf_result = load_pdf(temp_path)

        if not pdf_result.text.strip():
            raise ValueError(
                "No readable text was extracted. This PDF may be scanned or its OCR may have failed. "
                "لم يتم استخراج نص قابل للقراءة. قد يكون الملف مصورًا أو فشل الـ OCR. "
                "Check Tesseract and the Arabic/English language data."
            )

        detected_language = detect_language(pdf_result.text)
        output_language = resolve_output_language(language_choice, pdf_result.text)

        progress.progress(40, text="Preparing summary / تجهيز الملخص...")
        with st.spinner("Summarizing document with Gemini / جاري تلخيص المستند..."):
            summary_result = summarize_document(
                document_text=pdf_result.text,
                language=output_language,
                summary_type=summary_type,
            )

        progress.progress(90, text="Preparing document chat / تجهيز المحادثة...")
        chat_session = DocumentChatSession(
            document_text=pdf_result.text,
            summary=summary_result.summary,
            session_id=uuid.uuid4().hex,
        )
        progress.progress(100, text="Done / اكتمل")

        return {
            "fingerprint": document_fingerprint(file_bytes, filename),
            "filename": filename,
            "pdf_text": pdf_result.text,
            "page_count": pdf_result.page_count,
            "extraction_method": pdf_result.extraction_method,
            "quality_score": pdf_result.quality_score,
            "is_scanned": pdf_result.is_scanned,
            "pdf_warning": pdf_result.warning,
            "ocr_used": pdf_result.ocr_used,
            "ocr_pages": pdf_result.ocr_pages,
            "detected_language": detected_language,
            "output_language": output_language,
            "summary_type": summary_type,
            "summary_result": summary_result,
            "chat_session": chat_session,
        }
    finally:
        progress.empty()
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                # The temporary file is not user data; the OS can remove it later.
                pass


def main() -> None:
    """Render the upload, summary, download, and document-chat workflow."""
    st.title("📄 DocSum Assistant")
    st.caption("Summarize Arabic and English PDFs, then ask questions about the document.")

    with st.sidebar:
        st.header("Document Settings")
        language_choice = st.selectbox(
            "Output language",
            options=["Auto", "Arabic", "English"],
            help="Auto uses the detected document language.",
        )
        summary_label = st.selectbox(
            "Summary type",
            options=list(SUMMARY_TYPE_LABELS),
            help="Choose how detailed the summary should be.",
        )
        uploaded_file = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            help="Arabic and English PDFs are supported. Scanned pages use Tesseract OCR.",
        )
        summarize_clicked = st.button(
            "✨ Summarize document",
            type="primary",
            width="stretch",
            disabled=uploaded_file is None,
        )

    if uploaded_file is None:
        st.session_state.pop("docsum_document", None)
        st.info("Upload a PDF from the sidebar to get started. / ارفع ملف PDF من القائمة الجانبية للبدء.")
        return

    file_bytes = uploaded_file.getvalue()
    try:
        current_fingerprint = document_fingerprint(file_bytes, uploaded_file.name)
    except ValueError as error:
        st.error(str(error))
        return

    document_data = st.session_state.get("docsum_document")
    if document_data and document_data["fingerprint"] != current_fingerprint:
        st.session_state.pop("docsum_document", None)
        document_data = None

    if summarize_clicked:
        # Do not leave an older summary visible if re-processing the same PDF fails.
        st.session_state.pop("docsum_document", None)
        document_data = None
        try:
            document_data = _summarize_uploaded_file(
                file_bytes=file_bytes,
                filename=uploaded_file.name,
                language_choice=language_choice,
                summary_type=SUMMARY_TYPE_LABELS[summary_label],
            )
            st.session_state["docsum_document"] = document_data
            st.success("Document summarized successfully. / تم تلخيص المستند بنجاح.")
        except GeminiQuotaError as error:
            _show_quota_error(error)
        except SettingsError as error:
            st.error(str(error))
        except (PDFReadError, FileNotFoundError, ValueError) as error:
            st.error(str(error))
        except Exception:
            st.error(
                "Something went wrong while processing this PDF. Check your API key, model availability, "
                "Tesseract setup, and terminal output.\n"
                "حصلت مشكلة أثناء معالجة الملف. راجع مفتاح API والموديل وإعدادات OCR والـ Terminal."
            )

    document_data = st.session_state.get("docsum_document")
    if not document_data:
        st.info("Choose your options and click Summarize document. / اختار الإعدادات واضغط تلخيص المستند.")
        return

    summary_result = document_data["summary_result"]
    summary = summary_result.summary

    st.divider()
    st.subheader("Summary")
    render_summary(summary)

    meta_columns = st.columns(4)
    meta_columns[0].metric("Pages", document_data["page_count"])
    meta_columns[1].metric("Chunks", summary_result.chunk_count)
    meta_columns[2].metric("Method", summary_result.method.replace("_", " "))
    meta_columns[3].metric("Language", document_data["output_language"].upper())

    if document_data["pdf_warning"]:
        st.warning(document_data["pdf_warning"])
    if document_data["ocr_used"]:
        pages = ", ".join(str(page) for page in document_data["ocr_pages"])
        st.info(f"OCR was used on page(s): {pages}. / تم استخدام OCR في الصفحات: {pages}.")

    text_download = summary_to_text(summary)
    markdown_download = summary_to_markdown(summary)
    download_columns = st.columns(2)
    with download_columns[0]:
        st.download_button(
            "⬇️ Download summary (.txt)",
            data=text_download,
            file_name="docsum-summary.txt",
            mime="text/plain; charset=utf-8",
            width="stretch",
        )
    with download_columns[1]:
        st.download_button(
            "⬇️ Download summary (.md)",
            data=markdown_download,
            file_name="docsum-summary.md",
            mime="text/markdown; charset=utf-8",
            width="stretch",
        )

    st.divider()
    st.subheader("Chat with your document")
    chat_session: DocumentChatSession = document_data["chat_session"]
    if chat_session.context.document_was_truncated:
        notice = (
            chat_session.context.truncation_notice_ar
            if document_data["output_language"] == "ar"
            else chat_session.context.truncation_notice_en
        )
        st.warning(notice)

    for message in chat_session.get_history():
        role = "user" if message.type in ("human", "user") else "assistant"
        with st.chat_message(role):
            message_text = message_content_to_text(message.content)
            render_directional_text(
                message_text,
                detect_language(message_text),
            )

    question = st.chat_input("Ask a question about this document... / اسأل عن المستند...")
    if question:
        with st.chat_message("user"):
            render_directional_text(question, detect_language(question))
        with st.chat_message("assistant"):
            try:
                st.write_stream(chat_session.stream_answer(question))
            except GeminiQuotaError as error:
                _show_quota_error(error)
            except Exception:
                # Keep the user-facing message friendly, but log the full traceback
                # in the terminal running Streamlit to make debugging possible.
                logger.exception("Chat generation failed")
                st.error(
                    "I couldn't generate an answer. Please check your connection and try again. "
                    "لم أتمكن من توليد الإجابة. راجع الاتصال وحاول مرة أخرى."
                )


if __name__ == "__main__":
    main()
