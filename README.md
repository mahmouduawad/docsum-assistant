# DocSum Assistant

A student project that summarizes Arabic and English PDF documents and supports follow-up questions grounded in the uploaded document.

> **Current checkpoint:** Stage 5 — LCEL single-call and Map-Reduce summarization with Gemini structured output. Conversation memory and the Streamlit interface will be added in later stages.

## Requirements

- Python 3.11 or newer
- Git
- A Google AI Studio API key with access to the Gemini API
- Internet access for installation and API requests
- Tesseract OCR 5 with the `ara` and `eng` language data for scanned PDF support

The project uses the Gemini API Free Tier. Free-tier limits vary by model and Google project; check the live limits in Google AI Studio rather than assuming a fixed quota.

## Setup

### 1. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this for the current terminal only, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt**

```bat
py -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install the pinned dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Configure the API key

Copy `.env.example` to `.env`:

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
```

**Windows Command Prompt**

```bat
copy .env.example .env
```

**macOS / Linux**

```bash
cp .env.example .env
```

Open `.env` and replace `your_google_api_key_here` with your own key. Do not add quotes unless needed, do not paste the key into source code, and never commit `.env`.

The default model is `gemini-3.5-flash-lite`. The smoke test lists models visible to your key before sending one small request. A model being listed does not guarantee that it has free quota remaining.

## Stage 1 — Gemini configuration

- `src/config.py` loads `GOOGLE_API_KEY` and `GEMINI_MODEL` from the project `.env` file.
- `src/llm.py` exposes `create_llm()`, a reusable LangChain `ChatGoogleGenerativeAI` factory.
- `scripts/smoke_test.py` lists models available to the key and uses the same LLM factory for its test request.

Run the Gemini smoke test from the project root:

```bash
python scripts/smoke_test.py
```

## Stage 2 — PDF reading and OCR

- `src/pdf_loader.py` tries LangChain's `PyPDFLoader`, compares its output with native PyMuPDF extraction, and selects the stronger text result.
- Pages with weak native text can be processed with PyMuPDF's Tesseract OCR integration.
- OCR defaults to both Arabic and English (`ara+eng`). OCR runs only on pages that need it.
- Scanned-PDF handling is best-effort; low-resolution scans, handwriting, rotation, and complex tables may reduce accuracy.

See [OCR_SETUP.md](OCR_SETUP.md) for Tesseract installation and language-data configuration.

## Stage 3 — Text splitting and language detection

- `src/splitter.py` uses LangChain's `RecursiveCharacterTextSplitter`.
- The default chunk size is 2,000 characters and the overlap is 200 characters.
- Arabic punctuation such as `؟`, `۔`, `؛`, and `،` is included in the separator priority list, alongside English punctuation and newlines.
- `src/language.py` estimates the Arabic-letter ratio among all alphabetic characters. If the ratio is at least 30%, it returns `ar`; otherwise it returns `en`.
- This language detector is a lightweight heuristic, not a full language-identification model. Mixed-language documents near the threshold may need manual output-language selection in the future UI.

Example:

```python
from src.language import detect_language
from src.splitter import split_text

text = "هذا مثال لمستند باللغة العربية."
language = detect_language(text)  # "ar"
chunks = split_text(text)
```

### Choosing chunk size

`chunk_size` is measured in characters, not Gemini tokens. Start with 2,000 characters and 200 characters of overlap. Increase chunk size to reduce the number of map requests (useful with strict free-tier rate limits); decrease it if individual chunks are too large or summaries lose local detail. Keep overlap smaller than chunk size. Evaluate settings on both Arabic and English documents before changing the defaults.

## Stage 4 — Prompts and structured output schema

- `src/prompts.py` builds LangChain `ChatPromptTemplate` objects for Arabic (`ar`) and English (`en`).
- Each language supports `short`, `detailed`, and `key_points` summary styles.
- Call `get_summary_prompt(language, summary_type)` with the detected or selected output language and the chosen summary style. The required input variable is `document_text`.
- `src/schemas.py` defines the Pydantic `DocumentSummary` schema with `title`, `language`, `short_summary`, `key_points`, `keywords`, and `document_type`.
- Field names remain English for predictable Python access; the field values follow the requested output language.
- Stage 5 connects the schema through `llm.with_structured_output(DocumentSummary, method="json_schema")` for the final structured summary. Stage 4 itself does not make an API call.

Example:

```python
from src.prompts import get_summary_prompt
from src.schemas import DocumentSummary

prompt = get_summary_prompt(language="ar", summary_type="short")
messages = prompt.format_messages(document_text="هذا مثال لمستند باللغة العربية.")

# In the next stage, the prompt will be connected to Gemini:
# structured_llm = create_llm().with_structured_output(DocumentSummary)
```

## Stage 5 — LCEL summarization

- `src/summarizer.py` exposes `summarize_document(document_text, language, summary_type)`.
- Documents up to the configured `chunk_size` (default 2,000 characters) use one structured LLM call. Longer documents are split using the Stage 3 splitter.
- The Map step uses a language- and summary-style-specific `ChatPromptTemplate`, a Gemini model with bounded retry, and `StrOutputParser` to produce plain-text partial summaries.
- The Map chain uses `chain.batch(..., config={"max_concurrency": 2})` by default. The allowed setting is 1–4; keep it low for the Gemini Free Tier. Concurrency limits simultaneous calls, not a guaranteed requests-per-minute schedule.
- The Reduce step combines numbered partial summaries and calls `llm.with_structured_output(DocumentSummary, method="json_schema")` to return the final Pydantic object.
- Retry uses exponential backoff with jitter for transient errors and per-minute 429 responses. A detected daily quota error is not retried. `GeminiQuotaError` carries a friendly Arabic + English message for the UI. Google may not always include enough quota metadata to distinguish per-minute from per-day; unknown 429 responses are labeled as unknown.

Example:

```python
from src.summarizer import summarize_document

result = summarize_document(
    document_text="Your extracted PDF text here",
    language="en",
    summary_type="short",
)

print(result.method)       # "single" or "map_reduce"
print(result.chunk_count)  # number of chunks processed
print(result.summary.title)
print(result.summary.key_points)
```

The returned `result.summary` is a validated `DocumentSummary`. The function does not load PDFs itself; call the PDF loader, detect/select the output language, then pass the extracted text into this function.

## Stage 6 — Document chat and conversation history

- `src/chat.py` exposes `DocumentChatSession`, created after the PDF has been summarized. Keep one session object in Streamlit `session_state` for each uploaded document.
- `build_document_context()` always includes the validated `DocumentSummary` JSON. It also includes the extracted PDF text up to 18,000 characters by default. When the source text is longer, it preserves the beginning and end and inserts a visible marker for the omitted middle.
- `ChatContext.document_was_truncated` and the bilingual `truncation_notice_ar` / `truncation_notice_en` properties let the UI tell users when context was shortened. The summary is not truncated.
- `get_chat_prompt()` uses `ChatPromptTemplate` and `MessagesPlaceholder(variable_name="history")`. The assistant is instructed to answer in the latest question's language and to say that information is not found in the document when the supplied context does not support an answer.
- `DocumentChatSession` wraps the LCEL prompt/model chain with `RunnableWithMessageHistory` and stores messages in `ChatMessageHistory`. Give each uploaded document a unique `session_id`; different session IDs have separate histories.
- Use `stream_answer(question)` with Streamlit's `st.write_stream()` or iterate over it to render answer chunks as they arrive. Use `ask(question)` for a non-streaming call.
- Chat history is in memory only. It remains available while the Streamlit session object is retained, but it is not a persistent database and may be lost when the app process restarts.

Example:

```python
import uuid
from src.chat import DocumentChatSession
from src.summarizer import summarize_document

summary_result = summarize_document(
    document_text=pdf_text,
    language="en",
    summary_type="short",
)

chat = DocumentChatSession(
    document_text=pdf_text,
    summary=summary_result.summary,
    session_id=uuid.uuid4().hex,  # create once per uploaded PDF
)

for text_chunk in chat.stream_answer("What is the main conclusion?"):
    print(text_chunk, end="", flush=True)
```

The project uses `RunnableWithMessageHistory` and `ChatMessageHistory` because they are explicit course requirements. LangChain's newest documentation may recommend newer persistence patterns; keep the project's pinned LangChain versions stable and re-test this interface before upgrading.

## Run local tests

These tests do not call Gemini and do not need a Google API key:

```bash
python -m compileall src tests
python -m pytest tests -q
```

## Architecture Overview (planned)

```mermaid
flowchart TD
    A[Upload Arabic or English PDF] --> B[PyPDFLoader / PyMuPDF]
    B --> C{Enough readable text?}
    C -->|No| D[Tesseract OCR on weak pages]
    C -->|Yes| E[Select best extracted text]
    D --> E
    E --> F[Detect Arabic / English ratio]
    F --> G[RecursiveCharacterTextSplitter]
    G --> H[LCEL Map: summarize chunks]
    H --> I[LCEL Reduce: structured DocumentSummary]
    I --> J[Streamlit summary and download]
    I --> K[Chat context: summary + document text]
    K --> L[RunnableWithMessageHistory]
    L --> M[Follow-up answer]
```

No RAG, embeddings, vector database, or LangGraph are planned. The project uses direct document context with bounded truncation for follow-up chat.

## Team Responsibilities

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for a suggested split for a team of 7–9 members and a place to record real commits and pull requests.

## Evaluation

Record manual test results in [EVALUATION.md](EVALUATION.md), including Arabic and English PDFs, short and long documents, scanned PDFs, chat grounding, and quota handling.

## Stage 7 — Streamlit UI

- `app.py` connects the existing PDF loader, language detector, LCEL summarizer, and document chat session without duplicating their backend logic.
- Upload a PDF in the sidebar, choose `Auto`, `Arabic`, or `English`, select `Short`, `Detailed`, or `Key Points`, then click **Summarize document**.
- The app writes the uploaded bytes to a temporary PDF path for `load_pdf()` and removes the temporary file afterwards.
- The structured title, summary, key points, and keywords are displayed, with Arabic text in right-to-left containers.
- Summary downloads are available as UTF-8 `.txt` and `.md` files.
- Follow-up questions use `st.chat_input`, `st.chat_message`, and `st.write_stream()`; a new UUID-backed `DocumentChatSession` is created for each successfully summarized document.
- The UI warns when the chat context was truncated and shows OCR status when Tesseract was used.
- Chat history and document state are kept in Streamlit session memory only; they are not persisted to a database.

Run the app from the project root:

```bash
streamlit run app.py
```

Windows Command Prompt (after activating `.venv`):

```bat
streamlit run app.py
```

Stage 7 helper tests:

```bash
python -m compileall app.py src tests
python -m pytest tests/test_ui_helpers.py -v
```

Official Streamlit references: [file uploader](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader), [chat input](https://docs.streamlit.io/develop/api-reference/chat/st.chat_input), [chat elements and write_stream](https://docs.streamlit.io/develop/api-reference/chat), and [download button](https://docs.streamlit.io/develop/api-reference/widgets/st.download_button).
