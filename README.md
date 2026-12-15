# DocSum Assistant

A student project that summarizes Arabic and English PDF documents and supports follow-up questions grounded in the uploaded document.

> **Current checkpoint:** Stage 2 — PDF extraction with automatic OCR for pages whose native text is missing or weak. The Streamlit app and summarization modules will be added incrementally.

## Requirements

- Python 3.11 or newer
- Git
- A Google AI Studio API key with access to the Gemini API (needed only for later LLM stages)
- Internet access for installation and API requests
- Tesseract OCR **system installation** with Arabic (`ara`) and English (`eng`) language data for scanned-PDF OCR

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

### 2. Install Python dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Tesseract is a separate system dependency, not a Python package. PyMuPDF calls its built-in Tesseract integration, so this project does **not** need `pytesseract`.

### 3. Install Tesseract OCR and both languages

You need the Tesseract engine and the `ara` and `eng` traineddata files. Official installation guidance: <https://tesseract-ocr.github.io/tessdoc/Installation.html>.

**Windows**

1. Install a current Tesseract 5 build (the Tesseract installation guide points Windows users to the UB Mannheim installer).
2. During setup, include the Arabic language data if the installer offers language selection. Make sure English is also installed.
3. The common tessdata location is:

   `C:\Program Files\Tesseract-OCR\tessdata`

4. If PyMuPDF cannot discover the data folder automatically, set `TESSDATA_PREFIX` to that tessdata folder in the current CMD session:

   ```cmd
   set TESSDATA_PREFIX=C:\Program Files\Tesseract-OCR\tessdata
   ```

   For PowerShell:

   ```powershell
   $env:TESSDATA_PREFIX = "C:\Program Files\Tesseract-OCR\tessdata"
   ```

**macOS (Homebrew)**

```bash
brew install tesseract
```

Then verify that both `ara` and `eng` appear in `tesseract --list-langs`. If Arabic is missing, install/add the Arabic traineddata file to Tesseract's tessdata folder.

**Ubuntu / Debian**

```bash
sudo apt update
sudo apt install tesseract-ocr tesseract-ocr-ara tesseract-ocr-eng
```

**Verify the installation**

Open a new terminal and run:

```bash
tesseract --version
tesseract --list-langs
```

The language list should contain both `ara` and `eng`. If Tesseract is installed but PyMuPDF still cannot find the traineddata files, set `TESSDATA_PREFIX` to the folder that directly contains `ara.traineddata` and `eng.traineddata`, or pass that folder as the `tessdata` argument to `load_pdf()`.

### 4. Configure the Gemini API key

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

Open `.env` and replace `your_google_api_key_here` with your own key. Never paste the key into source code or commit `.env`.

The default model is `gemini-3.5-flash-lite`. The smoke test lists models available to your key before sending one small request. A model being listed does not guarantee that free quota remains.

## Gemini configuration (Stage 1)

- `src/config.py` loads `GOOGLE_API_KEY` and `GEMINI_MODEL` from the project `.env` file.
- `src/llm.py` exposes `create_llm()`, a reusable LangChain `ChatGoogleGenerativeAI` factory.
- The API key is excluded from the settings object representation and is never printed.
- `scripts/smoke_test.py` lists models available to the key and uses the same LLM factory for its test request.

## PDF Reading + OCR (Stage 2)

The PDF reader is implemented in `src/pdf_loader.py`:

1. It tries LangChain's `PyPDFLoader` first.
2. It also extracts native text with PyMuPDF (`fitz`) and compares lightweight quality scores. The higher-scoring result is selected (PyPDFLoader wins exact ties).
3. It checks each selected page. Pages with very little or low-quality native text are sent to OCR; pages with good selectable text are not.
4. OCR uses PyMuPDF's `Page.get_textpage_ocr()` in partial mode with `ara+eng` and 200 DPI by default. It OCRs image / non-readable areas while preserving clean native text; on an entirely scanned page, the page image is OCRed. OCR runs only on weak pages to reduce processing time.
5. Text is not forcibly sorted left-to-right: geometric sorting can reverse Arabic right-to-left lines. OCR text is read in Tesseract's sequence.
6. An OCR result replaces native text only when its heuristic quality score is higher.
7. The result reports which parser was selected, which pages were sent to OCR, and any bilingual warnings.

Example:

```python
from src.pdf_loader import load_pdf

result = load_pdf("sample.pdf")
print(f"Native parser: {result.extraction_method}")
print(f"OCR pages: {result.ocr_pages}")

if result.warning:
    print(result.warning)

print(result.text)
```

You can customize or disable OCR:

```python
# English only, 250 DPI, custom folder containing ara.traineddata / eng.traineddata
result = load_pdf(
    "sample.pdf",
    ocr_language="eng",
    ocr_dpi=250,
    tessdata=r"C:\Program Files\Tesseract-OCR\tessdata",
)

# Disable OCR (for troubleshooting or machines without Tesseract)
result_without_ocr = load_pdf("sample.pdf", enable_ocr=False)
```

`is_scanned` is a heuristic indicating that fewer than 40 Unicode letters/digits remain after extraction/OCR. A short document may also trigger it. OCR quality depends on scan resolution, contrast, rotation, font, and layout; handwriting and complex tables may still be inaccurate. OCR is significantly slower than native text extraction, so the reader processes only weak pages. See the PyMuPDF OCR documentation: <https://pymupdf.readthedocs.io/en/latest/ocr/index.html>.

## Tests

Tests do not call Gemini and mock the OCR engine where appropriate:

```bash
python -m compileall src tests
python -m pytest tests/test_pdf_loader.py -q
```

A real Tesseract installation is required only for a manual OCR test with an actual scanned PDF.

## Architecture Overview (planned)

```mermaid
flowchart TD
    A[Upload Arabic or English PDF] --> B[PyPDFLoader native extraction]
    B --> C[PyMuPDF native extraction and quality comparison]
    C --> D{Page text is weak?}
    D -- No --> E[Keep native page text]
    D -- Yes --> F[PyMuPDF OCR via Tesseract: ara+eng]
    F --> G[Compare native and OCR quality]
    G --> H[Keep better page text]
    E --> I[Detect language and split text]
    H --> I
    I --> J[LCEL Map and Reduce summarization]
    J --> K[Structured summary and document chat]
```

No RAG, embeddings, vector database, or LangGraph are planned. The project uses direct document context with bounded truncation for follow-up chat.

## Team Responsibilities

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for a suggested split for a team of 7–9 members and a place to record real commits and pull requests.

## Evaluation

Record manual test results in `EVALUATION.md`, including Arabic and English PDFs, short and long documents, a scanned Arabic PDF, a scanned English PDF, mixed digital/scanned pages, chat grounding, and quota handling.
