# DocSum Assistant

A student project that summarizes Arabic and English PDF documents and supports follow-up questions grounded in the uploaded document.

> **Current checkpoint:** Stage 1 — reusable Gemini configuration and LLM factory. The Streamlit app and document-processing modules will be added incrementally in later stages.

## Requirements

- Python 3.11 or newer
- Git
- A Google AI Studio API key with access to the Gemini API
- Internet access for installation and API requests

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

`gemini-3.6-flash` is included as a commented historical option in `.env.example` for reference only. Google's current model lifecycle page lists it as shut down on 2026-11-19; use it only if Google explicitly makes it available to your key.

### 4. Run the Gemini smoke test

Run from the project root:

```bash
python scripts/smoke_test.py
```

The script will:

1. Load `.env` without displaying the API key.
2. List the models available to your API key.
3. Check whether `GEMINI_MODEL` appears and supports `generateContent`.
4. Send exactly one tiny request to the configured model.
5. Print a friendly hint for common key, permission, or HTTP 429 quota errors.

If the model is not listed, choose one of the listed `generateContent` models and update `GEMINI_MODEL` in `.env`.

## Gemini configuration (Stage 1)

- `src/config.py` loads `GOOGLE_API_KEY` and `GEMINI_MODEL` from the project `.env` file.
- `src/llm.py` exposes `create_llm()`, a reusable LangChain `ChatGoogleGenerativeAI` factory.
- The API key is excluded from the settings object representation and is never printed.
- `scripts/smoke_test.py` lists models available to the key and uses the same LLM factory for its test request.

## Architecture Overview (planned)

```mermaid
flowchart TD
    A[Upload Arabic or English PDF] --> B[Extract text: PyPDFLoader, then PyMuPDF fallback]
    B --> C[Detect language and split text]
    C --> D[LCEL Map: summarize chunks]
    D --> E[LCEL Reduce: structured DocumentSummary]
    E --> F[Streamlit summary and download]
    E --> G[Chat context: summary + document text]
    G --> H[RunnableWithMessageHistory]
    H --> I[Follow-up answer]
```

No RAG, embeddings, vector database, or LangGraph are planned. The project uses direct document context with bounded truncation for follow-up chat.

## Team Responsibilities

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for a suggested split for a team of 7–9 members and a place to record real commits and pull requests.

## Evaluation

Record manual test results in [EVALUATION.md](EVALUATION.md), including Arabic and English PDFs, short and long documents, scanned PDFs, chat grounding, and quota handling.
