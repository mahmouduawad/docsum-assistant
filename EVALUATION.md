# Manual Evaluation Log

Record actual results on the team machines. Do not mark a test as passed until it has been run.

| Test | Input | Expected result | Actual result | Issues / notes |
|---|---|---|---|---|
| Arabic PDF | Native-text Arabic PDF | Readable Arabic text | | |
| English PDF | Native-text English PDF | Readable English text | | |
| Short document | Extracted text up to 2,000 characters | One structured LLM call (`method="single"`) | | |
| Long English document | Extracted text above 2,000 characters | Map batch then structured reduce (`method="map_reduce"`) | | |
| Long Arabic document | Extracted text above 2,000 characters | Arabic partial summaries and Arabic structured final output | | |
| Short / detailed / key points | Same PDF with each summary style | Style-specific summary depth and key points | | |
| Scanned PDF | Image-only Arabic and English pages | OCR text available before splitting | | |
| Daily quota | Trigger or simulate a daily quota 429 | Bilingual daily-quota message; no repeated retries | | |
| Per-minute quota | Trigger or simulate a per-minute 429 | Limited exponential-backoff retries, then bilingual message | | |
| Chat grounding | Ask a question answered by the PDF, then an absent question | Answers from document; says not found for absent information | | |
| Chat language | Ask once in Arabic and once in English | Answer follows the latest question language | | |
| Chat session isolation | Upload two different PDFs and ask questions | Each document has separate message history | | |
| Chat context truncation | Use a document longer than 18,000 characters | Summary retained, beginning/end source excerpts included, bilingual notice shown | | |
| Chat streaming | Ask a follow-up question | Tokens/chunks are rendered incrementally in Streamlit | | |

## Stage 5 automated tests

Run without a Gemini API request:

```bash
python -m compileall src tests
python -m pytest tests/test_prompts.py tests/test_prompts_stage5.py tests/test_schemas.py tests/test_summarizer.py -v
```

The summarizer tests inject a fake LangChain Runnable. They verify the single-call path, map-reduce path, validation, and quota classification without using the real API.

## Stage 6 automated tests

Run without a Gemini API request:

```bash
python -m pytest tests/test_chat.py -v
```

The chat tests use fake Runnables. They check context truncation, question-language selection, message history across turns, per-document session isolation, history clearing, and the streaming interface.

## Stage 7 — Streamlit UI manual checks

| Test | Expected result | Actual result | Status / Notes |
|---|---|---|---|
| Upload valid English PDF | File is accepted and displayed |  |  |
| Upload valid Arabic PDF | File is accepted and displayed with RTL text |  |  |
| Select Auto language | Summary language matches detected document language |  |  |
| Select Arabic / English manually | Summary follows selected output language |  |  |
| Short PDF | Single-call summary completes |  |  |
| Long PDF | Map-Reduce summary completes |  |  |
| Scanned PDF | OCR is attempted on weak pages; OCR status is shown |  |  |
| Empty/unreadable PDF | Clear bilingual error is shown |  |  |
| TXT download | File contains title, summary, points, and keywords |  |  |
| Markdown download | File contains structured headings and bullets |  |  |
| Follow-up chat | Answer streams into the chat |  |  |
| Follow-up reference | Assistant uses previous turns in the same document session |  |  |
| Unsupported question | Assistant says the information is not found in the document |  |  |
| Replace uploaded PDF | Previous document and chat are cleared |  |  |
| Long chat context | UI warns when source text has been truncated |  |  |
| Per-minute / daily quota | Friendly bilingual quota message is shown |  |  |
