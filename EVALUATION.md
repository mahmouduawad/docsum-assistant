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

## Stage 5 automated tests

Run without a Gemini API request:

```bash
python -m compileall src tests
python -m pytest tests/test_prompts.py tests/test_prompts_stage5.py tests/test_schemas.py tests/test_summarizer.py -v
```

The summarizer tests inject a fake LangChain Runnable. They verify the single-call path, map-reduce path, validation, and quota classification without using the real API.
