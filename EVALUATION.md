# Manual Evaluation Log

Complete this table during testing. Use sample documents that the team is allowed to share.

| Test case | PDF / sample | Expected result | Actual result | Pass / Fail | Issue / notes |
|---|---|---|---|---|---|
| Arabic PDF | | Arabic text extracted and summarized correctly | | | |
| English PDF | | English text extracted and summarized correctly | | | |
| Short document | | One-call summary path works | | | |
| Long document | | Chunk map + reduce path works | | | |
| Scanned PDF — English | | OCR extracts printed English text | | | |
| Scanned PDF — Arabic | | OCR extracts printed Arabic text | | | |
| Mixed PDF | | Native text is kept and only image/weak pages use OCR | | | |
| OCR unavailable | | Friendly bilingual Tesseract/language-data warning appears | | | |
| Follow-up chat | | Answers grounded in document; missing info is disclosed | | | |
| Rate-limit handling | | Friendly Arabic + English 429 message appears | | | |

## Test Environment

- Date:
- OS:
- Python version:
- Configured Gemini model:
- API tier: Free
- Tester:

## Summary of Findings

- What worked well:
- Bugs / limitations:
- Improvements for the next iteration:
