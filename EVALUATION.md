# Manual Evaluation Log

Complete this table during testing. Use sample documents that the team is allowed to share.

| Test case | PDF / sample | Expected result | Actual result | Pass / Fail | Issue / notes |
|---|---|---|---|---|---|
| Arabic PDF | | Arabic text extracted and summarized correctly | | | |
| English PDF | | English text extracted and summarized correctly | | | |
| Mixed Arabic / English PDF | | Language heuristic chooses the dominant language; manual override remains possible later | | | |
| Short document | | One-call summary path works | | | |
| Long document | | Chunk map + reduce path works | | | |
| Scanned PDF | | OCR extracts readable Arabic / English text where scan quality allows | | | |
| Text splitting | | Chunks stay within configured character size with controlled overlap | | | |
| Follow-up chat | | Answers grounded in document; missing info is disclosed | | | |
| Prompt templates | Arabic and English prompts format correctly for Short, Detailed, and Key Points | | | |
| Structured summary schema | Valid Arabic / English summary data passes; missing or invalid fields are rejected | | | |
| Rate-limit handling | | Friendly Arabic + English 429 message appears | | | |

## Test Environment

- Date:
- OS:
- Python version:
- Configured Gemini model:
- API tier: Free
- Tesseract version / languages:
- Tester:

## Summary of Findings

- What worked well:
- Bugs / limitations:
- Improvements for the next iteration:
