# Team Contributions

Use this file to record real work as it is completed. Each member should make their own commits and open pull requests for review. Do not claim a task unless the member actually completed it.

| Member | Suggested ownership | Tasks / files | Commits / PRs |
|---|---|---|---|
| Member 1 | Project integration / Team lead | Architecture, integration, reviews, `app.py` | |
| Member 2 | Gemini configuration | `src/config.py`, `src/llm.py`, `scripts/smoke_test.py` | |
| Member 3 | PDF ingestion | `src/pdf_loader.py`, PDF extraction tests | |
| Member 4 | Text processing | `src/splitter.py`, `src/language.py`, related tests | |
| Member 5 | Prompts and schemas | `src/prompts.py`, `src/schemas.py` | |
| Member 6 | Summarization pipeline | `src/summarizer.py`, LCEL Map-Reduce chain | |
| Member 7 | Chat and memory | `src/chat.py`, conversation-history tests | |
| Member 8 | Streamlit UI / UX | `app.py`, RTL styling, downloads | |
| Member 9 | QA / Documentation | `tests/`, `EVALUATION.md`, `README.md`, demo script | |

If the team has 7 or 8 people, combine adjacent responsibilities (for example, PDF ingestion + text processing, or UI + documentation). Keep module ownership clear and review each other's pull requests.
