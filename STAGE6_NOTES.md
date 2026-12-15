# Stage 6 implementation notes

## Truncation policy

The structured summary is always retained. The extracted document text is capped at 18,000 characters by default. If it exceeds the cap, roughly two thirds of the available excerpt budget is taken from the start and one third from the end, with an explicit marker for the omitted middle. This is a deliberate compromise for a no-RAG project: the summary captures the document's high-level coverage, while the source excerpts retain the introduction and conclusion. The UI must display one of the bilingual truncation notices when `document_was_truncated` is true.

## One chat per uploaded document

Create one `DocumentChatSession` per uploaded PDF and keep it in `st.session_state`. Generate a fresh UUID when a new file is successfully summarized. Do not reuse one session ID for different PDFs. Each `DocumentChatSession` has its own history store.

## Streaming

`stream_answer()` calls `RunnableWithMessageHistory.stream()` and yields only text chunks. Let the iterator finish so LangChain can persist the completed exchange in `ChatMessageHistory`. In Streamlit, `st.write_stream(chat.stream_answer(question))` is a convenient renderer.

## Memory lifetime

`ChatMessageHistory` is in-memory history. It is not saved to disk and does not survive app-process restarts. For this student project, it satisfies the course requirement without introducing a database.
