# Stage 7 notes

- The Streamlit UI uses the public interfaces already created in Stages 2–6; it does not duplicate PDF, splitting, summarization, or chat logic.
- Uploaded bytes are written to a temporary `.pdf` path because `load_pdf()` currently accepts a filesystem path. The temporary file is deleted in a `finally` block.
- A SHA-256 fingerprint (including filename) prevents a previous document's summary/chat from remaining visible after a different PDF is selected.
- The app creates `DocumentChatSession` only after summarization succeeds. Each successful document gets a fresh UUID session ID.
- `st.write_stream()` consumes `DocumentChatSession.stream_answer()` to render chat output incrementally.
- Arabic text is HTML-escaped before being placed inside RTL display containers.
- The app stores extracted text and the chat session in Streamlit session state. This is suitable for this student project, but it is not persistent storage and may use noticeable memory for large PDFs.
