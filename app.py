from pathlib import Path

import chromadb
import streamlit as st

from chat import generate_answer, retrieve_chunks
from config import CHROMA_DIR, COLLECTION_NAME, DATA_DIR, TOP_K, get_genai_client
from ingest import ingest_pdf

st.set_page_config(page_title="PDF RAG Chat", page_icon="📄", layout="wide")


@st.cache_resource
def init_resources():
    """Initialize Gemini client and persistent Chroma collection once per server process."""
    client = get_genai_client()
    chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return client, collection


def list_ingested_sources(collection) -> list[str]:
    """Return sorted unique PDF filenames stored in ChromaDB."""
    data = collection.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []
    return sorted({m["source"] for m in metadatas if m and "source" in m})


def render_chunks_expander(chunks: list[dict]) -> None:
    """Display retrieved chunks with source, page number, and cosine similarity."""
    if not chunks:
        return
    with st.expander(f"Retrieved Context ({len(chunks)} chunks)"):
        for idx, chunk in enumerate(chunks, start=1):
            st.markdown(
                f"**{idx}. {chunk['source']} — Page {chunk['page']}** "
                f"(similarity: `{chunk['similarity']}`)"
            )
            st.caption(chunk["text"])


def main() -> None:
    st.title("Chat with Your PDF")
    st.caption("RAG MVP using PyMuPDF, RecursiveCharacterTextSplitter, ChromaDB, and Gemini")

    try:
        client, collection = init_resources()
    except Exception as exc:
        st.error(f"Configuration error: {exc}")
        st.stop()

    with st.sidebar:
        st.header("Documents & Retrieval")
        uploaded = st.file_uploader("Upload a new PDF", type=["pdf"])
        if uploaded is not None and st.button("Ingest PDF", type="primary"):
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            safe_name = Path(uploaded.name).name
            dest_path = DATA_DIR / safe_name
            dest_path.write_bytes(uploaded.getvalue())
            with st.spinner(f"Parsing, chunking, and embedding {safe_name}..."):
                chunk_count = ingest_pdf(dest_path, client, collection)
            if chunk_count > 0:
                st.success(f"Ingested {chunk_count} chunks from {safe_name}!")
            else:
                st.warning(f"No extractable text found in {safe_name}.")

        sources = list_ingested_sources(collection)
        filter_options = ["All PDFs"] + sources
        selected = st.selectbox("Filter by PDF", options=filter_options)
        source_filter = None if selected == "All PDFs" else selected

        top_k = st.slider("Chunks to retrieve (top_k)", min_value=1, max_value=10, value=TOP_K)
        show_sources = st.checkbox("Show retrieved chunks", value=True)
        st.divider()
        st.caption(f"Indexed chunks in ChromaDB: `{collection.count()}`")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and show_sources:
                render_chunks_expander(msg.get("chunks", []))

    if prompt := st.chat_input("Ask a question about your PDF..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if collection.count() == 0:
                answer = "No PDFs are indexed yet. Upload and ingest a PDF from the sidebar first."
                chunks = []
                st.warning(answer)
            else:
                with st.spinner("Retrieving relevant chunks and generating answer..."):
                    chunks = retrieve_chunks(
                        client,
                        collection,
                        prompt,
                        source_filter=source_filter,
                        top_k=top_k,
                    )
                    answer = generate_answer(client, prompt, chunks)
                st.markdown(answer)
                if show_sources:
                    render_chunks_expander(chunks)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "chunks": chunks}
        )


if __name__ == "__main__":
    main()
