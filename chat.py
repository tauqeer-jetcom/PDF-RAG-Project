import argparse

import chromadb
from google.genai import errors, types

from config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBED_MODEL,
    FALLBACK_CHAT_MODELS,
    TOP_K,
    get_genai_client,
)

SYSTEM_PROMPT = """You are a helpful assistant answering questions about uploaded PDF documents.
Use ONLY the provided context chunks to answer the user's question.
- Cite your sources inline like [Page 2] or [12thFailJobs.pdf, Page 2].
- If the context does not contain enough information to answer the question, reply:
  "I couldn't find that in the uploaded PDF."
- Do not use outside knowledge or guess missing details."""


def get_collection():
    """Open the persistent ChromaDB collection created by ingest.py."""
    chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return chroma.get_collection(name=COLLECTION_NAME)


def retrieve_chunks(
    client,
    collection,
    query: str,
    source_filter: str | None = None,
    top_k: int = TOP_K,
) -> list[dict]:
    """Embed the query and return top-K matching chunks with metadata and similarity."""
    embed_resp = client.models.embed_content(
        model=EMBED_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    query_vector = embed_resp.embeddings[0].values

    query_kwargs: dict = {
        "query_embeddings": [query_vector],
        "n_results": top_k,
        "include": ["documents", "metadatas", "distances"],
    }
    if source_filter:
        query_kwargs["where"] = {"source": source_filter}

    results = collection.query(**query_kwargs)
    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []
    distances = results["distances"][0] if results["distances"] else []

    chunks: list[dict] = []
    for text, meta, dist in zip(docs, metas, distances):
        chunks.append(
            {
                "text": text,
                "source": meta.get("source", "unknown"),
                "page": meta.get("page", "?"),
                "similarity": round(1.0 - dist, 3),
            }
        )
    return chunks


def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a clean context block for the LLM."""
    sections = []
    for i, chunk in enumerate(chunks, start=1):
        sections.append(
            f"[Chunk {i} | Source: {chunk['source']}, Page {chunk['page']}]\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(sections)


def generate_answer(client, question: str, chunks: list[dict]) -> str:
    """Generate a grounded answer from retrieved chunks with 503 fallback."""
    if not chunks:
        return "I couldn't find that in the uploaded PDF."

    prompt = f"Context:\n{format_context(chunks)}\n\nUser Question: {question}"
    last_error: Exception | None = None
    for model_name in FALLBACK_CHAT_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.1,
                ),
            )
            return (response.text or "").strip()
        except errors.ServerError as exc:
            last_error = exc
            continue
    raise last_error  # type: ignore[misc]


def print_retrieved(chunks: list[dict]) -> None:
    """Show which chunks the retriever surfaced so retrieval quality is always visible."""
    print("\n--- Retrieved Context ---")
    for i, c in enumerate(chunks, start=1):
        preview = c["text"].replace("\n", " ")[:110]
        print(f"  {i}. {c['source']} (p.{c['page']}, sim={c['similarity']}): {preview}...")
    print("-------------------------")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with your ingested PDFs.")
    parser.add_argument("--source", help="Optional PDF filename filter (e.g. 12thFailJobs.pdf)")
    parser.add_argument("--question", help="Ask a single question and exit")
    parser.add_argument("--hide-sources", action="store_true", help="Hide retrieved chunk previews")
    args = parser.parse_args()

    client = get_genai_client()
    collection = get_collection()

    if args.question:
        chunks = retrieve_chunks(client, collection, args.question, source_filter=args.source)
        if not args.hide_sources:
            print_retrieved(chunks)
        print(f"\nAnswer:\n{generate_answer(client, args.question, chunks)}")
        return

    print("PDF RAG Chat ready! Type 'exit' or 'quit' to stop.")
    if args.source:
        print(f"Filtering to source: {args.source}")

    while True:
        try:
            question = input("\nAsk: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Bye!")
            break

        chunks = retrieve_chunks(client, collection, question, source_filter=args.source)
        if not args.hide_sources:
            print_retrieved(chunks)
        answer = generate_answer(client, question, chunks)
        print(f"\nAnswer:\n{answer}")


if __name__ == "__main__":
    main()
