import sys
from pathlib import Path

import chromadb
import pymupdf
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DATA_DIR,
    EMBED_BATCH_SIZE,
    EMBED_MODEL,
    get_genai_client,
)


def extract_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Extract non-empty (1-indexed page_number, text) pairs from a PDF."""
    pages: list[tuple[int, str]] = []
    with pymupdf.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append((page_idx, text))
    return pages


def chunk_pages(pdf_name: str, pages: list[tuple[int, str]]) -> list[dict]:
    """Split extracted pages into overlapping chunks while preserving page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
    )

    chunks: list[dict] = []
    for page_num, page_text in pages:
        for chunk_idx, piece in enumerate(splitter.split_text(page_text)):
            chunks.append(
                {
                    "id": f"{pdf_name}_p{page_num}_c{chunk_idx}",
                    "text": piece,
                    "metadata": {
                        "source": pdf_name,
                        "page": page_num,
                        "chunk_index": chunk_idx,
                    },
                }
            )
    return chunks


def embed_documents(client, texts: list[str]) -> list[list[float]]:
    """Embed document chunks in batches using Gemini's retrieval document task type."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start : start + EMBED_BATCH_SIZE]
        response = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        vectors.extend(item.values for item in response.embeddings)
    return vectors


def ingest_pdf(pdf_path: Path, client, collection) -> int:
    """Parse, chunk, embed, and upsert one PDF into ChromaDB."""
    pages = extract_pdf_pages(pdf_path)
    if not pages:
        print(f"Skipping {pdf_path.name}: no extractable text found.")
        return 0

    chunks = chunk_pages(pdf_path.name, pages)
    print(f"\n[{pdf_path.name}] Extracted {len(pages)} pages -> {len(chunks)} chunks")
    for sample in chunks[:2]:
        preview = sample["text"].replace("\n", " ")[:120]
        print(f"  Sample {sample['id']} (p.{sample['metadata']['page']}): {preview}...")

    texts = [c["text"] for c in chunks]
    embeddings = embed_documents(client, texts)

    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[c["metadata"] for c in chunks],
    )
    return len(chunks)


def main() -> None:
    if len(sys.argv) > 1:
        pdf_paths = [Path(p) for p in sys.argv[1:]]
    else:
        pdf_paths = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_paths:
        print(f"No PDFs found. Drop a .pdf file into {DATA_DIR} and run again.")
        return

    client = get_genai_client()
    chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    total_chunks = 0
    for pdf_path in pdf_paths:
        if not pdf_path.exists():
            print(f"File not found: {pdf_path}")
            continue
        total_chunks += ingest_pdf(pdf_path, client, collection)

    print(f"\nDone! Upserted {total_chunks} chunks into {CHROMA_DIR} (collection='{COLLECTION_NAME}').")


if __name__ == "__main__":
    main()
