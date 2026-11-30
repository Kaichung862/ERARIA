from pathlib import Path
from typing import Any, Dict, List, Optional
import chromadb
from chromadb.utils import embedding_functions
from src.filing_parser import Filing10KParser


class RegulatoryRAGPipeline:
    """
    ChromaDB vector store and retrieval pipeline for WMT & TGT 10-K filings (WBS 1.4).
    Uses BAAI/bge-small-en-v1.5 embeddings and deterministic chunk IDs for
    Auditor-Critic attribution verification.
    """

    def __init__(
        self,
        persist_dir: str = "data/chroma_db",
        collection_name: str = "eraria_sec_filings",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
    ):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embedding_model,
            device="cpu",
            local_files_only=True,
        )
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},
        )
        self.parser = Filing10KParser()

    @staticmethod
    def chunk_text(
        text: str, chunk_size: int = 1200, overlap: int = 200
    ) -> List[str]:
        """Splits narrative filing text into overlapping character chunks."""
        if not text:
            return []

        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + chunk_size, text_len)
            # Snap to nearest newline or space so we don't slice words mid-token
            if end < text_len:
                newline_pos = text.rfind("\n", start + int(chunk_size * 0.7), end)
                space_pos = text.rfind(" ", start + int(chunk_size * 0.7), end)
                snap = newline_pos if newline_pos != -1 else space_pos
                if snap != -1:
                    end = snap

            chunk = text[start:end].strip()
            if len(chunk) > 80:  # Skip tiny header fragments
                chunks.append(chunk)

            if end >= text_len:
                break
            start = max(end - overlap, start + 1)

        return chunks

    def ingest_ticker_10k(
        self, ticker: str, force_refresh: bool = False
    ) -> Dict[str, Any]:
        """Parses, chunks, embeds, and upserts Item 1A & Item 7 for a ticker's 10-K."""
        parsed = self.parser.extract_key_sections(ticker, force_refresh=force_refresh)
        symbol = parsed["ticker"]
        period_end = parsed["period_end"]

        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for section_name, section_text in parsed["sections"].items():
            section_slug = section_name.replace(" ", "_")
            chunks = self.chunk_text(section_text)

            for idx, chunk in enumerate(chunks):
                chunk_id = f"{symbol}_10K_{period_end}_{section_slug}_{idx:04d}"
                ids.append(chunk_id)
                documents.append(chunk)
                metadatas.append(
                    {
                        "chunk_id": chunk_id,
                        "ticker": symbol,
                        "form": parsed["form"],
                        "filing_date": parsed["filing_date"],
                        "period_end": period_end,
                        "section": section_name,
                        "chunk_index": idx,
                    }
                )

        if documents:
            # Upsert in batches of 100
            batch_size = 100
            for i in range(0, len(documents), batch_size):
                self.collection.upsert(
                    ids=ids[i : i + batch_size],
                    documents=documents[i : i + batch_size],
                    metadatas=metadatas[i : i + batch_size],
                )

        return {
            "ticker": symbol,
            "period_end": period_end,
            "item_1a_chars": len(parsed["sections"]["Item 1A"]),
            "item_7_chars": len(parsed["sections"]["Item 7"]),
            "total_chunks_indexed": len(documents),
        }

    def query_disclosures(
        self,
        query_text: str,
        ticker: Optional[str] = None,
        section: Optional[str] = None,
        n_results: int = 4,
    ) -> List[Dict[str, Any]]:
        """
        Semantic search over 10-K disclosures with optional metadata filtering
        by ticker ('WMT'/'TGT') and section ('Item 1A'/'Item 7').
        """
        filters = []
        if ticker:
            filters.append({"ticker": ticker.strip().upper()})
        if section:
            filters.append({"section": section})

        where_clause = None
        if len(filters) == 1:
            where_clause = filters[0]
        elif len(filters) > 1:
            where_clause = {"$and": filters}

        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
            where=where_clause,
        )

        formatted = []
        if not results["ids"] or not results["ids"][0]:
            return formatted

        for i in range(len(results["ids"][0])):
            formatted.append(
                {
                    "chunk_id": results["ids"][0][i],
                    "distance": round(results["distances"][0][i], 4),
                    "metadata": results["metadatas"][0][i],
                    "text": results["documents"][0][i],
                }
            )
        return formatted