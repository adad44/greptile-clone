"""
Vector store using ChromaDB for similarity search.

Provides persistent storage and retrieval of code embeddings
with metadata filtering capabilities.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
import logging
import uuid

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """A single search result with relevance score."""
    
    content: str
    score: float  # Similarity score (0-1, higher is more similar)
    metadata: dict
    id: str | None = None
    
    @property
    def file_path(self) -> str | None:
        """Get file path from metadata if available."""
        return self.metadata.get("file_path")
    
    @property
    def start_line(self) -> int | None:
        """Get start line from metadata."""
        return self.metadata.get("start_line")
    
    @property
    def end_line(self) -> int | None:
        """Get end line from metadata."""
        return self.metadata.get("end_line")
    
    @property
    def language(self) -> str | None:
        """Get language from metadata."""
        return self.metadata.get("language")
    
    @property
    def chunk_type(self) -> str | None:
        """Get chunk type from metadata."""
        return self.metadata.get("chunk_type")
    
    @property
    def name(self) -> str | None:
        """Get name from metadata."""
        return self.metadata.get("name")
    
    @property
    def location(self) -> str:
        """Human-readable location."""
        file_path = self.file_path or "unknown"
        start = self.start_line or "?"
        end = self.end_line or "?"
        return f"{file_path}:{start}-{end}"
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "content": self.content,
            "score": self.score,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "language": self.language,
            "chunk_type": self.chunk_type,
            "name": self.name,
            "location": self.location,
        }


class VectorStore:
    """
    Vector store for code embeddings using ChromaDB.
    
    Provides:
    - Persistent storage of embeddings with metadata
    - Similarity search with configurable distance metrics
    - Metadata filtering for refined searches
    - Collection management for multiple projects
    """
    
    def __init__(
        self, 
        persist_directory: str | Path = "./chroma_data",
        collection_name: str = "default",
    ):
        """
        Initialize the vector store.
        
        Args:
            persist_directory: Directory for persistent storage
            collection_name: Name of the collection to use
        """
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        self._client = None
        self._collection = None
    
    @property
    def client(self):
        """Lazy-load ChromaDB client."""
        if self._client is None:
            self._client = self._init_client()
        return self._client
    
    @property
    def collection(self):
        """Get or create the current collection."""
        if self._collection is None:
            self._collection = self._get_or_create_collection()
        return self._collection
    
    def _init_client(self):
        """Initialize ChromaDB client with persistence."""
        try:
            import chromadb
            from chromadb.config import Settings
            
            # Ensure directory exists
            self.persist_directory.mkdir(parents=True, exist_ok=True)
            
            # Create persistent client
            client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                ),
            )
            
            logger.info(f"ChromaDB initialized at {self.persist_directory}")
            return client
            
        except ImportError:
            raise ImportError(
                "chromadb is required. Install with: pip install chromadb"
            )
    
    def _get_or_create_collection(self):
        """Get existing collection or create new one."""
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",  # Use cosine similarity
                "description": "Code embeddings for semantic search",
            },
        )
    
    def set_collection(self, name: str) -> None:
        """
        Switch to a different collection.
        
        Args:
            name: Name of the collection to use
        """
        self.collection_name = name
        self._collection = None  # Reset to trigger lazy load
    
    def add(
        self,
        embeddings: NDArray[np.float32] | Sequence[Sequence[float]],
        documents: Sequence[str],
        metadatas: Sequence[dict] | None = None,
        ids: Sequence[str] | None = None,
    ) -> list[str]:
        """
        Add embeddings to the vector store.
        
        Args:
            embeddings: Array of embedding vectors
            documents: Original text documents
            metadatas: Metadata for each document
            ids: Unique IDs for each document (auto-generated if not provided)
            
        Returns:
            List of IDs for the added documents
        """
        if len(embeddings) == 0:
            return []
        
        # Generate IDs if not provided
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in documents]
        
        # Convert numpy array to list if needed
        if isinstance(embeddings, np.ndarray):
            embeddings = embeddings.tolist()
        
        # Clean metadata - ChromaDB doesn't allow None values
        if metadatas:
            clean_metadatas = []
            for meta in metadatas:
                clean_meta = {
                    k: v if v is not None else ""
                    for k, v in meta.items()
                }
                clean_metadatas.append(clean_meta)
            metadatas = clean_metadatas
        
        # Add to collection
        self.collection.add(
            embeddings=embeddings,
            documents=list(documents),
            metadatas=metadatas,
            ids=list(ids),
        )
        
        logger.debug(f"Added {len(documents)} documents to collection '{self.collection_name}'")
        return list(ids)
    
    def add_chunks(
        self,
        embedded_chunks: Sequence,  # Sequence of EmbeddedChunk
    ) -> list[str]:
        """
        Add embedded code chunks to the store.
        
        Args:
            embedded_chunks: Sequence of EmbeddedChunk objects
            
        Returns:
            List of IDs for the added chunks
        """
        if not embedded_chunks:
            return []
        
        embeddings = np.array([c.embedding for c in embedded_chunks])
        documents = [c.content for c in embedded_chunks]
        metadatas = [c.metadata for c in embedded_chunks]
        
        return self.add(
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
    
    def search(
        self,
        query_embedding: NDArray[np.float32] | Sequence[float],
        n_results: int = 10,
        where: dict[str, Any] | None = None,
        where_document: dict[str, Any] | None = None,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        """
        Search for similar documents.
        
        Args:
            query_embedding: Query vector
            n_results: Maximum number of results
            where: Metadata filter conditions
            where_document: Document content filter conditions
            min_score: Minimum similarity score (0-1)
            
        Returns:
            List of SearchResult objects sorted by relevance
        """
        # Convert to list if numpy array
        if isinstance(query_embedding, np.ndarray):
            query_embedding = query_embedding.tolist()
        
        # Query the collection
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
            where_document=where_document,
            include=["documents", "metadatas", "distances"],
        )
        
        return self._parse_results(results, min_score)
    
    def search_by_text(
        self,
        query_text: str,
        embedder,  # CodeEmbedder instance
        n_results: int = 10,
        where: dict[str, Any] | None = None,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        """
        Search using a text query (will be embedded automatically).
        
        Args:
            query_text: Natural language search query
            embedder: CodeEmbedder instance for generating query embedding
            n_results: Maximum number of results
            where: Metadata filter conditions
            min_score: Minimum similarity score
            
        Returns:
            List of SearchResult objects
        """
        query_embedding = embedder.embed_text(query_text)
        return self.search(
            query_embedding=query_embedding,
            n_results=n_results,
            where=where,
            min_score=min_score,
        )
    
    def _parse_results(
        self,
        raw_results: dict,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        """Parse ChromaDB results into SearchResult objects."""
        results = []
        
        # ChromaDB returns nested lists (one per query)
        documents = raw_results.get("documents", [[]])[0]
        distances = raw_results.get("distances", [[]])[0]
        metadatas = raw_results.get("metadatas", [[]])[0]
        ids = raw_results.get("ids", [[]])[0]
        
        for doc, dist, meta, id_ in zip(documents, distances, metadatas, ids):
            # Convert cosine distance to similarity score
            # Cosine distance is 1 - cosine_similarity for normalized vectors
            score = 1 - dist
            
            if score >= min_score:
                results.append(SearchResult(
                    content=doc,
                    score=score,
                    metadata=meta or {},
                    id=id_,
                ))
        
        return results
    
    def delete(
        self,
        ids: Sequence[str] | None = None,
        where: dict[str, Any] | None = None,
    ) -> None:
        """
        Delete documents from the store.
        
        Args:
            ids: Specific document IDs to delete
            where: Metadata filter for bulk deletion
        """
        if ids:
            self.collection.delete(ids=list(ids))
            logger.debug(f"Deleted {len(ids)} documents by ID")
        elif where:
            self.collection.delete(where=where)
            logger.debug(f"Deleted documents matching filter: {where}")
    
    def delete_by_file(self, file_path: str) -> None:
        """
        Delete all chunks from a specific file.
        
        Args:
            file_path: Path of the file to delete chunks for
        """
        self.delete(where={"file_path": file_path})
    
    def count(self) -> int:
        """Get the number of documents in the collection."""
        return self.collection.count()
    
    def list_collections(self) -> list[str]:
        """List all available collections."""
        collections = self.client.list_collections()
        return [c.name for c in collections]
    
    def get_collection_info(self, name: str | None = None) -> dict:
        """
        Get information about a collection.
        
        Args:
            name: Collection name (defaults to current)
            
        Returns:
            Dict with collection metadata and stats
        """
        name = name or self.collection_name
        try:
            collection = self.client.get_collection(name)
            return {
                "name": name,
                "count": collection.count(),
                "metadata": collection.metadata,
            }
        except Exception:
            return {"name": name, "count": 0, "metadata": {}}
    
    def delete_collection(self, name: str | None = None) -> None:
        """
        Delete a collection.
        
        Args:
            name: Collection to delete (defaults to current)
        """
        name = name or self.collection_name
        
        try:
            self.client.delete_collection(name)
            logger.info(f"Deleted collection '{name}'")
            
            # Reset current collection if it was deleted
            if name == self.collection_name:
                self._collection = None
        except Exception as e:
            logger.warning(f"Could not delete collection '{name}': {e}")
    
    def reset(self) -> None:
        """Reset the entire database (delete all collections)."""
        self.client.reset()
        self._collection = None
        logger.info("Database reset")


# Singleton instance for reuse
_default_store: VectorStore | None = None


def get_vector_store(
    persist_directory: str | Path = "./chroma_data",
    collection_name: str = "default",
) -> VectorStore:
    """
    Get a shared vector store instance.
    
    Args:
        persist_directory: Storage directory
        collection_name: Collection to use
        
    Returns:
        VectorStore instance
    """
    global _default_store
    
    if _default_store is None:
        _default_store = VectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
    elif _default_store.collection_name != collection_name:
        _default_store.set_collection(collection_name)
    
    return _default_store
