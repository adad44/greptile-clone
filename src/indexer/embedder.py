"""
Code embedder using sentence-transformers.

Generates vector embeddings for code chunks to enable
semantic similarity search.
"""

from dataclasses import dataclass
from typing import Sequence
import logging

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


@dataclass
class EmbeddedChunk:
    """A code chunk with its embedding vector."""
    
    content: str
    embedding: NDArray[np.float32]
    metadata: dict
    
    @property
    def dimension(self) -> int:
        """Embedding vector dimension."""
        return len(self.embedding)


class CodeEmbedder:
    """
    Generates embeddings for code chunks using sentence-transformers.
    
    Uses a pre-trained model optimized for code understanding to create
    dense vector representations suitable for similarity search.
    """
    
    # Default model - good balance of quality and speed for code
    DEFAULT_MODEL = "all-MiniLM-L6-v2"
    
    # Alternative models (in order of quality vs speed tradeoff)
    ALTERNATIVE_MODELS = [
        "all-MiniLM-L6-v2",      # Fast, 384 dim, good general purpose
        "all-mpnet-base-v2",     # Better quality, 768 dim, slower
        "microsoft/codebert-base",  # Code-specific, 768 dim
    ]
    
    # Known embedding dimensions
    MODEL_DIMENSIONS = {
        "all-MiniLM-L6-v2": 384,
        "all-MiniLM-L12-v2": 384,
        "all-mpnet-base-v2": 768,
        "microsoft/codebert-base": 768,
        "Salesforce/codet5-base": 768,
    }
    
    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        batch_size: int = 32,
    ):
        """
        Initialize the embedder.
        
        Args:
            model_name: Name of the sentence-transformers model to use.
                       Defaults to a lightweight general-purpose model.
            device: Device to run model on ('cpu', 'cuda', etc.)
                   If None, will auto-detect.
            batch_size: Batch size for embedding multiple texts.
        """
        self.model_name = model_name or self.DEFAULT_MODEL
        self.device = device
        self.batch_size = batch_size
        self._model = None
    
    @property
    def model(self):
        """Lazy-load the embedding model."""
        if self._model is None:
            self._model = self._load_model()
        return self._model
    
    def _load_model(self):
        """Load the sentence-transformers model."""
        try:
            from sentence_transformers import SentenceTransformer
            
            logger.info(f"Loading embedding model: {self.model_name}")
            model = SentenceTransformer(self.model_name, device=self.device)
            logger.info(f"Model loaded. Embedding dimension: {model.get_sentence_embedding_dimension()}")
            
            return model
            
        except ImportError:
            raise ImportError(
                "sentence-transformers is required. "
                "Install with: pip install sentence-transformers"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load model {self.model_name}: {e}")
    
    def embed_text(self, text: str) -> NDArray[np.float32]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector as numpy array
        """
        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,  # L2 normalize for cosine similarity
        )
        return embedding.astype(np.float32)
    
    def embed_batch(
        self,
        texts: Sequence[str],
        show_progress: bool = False,
    ) -> NDArray[np.float32]:
        """
        Generate embeddings for multiple texts efficiently.
        
        Args:
            texts: Sequence of texts to embed
            show_progress: Whether to show a progress bar
            
        Returns:
            Array of embedding vectors (shape: [n_texts, embedding_dim])
        """
        if not texts:
            return np.array([], dtype=np.float32)
        
        embeddings = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )
        return embeddings.astype(np.float32)
    
    def embed_code_chunks(
        self,
        chunks: Sequence,  # Sequence of CodeChunk objects
        show_progress: bool = False,
    ) -> list[EmbeddedChunk]:
        """
        Embed multiple code chunks with their metadata.
        
        Args:
            chunks: Sequence of CodeChunk objects
            show_progress: Whether to show progress bar
            
        Returns:
            List of EmbeddedChunk objects with embeddings
        """
        if not chunks:
            return []
        
        # Prepare texts for embedding
        texts = [
            self.prepare_code_for_embedding(chunk)
            for chunk in chunks
        ]
        
        # Generate embeddings in batch
        embeddings = self.embed_batch(texts, show_progress=show_progress)
        
        # Combine embeddings with metadata
        results = []
        for chunk, embedding in zip(chunks, embeddings):
            metadata = {
                "file_path": chunk.file_path,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "language": chunk.language,
                "chunk_type": chunk.chunk_type,
                "name": chunk.name,
                "docstring": chunk.docstring,
                "parent_name": chunk.parent_name,
            }
            
            results.append(EmbeddedChunk(
                content=chunk.content,
                embedding=embedding,
                metadata=metadata,
            ))
        
        return results
    
    def prepare_code_for_embedding(self, chunk) -> str:
        """
        Prepare a code chunk for embedding.
        
        Formats code with contextual information to improve embedding quality.
        The embedding should capture both the semantic meaning (from docstrings/names)
        and the structural content (from the code itself).
        
        Args:
            chunk: A CodeChunk object
            
        Returns:
            Formatted string ready for embedding
        """
        # Use the chunk's searchable text method if available
        if hasattr(chunk, 'to_searchable_text'):
            return chunk.to_searchable_text()
        
        # Fallback for simple content
        parts = []
        
        if hasattr(chunk, 'name') and chunk.name:
            parts.append(f"{chunk.chunk_type}: {chunk.name}")
        
        if hasattr(chunk, 'docstring') and chunk.docstring:
            parts.append(f"Description: {chunk.docstring}")
        
        parts.append(chunk.content)
        
        return "\n\n".join(parts)
    
    @property
    def embedding_dimension(self) -> int:
        """Get the dimension of embeddings from the current model."""
        # Try to get from loaded model first
        if self._model is not None:
            return self._model.get_sentence_embedding_dimension()
        
        # Fall back to known dimensions
        return self.MODEL_DIMENSIONS.get(self.model_name, 384)
    
    def warmup(self) -> None:
        """
        Warm up the model by running a dummy embedding.
        
        This is useful to pay the model loading cost upfront
        rather than on the first real request.
        """
        _ = self.embed_text("warmup")
        logger.info("Embedder warmed up")


# Singleton instance for reuse
_default_embedder: CodeEmbedder | None = None


def get_embedder(
    model_name: str | None = None,
    device: str | None = None,
) -> CodeEmbedder:
    """
    Get a shared embedder instance.
    
    This reuses the same model instance to avoid repeated loading.
    
    Args:
        model_name: Model name (only used on first call)
        device: Device (only used on first call)
        
    Returns:
        CodeEmbedder instance
    """
    global _default_embedder
    
    if _default_embedder is None:
        _default_embedder = CodeEmbedder(model_name=model_name, device=device)
    
    return _default_embedder
