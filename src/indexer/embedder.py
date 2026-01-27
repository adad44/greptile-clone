"""
Code embedder using sentence-transformers.

Generates vector embeddings for code chunks to enable
semantic similarity search.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray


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
    
    # Code-specific models (alternatives)
    CODE_MODELS = [
        "microsoft/codebert-base",
        "Salesforce/codet5-base",
        "sentence-transformers/all-mpnet-base-v2",
    ]
    
    def __init__(self, model_name: str | None = None):
        """
        Initialize the embedder.
        
        Args:
            model_name: Name of the sentence-transformers model to use.
                       Defaults to a lightweight general-purpose model.
        """
        self.model_name = model_name or self.DEFAULT_MODEL
        self._model = None
    
    @property
    def model(self):
        """Lazy-load the embedding model."""
        if self._model is None:
            self._model = self._load_model()
        return self._model
    
    def _load_model(self):
        """
        Load the sentence-transformers model.
        
        TODO: Implement model loading
        """
        # Placeholder - actual implementation would be:
        # from sentence_transformers import SentenceTransformer
        # return SentenceTransformer(self.model_name)
        raise NotImplementedError(
            "Model loading not yet implemented. "
            "Install sentence-transformers and implement _load_model()"
        )
    
    def embed_text(self, text: str) -> NDArray[np.float32]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector as numpy array
        """
        embeddings = self.embed_batch([text])
        return embeddings[0]
    
    def embed_batch(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: Sequence of texts to embed
            
        Returns:
            Array of embedding vectors (shape: [n_texts, embedding_dim])
        """
        # TODO: Implement batch embedding
        # return self.model.encode(texts, convert_to_numpy=True)
        raise NotImplementedError("Batch embedding not yet implemented")
    
    def embed_code_chunk(
        self, 
        content: str, 
        metadata: dict | None = None
    ) -> EmbeddedChunk:
        """
        Embed a code chunk with optional metadata.
        
        Args:
            content: The code content to embed
            metadata: Additional metadata to store with the embedding
            
        Returns:
            EmbeddedChunk with embedding and metadata
        """
        embedding = self.embed_text(content)
        return EmbeddedChunk(
            content=content,
            embedding=embedding,
            metadata=metadata or {},
        )
    
    def prepare_code_for_embedding(self, code: str, context: str = "") -> str:
        """
        Prepare code for embedding by adding context.
        
        Formats code with optional context to improve embedding quality.
        
        Args:
            code: The code snippet
            context: Additional context (file path, function name, etc.)
            
        Returns:
            Formatted string ready for embedding
        """
        if context:
            return f"{context}\n\n{code}"
        return code
    
    @property
    def embedding_dimension(self) -> int:
        """Get the dimension of embeddings from the current model."""
        # Common dimensions:
        # - all-MiniLM-L6-v2: 384
        # - all-mpnet-base-v2: 768
        # - codebert-base: 768
        model_dimensions = {
            "all-MiniLM-L6-v2": 384,
            "all-mpnet-base-v2": 768,
            "microsoft/codebert-base": 768,
        }
        return model_dimensions.get(self.model_name, 384)
