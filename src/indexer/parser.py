"""
Code parser using tree-sitter for AST-aware parsing.

Extracts meaningful code chunks from source files while preserving
structural information like function boundaries, class definitions, etc.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass
class CodeChunk:
    """Represents a parsed chunk of code."""
    
    content: str
    file_path: str
    start_line: int
    end_line: int
    language: str
    chunk_type: str  # e.g., "function", "class", "module", "block"
    name: str | None = None  # Function/class name if applicable
    
    @property
    def location(self) -> str:
        """Human-readable location string."""
        return f"{self.file_path}:{self.start_line}-{self.end_line}"
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "content": self.content,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "language": self.language,
            "chunk_type": self.chunk_type,
            "name": self.name,
        }


# Language extensions mapping
LANGUAGE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".jsx": "javascript",
    ".tsx": "typescript",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".cpp": "cpp",
    ".c": "c",
    ".h": "c",
    ".hpp": "cpp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".kt": "kotlin",
    ".scala": "scala",
    ".cs": "csharp",
}


class CodeParser:
    """
    Parser for extracting code chunks from source files.
    
    Uses tree-sitter for AST-aware parsing to extract meaningful
    code units like functions, classes, and logical blocks.
    """
    
    def __init__(self, chunk_size: int = 512):
        """
        Initialize the parser.
        
        Args:
            chunk_size: Target maximum size for code chunks (in approximate tokens)
        """
        self.chunk_size = chunk_size
        self._parsers: dict = {}  # Cache for tree-sitter parsers
    
    def detect_language(self, file_path: Path) -> str | None:
        """Detect programming language from file extension."""
        return LANGUAGE_EXTENSIONS.get(file_path.suffix.lower())
    
    def parse_file(self, file_path: Path) -> Iterator[CodeChunk]:
        """
        Parse a single source file into code chunks.
        
        Args:
            file_path: Path to the source file
            
        Yields:
            CodeChunk objects for each meaningful code unit
        """
        language = self.detect_language(file_path)
        if language is None:
            return
        
        try:
            content = file_path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, IOError):
            return
        
        # TODO: Implement tree-sitter parsing
        # For now, use a simple line-based chunking strategy
        yield from self._simple_chunk(content, str(file_path), language)
    
    def _simple_chunk(
        self, 
        content: str, 
        file_path: str, 
        language: str
    ) -> Iterator[CodeChunk]:
        """
        Simple line-based chunking fallback.
        
        TODO: Replace with tree-sitter AST-aware chunking.
        """
        lines = content.split("\n")
        
        if not lines:
            return
        
        # For now, yield the entire file as one chunk
        # This should be replaced with proper AST-based chunking
        yield CodeChunk(
            content=content,
            file_path=file_path,
            start_line=1,
            end_line=len(lines),
            language=language,
            chunk_type="module",
            name=Path(file_path).stem,
        )
    
    def parse_directory(
        self, 
        directory: Path, 
        recursive: bool = True
    ) -> Iterator[CodeChunk]:
        """
        Parse all source files in a directory.
        
        Args:
            directory: Path to the directory
            recursive: Whether to parse subdirectories
            
        Yields:
            CodeChunk objects from all parsed files
        """
        pattern = "**/*" if recursive else "*"
        
        for file_path in directory.glob(pattern):
            if file_path.is_file() and self.detect_language(file_path):
                yield from self.parse_file(file_path)
    
    def _init_tree_sitter(self, language: str) -> None:
        """
        Initialize tree-sitter parser for a language.
        
        TODO: Implement tree-sitter initialization
        - Load language grammar
        - Create parser instance
        - Cache for reuse
        """
        pass
    
    def _parse_with_tree_sitter(
        self, 
        content: str, 
        file_path: str, 
        language: str
    ) -> Iterator[CodeChunk]:
        """
        Parse content using tree-sitter AST.
        
        TODO: Implement AST-aware parsing
        - Parse source into AST
        - Walk tree to find function/class definitions
        - Extract chunks with context
        - Handle nested structures
        """
        raise NotImplementedError("Tree-sitter parsing not yet implemented")
