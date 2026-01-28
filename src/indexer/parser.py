"""
Code parser using tree-sitter for AST-aware parsing.

Extracts meaningful code chunks from source files while preserving
structural information like function boundaries, class definitions, etc.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator
import logging

logger = logging.getLogger(__name__)


@dataclass
class CodeChunk:
    """Represents a parsed chunk of code."""
    
    content: str
    file_path: str
    start_line: int
    end_line: int
    language: str
    chunk_type: str  # e.g., "function", "class", "method", "module"
    name: str | None = None  # Function/class name if applicable
    docstring: str | None = None  # Extracted docstring if available
    parent_name: str | None = None  # Parent class name for methods
    
    @property
    def location(self) -> str:
        """Human-readable location string."""
        return f"{self.file_path}:{self.start_line}-{self.end_line}"
    
    @property
    def qualified_name(self) -> str:
        """Fully qualified name (e.g., ClassName.method_name)."""
        if self.parent_name and self.name:
            return f"{self.parent_name}.{self.name}"
        return self.name or self.chunk_type
    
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
            "docstring": self.docstring,
            "parent_name": self.parent_name,
        }
    
    def to_searchable_text(self) -> str:
        """
        Create a searchable text representation that combines
        name, docstring, and code for better embedding quality.
        """
        parts = []
        
        # Add qualified name for context
        if self.name:
            if self.parent_name:
                parts.append(f"{self.chunk_type}: {self.parent_name}.{self.name}")
            else:
                parts.append(f"{self.chunk_type}: {self.name}")
        
        # Add docstring for semantic context
        if self.docstring:
            parts.append(f"Description: {self.docstring}")
        
        # Add the actual code
        parts.append(self.content)
        
        return "\n\n".join(parts)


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

# Directories to skip during parsing
SKIP_DIRS = {
    "__pycache__",
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "venv",
    ".venv",
    "env",
    ".env",
    "dist",
    "build",
    ".tox",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "egg-info",
    ".eggs",
}


@dataclass
class LanguageConfig:
    """Configuration for parsing a specific language."""
    
    function_types: list[str] = field(default_factory=list)
    class_types: list[str] = field(default_factory=list)
    docstring_types: list[str] = field(default_factory=list)
    name_field: str = "name"


# Tree-sitter node type configurations per language
LANGUAGE_CONFIGS: dict[str, LanguageConfig] = {
    "python": LanguageConfig(
        function_types=["function_definition"],
        class_types=["class_definition"],
        docstring_types=["expression_statement"],  # string as first statement
        name_field="name",
    ),
    "javascript": LanguageConfig(
        function_types=["function_declaration", "arrow_function", "method_definition"],
        class_types=["class_declaration"],
        docstring_types=["comment"],
        name_field="name",
    ),
    "typescript": LanguageConfig(
        function_types=["function_declaration", "arrow_function", "method_definition"],
        class_types=["class_declaration"],
        docstring_types=["comment"],
        name_field="name",
    ),
}


class CodeParser:
    """
    Parser for extracting code chunks from source files.
    
    Uses tree-sitter for AST-aware parsing to extract meaningful
    code units like functions, classes, and logical blocks.
    """
    
    def __init__(self, chunk_size: int = 1500, min_chunk_size: int = 50):
        """
        Initialize the parser.
        
        Args:
            chunk_size: Target maximum size for code chunks (in characters)
            min_chunk_size: Minimum size for a chunk to be included
        """
        self.chunk_size = chunk_size
        self.min_chunk_size = min_chunk_size
        self._parsers: dict = {}  # Cache for tree-sitter parsers
        self._languages: dict = {}  # Cache for loaded languages
        self._tree_sitter_available = self._check_tree_sitter()
    
    def _check_tree_sitter(self) -> bool:
        """Check if tree-sitter is available."""
        try:
            import tree_sitter_python  # noqa: F401
            return True
        except ImportError:
            logger.warning(
                "tree-sitter language grammars not installed. "
                "Using fallback parsing. Install with: "
                "pip install tree-sitter-python tree-sitter-javascript tree-sitter-typescript"
            )
            return False
    
    def detect_language(self, file_path: Path) -> str | None:
        """Detect programming language from file extension."""
        return LANGUAGE_EXTENSIONS.get(file_path.suffix.lower())
    
    def _get_parser(self, language: str):
        """Get or create a tree-sitter parser for the given language."""
        if language in self._parsers:
            return self._parsers[language]
        
        try:
            from tree_sitter import Language, Parser
            
            # Import the appropriate language module
            if language == "python":
                import tree_sitter_python as ts_lang
            elif language == "javascript":
                import tree_sitter_javascript as ts_lang
            elif language == "typescript":
                import tree_sitter_typescript as ts_lang
                # TypeScript module has tsx and typescript
                ts_lang = ts_lang.language_typescript()
                parser = Parser(ts_lang)
                self._parsers[language] = parser
                return parser
            else:
                return None
            
            lang = ts_lang.language()
            parser = Parser(lang)
            self._parsers[language] = parser
            return parser
            
        except ImportError as e:
            logger.debug(f"Could not load tree-sitter for {language}: {e}")
            return None
    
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
        except (UnicodeDecodeError, IOError) as e:
            logger.debug(f"Could not read {file_path}: {e}")
            return
        
        if not content.strip():
            return
        
        # Try tree-sitter parsing first
        if self._tree_sitter_available and language in LANGUAGE_CONFIGS:
            parser = self._get_parser(language)
            if parser:
                try:
                    yield from self._parse_with_tree_sitter(
                        content, str(file_path), language, parser
                    )
                    return
                except Exception as e:
                    logger.debug(f"Tree-sitter parsing failed for {file_path}: {e}")
        
        # Fallback to simple parsing
        yield from self._simple_chunk(content, str(file_path), language)
    
    def _parse_with_tree_sitter(
        self,
        content: str,
        file_path: str,
        language: str,
        parser,
    ) -> Iterator[CodeChunk]:
        """
        Parse content using tree-sitter AST.
        
        Extracts functions, classes, and methods with their docstrings.
        """
        config = LANGUAGE_CONFIGS.get(language)
        if not config:
            yield from self._simple_chunk(content, file_path, language)
            return
        
        tree = parser.parse(content.encode("utf-8"))
        root = tree.root_node
        lines = content.split("\n")
        
        # Track what we've extracted to avoid duplicates
        extracted_ranges: set[tuple[int, int]] = set()
        
        # Extract classes and their methods
        for class_node in self._find_nodes(root, config.class_types):
            class_name = self._get_node_name(class_node, config.name_field)
            class_start = class_node.start_point[0]
            class_end = class_node.end_point[0]
            
            # Get class-level docstring
            class_docstring = self._extract_docstring(class_node, lines, language)
            
            # Extract methods from the class
            method_nodes = list(self._find_nodes(class_node, config.function_types))
            
            if method_nodes:
                # Yield individual methods
                for method_node in method_nodes:
                    method_name = self._get_node_name(method_node, config.name_field)
                    method_start = method_node.start_point[0]
                    method_end = method_node.end_point[0]
                    method_docstring = self._extract_docstring(method_node, lines, language)
                    
                    method_content = "\n".join(lines[method_start:method_end + 1])
                    
                    if len(method_content) >= self.min_chunk_size:
                        extracted_ranges.add((method_start, method_end))
                        yield CodeChunk(
                            content=method_content,
                            file_path=file_path,
                            start_line=method_start + 1,
                            end_line=method_end + 1,
                            language=language,
                            chunk_type="method",
                            name=method_name,
                            docstring=method_docstring,
                            parent_name=class_name,
                        )
                
                # Also yield class signature + docstring as a chunk
                # Find where the first method starts
                first_method_start = min(m.start_point[0] for m in method_nodes)
                class_header = "\n".join(lines[class_start:first_method_start])
                
                if len(class_header.strip()) >= self.min_chunk_size:
                    yield CodeChunk(
                        content=class_header,
                        file_path=file_path,
                        start_line=class_start + 1,
                        end_line=first_method_start,
                        language=language,
                        chunk_type="class",
                        name=class_name,
                        docstring=class_docstring,
                    )
            else:
                # Small class with no methods - yield whole thing
                class_content = "\n".join(lines[class_start:class_end + 1])
                if len(class_content) >= self.min_chunk_size:
                    extracted_ranges.add((class_start, class_end))
                    yield CodeChunk(
                        content=class_content,
                        file_path=file_path,
                        start_line=class_start + 1,
                        end_line=class_end + 1,
                        language=language,
                        chunk_type="class",
                        name=class_name,
                        docstring=class_docstring,
                    )
        
        # Extract standalone functions (not inside classes)
        for func_node in self._find_nodes(root, config.function_types):
            func_start = func_node.start_point[0]
            func_end = func_node.end_point[0]
            
            # Skip if this is inside a class (already extracted as method)
            if self._is_inside_class(func_node, config.class_types):
                continue
            
            # Skip if already extracted
            if any(
                start <= func_start <= end
                for start, end in extracted_ranges
            ):
                continue
            
            func_name = self._get_node_name(func_node, config.name_field)
            func_docstring = self._extract_docstring(func_node, lines, language)
            func_content = "\n".join(lines[func_start:func_end + 1])
            
            if len(func_content) >= self.min_chunk_size:
                extracted_ranges.add((func_start, func_end))
                yield CodeChunk(
                    content=func_content,
                    file_path=file_path,
                    start_line=func_start + 1,
                    end_line=func_end + 1,
                    language=language,
                    chunk_type="function",
                    name=func_name,
                    docstring=func_docstring,
                )
        
        # If we didn't extract anything meaningful, fall back to module-level chunking
        if not extracted_ranges:
            yield from self._simple_chunk(content, file_path, language)
    
    def _find_nodes(self, node, types: list[str]):
        """Recursively find all nodes of given types."""
        if node.type in types:
            yield node
        for child in node.children:
            yield from self._find_nodes(child, types)
    
    def _get_node_name(self, node, name_field: str) -> str | None:
        """Extract the name from a node."""
        for child in node.children:
            if child.type == name_field or child.type == "identifier":
                return child.text.decode("utf-8")
            # For property identifiers in JS/TS
            if child.type == "property_identifier":
                return child.text.decode("utf-8")
        return None
    
    def _is_inside_class(self, node, class_types: list[str]) -> bool:
        """Check if a node is inside a class definition."""
        parent = node.parent
        while parent:
            if parent.type in class_types:
                return True
            parent = parent.parent
        return False
    
    def _extract_docstring(self, node, lines: list[str], language: str) -> str | None:
        """Extract docstring from a function or class node."""
        if language == "python":
            # Python docstrings are the first statement if it's a string
            for child in node.children:
                if child.type == "block":
                    for stmt in child.children:
                        if stmt.type == "expression_statement":
                            for expr in stmt.children:
                                if expr.type == "string":
                                    docstring = expr.text.decode("utf-8")
                                    # Clean up the docstring
                                    docstring = docstring.strip('"""').strip("'''").strip()
                                    return docstring
                        break  # Only check first statement
        elif language in ("javascript", "typescript"):
            # JS/TS docstrings are JSDoc comments before the function
            # Look at the previous sibling
            prev = node.prev_sibling
            if prev and prev.type == "comment":
                comment = prev.text.decode("utf-8")
                if comment.startswith("/**"):
                    # Clean up JSDoc
                    lines_list = comment.split("\n")
                    cleaned = []
                    for line in lines_list:
                        line = line.strip().lstrip("/*").rstrip("*/").strip()
                        if line and not line.startswith("@"):
                            cleaned.append(line)
                    return " ".join(cleaned) if cleaned else None
        return None
    
    def _simple_chunk(
        self, 
        content: str, 
        file_path: str, 
        language: str
    ) -> Iterator[CodeChunk]:
        """
        Simple line-based chunking fallback.
        
        Splits code into chunks based on blank lines and size limits.
        """
        lines = content.split("\n")
        
        if not lines:
            return
        
        # If the file is small enough, yield it as one chunk
        if len(content) <= self.chunk_size:
            yield CodeChunk(
                content=content,
                file_path=file_path,
                start_line=1,
                end_line=len(lines),
                language=language,
                chunk_type="module",
                name=Path(file_path).stem,
            )
            return
        
        # Split into logical chunks at blank lines
        current_chunk: list[str] = []
        chunk_start = 1
        
        for i, line in enumerate(lines, 1):
            current_chunk.append(line)
            chunk_content = "\n".join(current_chunk)
            
            # Check if we should yield this chunk
            is_blank = not line.strip()
            is_large_enough = len(chunk_content) >= self.chunk_size
            is_last_line = i == len(lines)
            
            if (is_blank and is_large_enough) or is_last_line:
                if len(chunk_content.strip()) >= self.min_chunk_size:
                    yield CodeChunk(
                        content=chunk_content.strip(),
                        file_path=file_path,
                        start_line=chunk_start,
                        end_line=i,
                        language=language,
                        chunk_type="block",
                        name=None,
                    )
                current_chunk = []
                chunk_start = i + 1
    
    def parse_directory(
        self, 
        directory: Path, 
        recursive: bool = True,
        show_progress: bool = False,
    ) -> Iterator[CodeChunk]:
        """
        Parse all source files in a directory.
        
        Args:
            directory: Path to the directory
            recursive: Whether to parse subdirectories
            show_progress: Whether to log progress
            
        Yields:
            CodeChunk objects from all parsed files
        """
        directory = Path(directory)
        
        if not directory.is_dir():
            raise ValueError(f"Not a directory: {directory}")
        
        # Collect files first
        files: list[Path] = []
        
        if recursive:
            for file_path in directory.rglob("*"):
                if file_path.is_file() and self._should_parse(file_path):
                    files.append(file_path)
        else:
            for file_path in directory.iterdir():
                if file_path.is_file() and self._should_parse(file_path):
                    files.append(file_path)
        
        if show_progress:
            logger.info(f"Found {len(files)} source files to parse")
        
        for i, file_path in enumerate(files):
            if show_progress and (i + 1) % 100 == 0:
                logger.info(f"Parsed {i + 1}/{len(files)} files")
            yield from self.parse_file(file_path)
    
    def _should_parse(self, file_path: Path) -> bool:
        """Check if a file should be parsed."""
        # Check if it's a supported language
        if not self.detect_language(file_path):
            return False
        
        # Check if it's in a skip directory
        for part in file_path.parts:
            if part in SKIP_DIRS:
                return False
            if part.endswith(".egg-info"):
                return False
        
        return True
