"""
Full repository ingestion system for semantic-engine.

Features:
- Clone entire repositories (not just PR diffs)
- Parse all source files
- Build code dependency graph
- Store in vector DB with relationships
- Cross-file context for reviews
"""

import ast
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import networkx as nx


@dataclass
class CodeSymbol:
    """Represents a symbol in the codebase (function, class, variable)."""
    name: str
    symbol_type: str  # function, class, method, variable, import
    file_path: str
    line_start: int
    line_end: int
    code: str
    docstring: Optional[str] = None
    parent: Optional[str] = None  # Parent class/function name
    children: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)  # Other symbols it uses
    
    @property
    def full_name(self) -> str:
        if self.parent:
            return f"{self.parent}.{self.name}"
        return self.name
    
    @property
    def location(self) -> str:
        return f"{self.file_path}:{self.line_start}-{self.line_end}"


@dataclass
class FileInfo:
    """Information about a source file."""
    path: str
    language: str
    content: str
    symbols: list[CodeSymbol] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    exported_symbols: list[str] = field(default_factory=list)


class RepoIngestor:
    """Ingest entire repositories for semantic analysis."""
    
    def __init__(self, base_dir: str = "./ingested_repos"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)
        self.graph = nx.DiGraph()  # Dependency graph
    
    def ingest_repo(
        self,
        repo_url: str,
        branch: Optional[str] = None,
        depth: int = 1,
        exclude_patterns: Optional[list[str]] = None
    ) -> str:
        """
        Clone and ingest a full repository.
        
        Args:
            repo_url: GitHub repo URL
            branch: Branch to clone (default: default branch)
            depth: Git clone depth (1 for shallow, None for full)
            exclude_patterns: Patterns to exclude (e.g., ['test_', '*.min.js'])
        
        Returns:
            Collection name for the ingested repo
        """
        # Extract repo name from URL
        repo_name = self._extract_repo_name(repo_url)
        collection_name = f"repo_{repo_name}"
        
        with tempfile.TemporaryDirectory() as tmpdir:
            clone_path = Path(tmpdir) / repo_name
            
            # Clone the repo
            self._clone_repo(repo_url, clone_path, branch, depth)
            
            # Parse all source files
            files = self._discover_files(clone_path, exclude_patterns)
            
            # Build symbol index and dependency graph
            self._build_index(files, collection_name)
            
            # Store in vector database
            self._store_in_vector_db(files, collection_name)
            
        return collection_name
    
    def _extract_repo_name(self, url: str) -> str:
        """Extract repo name from GitHub URL."""
        match = re.search(r'github\.com/([^/]+)/([^/]+?)(?:\.git)?/?$', url)
        if match:
            return f"{match.group(1)}_{match.group(2)}"
        raise ValueError(f"Invalid GitHub URL: {url}")
    
    def _clone_repo(
        self,
        url: str,
        dest: Path,
        branch: Optional[str],
        depth: Optional[int]
    ) -> None:
        """Clone a git repository."""
        cmd = ["git", "clone"]
        
        if depth:
            cmd.extend(["--depth", str(depth)])
        if branch:
            cmd.extend(["--branch", branch])
        
        cmd.extend([url, str(dest)])
        
        subprocess.run(cmd, check=True, capture_output=True)
    
    def _discover_files(
        self,
        repo_path: Path,
        exclude_patterns: Optional[list[str]] = None
    ) -> list[FileInfo]:
        """Discover and parse all source files in the repo."""
        files = []
        exclude = exclude_patterns or []
        
        # Supported languages
        extensions = {
            '.py': 'python',
            '.js': 'javascript',
            '.ts': 'typescript',
            '.jsx': 'jsx',
            '.tsx': 'tsx',
            '.go': 'go',
            '.rs': 'rust',
            '.java': 'java',
        }
        
        for ext, lang in extensions.items():
            for file_path in repo_path.rglob(f"*{ext}"):
                # Check exclusion patterns
                rel_path = str(file_path.relative_to(repo_path))
                if any(re.search(pattern, rel_path) for pattern in exclude):
                    continue
                
                # Skip common directories
                if any(part.startswith('.') for part in file_path.parts):
                    continue
                if 'node_modules' in str(file_path):
                    continue
                if '__pycache__' in str(file_path):
                    continue
                
                try:
                    content = file_path.read_text(encoding='utf-8', errors='ignore')
                    
                    file_info = FileInfo(
                        path=rel_path,
                        language=lang,
                        content=content,
                    )
                    
                    # Parse based on language
                    if lang == 'python':
                        self._parse_python_file(file_info)
                    
                    files.append(file_info)
                    
                except Exception as e:
                    print(f"Warning: Could not read {rel_path}: {e}")
        
        return files
    
    def _parse_python_file(self, file_info: FileInfo) -> None:
        """Parse a Python file and extract symbols."""
        try:
            tree = ast.parse(file_info.content)
        except SyntaxError:
            return
        
        # Track imports
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    file_info.imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for alias in node.names:
                    file_info.imports.append(f"{module}.{alias.name}")
        
        # Extract top-level symbols
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                symbol = CodeSymbol(
                    name=node.name,
                    symbol_type="function",
                    file_path=file_info.path,
                    line_start=node.lineno,
                    line_end=node.end_lineno or node.lineno,
                    code=ast.unparse(node),
                    docstring=ast.get_docstring(node),
                )
                file_info.symbols.append(symbol)
                file_info.exported_symbols.append(node.name)
                
                # Find dependencies (other functions/classes called)
                symbol.dependencies = self._find_dependencies(node)
                
            elif isinstance(node, ast.ClassDef):
                class_symbol = CodeSymbol(
                    name=node.name,
                    symbol_type="class",
                    file_path=file_info.path,
                    line_start=node.lineno,
                    line_end=node.end_lineno or node.lineno,
                    code=ast.unparse(node),
                    docstring=ast.get_docstring(node),
                )
                file_info.symbols.append(class_symbol)
                file_info.exported_symbols.append(node.name)
                
                # Parse methods
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        method = CodeSymbol(
                            name=item.name,
                            symbol_type="method",
                            file_path=file_info.path,
                            line_start=item.lineno,
                            line_end=item.end_lineno or item.lineno,
                            code=ast.unparse(item),
                            docstring=ast.get_docstring(item),
                            parent=node.name,
                        )
                        method.dependencies = self._find_dependencies(item)
                        file_info.symbols.append(method)
                        class_symbol.children.append(item.name)
    
    def _find_dependencies(self, node: ast.AST) -> list[str]:
        """Find function/class dependencies within a node."""
        deps = []
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Name):
                    deps.append(child.func.id)
                elif isinstance(child.func, ast.Attribute):
                    deps.append(child.func.attr)
        return list(set(deps))
    
    def _build_index(self, files: list[FileInfo], collection_name: str) -> None:
        """Build the dependency graph and symbol index."""
        self.graph.clear()
        
        # Add file nodes
        for file_info in files:
            self.graph.add_node(
                f"file:{file_info.path}",
                type="file",
                language=file_info.language,
            )
            
            # Add symbol nodes
            for symbol in file_info.symbols:
                node_id = f"symbol:{file_info.path}:{symbol.full_name}"
                self.graph.add_node(
                    node_id,
                    type=symbol.symbol_type,
                    name=symbol.name,
                    file=file_info.path,
                    line=symbol.line_start,
                )
                
                # Link symbol to file
                self.graph.add_edge(
                    f"file:{file_info.path}",
                    node_id,
                    relation="contains"
                )
                
                # Link dependencies
                for dep in symbol.dependencies:
                    # Try to find the dependency in our graph
                    dep_node = self._find_symbol_node(dep, files)
                    if dep_node:
                        self.graph.add_edge(node_id, dep_node, relation="calls")
    
    def _find_symbol_node(self, name: str, files: list[FileInfo]) -> Optional[str]:
        """Find a symbol node by name across all files."""
        for file_info in files:
            for symbol in file_info.symbols:
                if symbol.name == name or symbol.full_name == name:
                    return f"symbol:{file_info.path}:{symbol.full_name}"
        return None
    
    def _store_in_vector_db(self, files: list[FileInfo], collection_name: str) -> None:
        """Store files and symbols in vector database."""
        from src.indexer.parser import CodeParser
        from src.indexer.embedder import get_embedder
        from src.search.vector_store import VectorStore
        
        parser = CodeParser()
        embedder = get_embedder()
        store = VectorStore(collection_name=collection_name)
        
        all_chunks = []
        
        for file_info in files:
            # Parse file into chunks
            try:
                chunks = list(parser.parse_string(file_info.content, filename=file_info.path))
                all_chunks.extend(chunks)
            except Exception as e:
                print(f"Warning: Could not parse {file_info.path}: {e}")
        
        if all_chunks:
            # Generate embeddings
            embedded = embedder.embed_code_chunks(all_chunks, show_progress=True)
            
            # Clear existing and store new
            if store.count() > 0:
                store.delete_collection()
                store.set_collection(collection_name)
            
            store.add_chunks(embedded)
            
            print(f"Indexed {len(all_chunks)} chunks from {len(files)} files")
    
    def get_related_symbols(self, symbol_name: str, depth: int = 1) -> list[str]:
        """Get symbols related to the given symbol (callers, callees)."""
        related = []
        
        # Find the node
        target_node = None
        for node in self.graph.nodes():
            if node.startswith("symbol:") and symbol_name in node:
                target_node = node
                break
        
        if not target_node:
            return related
        
        # Get neighbors up to depth
        for _, neighbor, data in self.graph.edges(target_node, data=True):
            related.append(neighbor)
            if depth > 1:
                related.extend(self.get_related_symbols(neighbor, depth - 1))
        
        return list(set(related))
    
    def get_impacted_files(self, changed_file: str) -> list[str]:
        """Get files that might be impacted by changes to a file."""
        impacted = []
        
        file_node = f"file:{changed_file}"
        if file_node not in self.graph:
            return impacted
        
        # Find files that import from or depend on this file
        for node in self.graph.nodes():
            if node.startswith("file:") and node != file_node:
                # Check if there's a path between these files
                try:
                    if nx.has_path(self.graph, file_node, node):
                        impacted.append(node.replace("file:", ""))
                except:
                    pass
        
        return impacted


def ingest_repo(repo_url: str, collection_name: Optional[str] = None) -> str:
    """
    Convenience function to ingest a repository.
    
    Args:
        repo_url: GitHub repository URL
        collection_name: Optional custom collection name
    
    Returns:
        Collection name used for storage
    """
    ingestor = RepoIngestor()
    
    print(f"🚀 Ingesting repository: {repo_url}")
    print()
    
    collection = ingestor.ingest_repo(repo_url)
    
    print(f"\n✅ Repository ingested successfully!")
    print(f"   Collection: {collection}")
    print(f"   Graph nodes: {ingestor.graph.number_of_nodes()}")
    print(f"   Graph edges: {ingestor.graph.number_of_edges()}")
    
    return collection
