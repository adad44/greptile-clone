# Semantic Engine

An AI-powered codebase search and understanding tool. Index your repositories and search them using natural language queries.

## Features

- 🔍 **Semantic Code Search** - Find code by meaning, not just keywords
- 🌳 **AST-Aware Parsing** - Uses tree-sitter for language-aware code analysis
- 🧠 **Embedding Generation** - Converts code into searchable vector representations
- 💾 **Vector Storage** - ChromaDB-powered similarity search
- 🚀 **REST API** - FastAPI backend for easy integration
- 🖥️ **CLI Interface** - Index and search from the command line

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/greptile-clone.git
cd greptile-clone

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install in development mode
pip install -e ".[dev]"
```

### Usage

#### CLI

```bash
# Index a repository
greptile index /path/to/your/repo

# Search the indexed codebase
greptile search "function that handles user authentication"

# Start the API server
greptile serve
```

#### API

```bash
# Start the server
uvicorn src.api.main:app --reload

# Health check
curl http://localhost:8000/health

# Search (once implemented)
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "authentication logic"}'
```

## Project Structure

```
greptile-clone/
├── src/
│   ├── __init__.py
│   ├── cli.py              # CLI entry point
│   ├── indexer/
│   │   ├── __init__.py
│   │   ├── parser.py       # Code parsing with tree-sitter
│   │   └── embedder.py     # Embedding generation
│   ├── search/
│   │   ├── __init__.py
│   │   └── vector_store.py # ChromaDB vector storage
│   └── api/
│       ├── __init__.py
│       └── main.py         # FastAPI application
├── tests/
│   └── __init__.py
├── pyproject.toml
└── README.md
```

## Development

```bash
# Run tests
pytest

# Run with coverage
pytest --cov=src

# Type checking
mypy src

# Linting
ruff check src
```

## Architecture

1. **Parser** - Reads source files and extracts meaningful code chunks using tree-sitter AST parsing
2. **Embedder** - Converts code chunks into vector embeddings using sentence-transformers
3. **Vector Store** - Stores and retrieves embeddings using ChromaDB for similarity search
4. **API** - Exposes search functionality via REST endpoints
5. **CLI** - Provides command-line interface for indexing and searching

## Roadmap

- [ ] Basic file parsing and chunking
- [ ] Embedding generation with sentence-transformers
- [ ] ChromaDB integration for vector storage
- [ ] Search endpoint implementation
- [ ] Multi-language support via tree-sitter grammars
- [ ] Repository indexing via Git
- [ ] Web UI for search interface
- [ ] Caching and incremental indexing

## License

MIT License - see [LICENSE](LICENSE) for details.
