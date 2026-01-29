# Semantic Engine

An AI-powered codebase search and understanding tool. Index your repositories and search them using natural language queries.

## Features

- 🔍 **Semantic Code Search** - Find code by meaning, not just keywords
- 🌳 **AST-Aware Parsing** - Uses tree-sitter for language-aware code analysis
- 🧠 **Embedding Generation** - Converts code into searchable vector representations
- 💾 **Vector Storage** - ChromaDB-powered similarity search
- 🚀 **REST API** - FastAPI backend with GitHub integration
- 🖥️ **CLI Interface** - Index and search from the command line
- 🐙 **GitHub Integration** - Index repos directly from GitHub via API (no clone needed)
- 📋 **PR Summaries** - AI-generated PR analysis with confidence scores and mermaid diagrams
- 🤖 **Automated Code Review** - Detect bugs and post review comments on PRs
- 📦 **Full Repo Ingestion** - Index entire codebases with dependency graphs
- 💬 **@semantic Follow-ups** - Interactive Q&A on review comments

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

### GitHub Setup (Optional)

For private repos and higher rate limits:
```bash
export GITHUB_TOKEN=your_github_token_here
```

Generate token at: https://github.com/settings/tokens

### Usage

#### CLI

```bash
# Index a local repository
greptile index /path/to/your/repo

# Index a GitHub repository (no clone needed!)
greptile github https://github.com/owner/repo
greptile github https://github.com/facebook/react -c react-source

# List your GitHub repositories
greptile github-repos
greptile github-repos -u torvalds -n 10

# Ingest entire repository for semantic analysis
greptile ingest https://github.com/facebook/react
greptile ingest https://github.com/owner/repo --depth 0 -c myproject

# Generate PR summary with AI analysis
greptile pr-summary https://github.com/owner/repo/pull/123
greptile pr-summary https://github.com/facebook/react/pull/12345 --format json

# Run automated code review on a PR
greptile review https://github.com/owner/repo/pull/123
greptile review https://github.com/owner/repo/pull/123 --dry-run  # Preview only

# Interactive follow-ups with @semantic
greptile semantic "why is this risky?" -c "Found duplicate sort key"
greptile semantic "how do I fix this?" -f src/utils.py -l 42

# Search the indexed codebase
greptile search "function that handles user authentication"
greptile search "authentication logic" --language python

# Start the API server
greptile serve
```

#### API

```bash
# Start the server
uvicorn src.api.main:app --reload

# Health check
curl http://localhost:8000/health

# Index a GitHub repo
curl -X POST http://localhost:8000/github/index \
  -H "Content-Type: application/json" \
  -d '{"url": "https://github.com/owner/repo", "collection": "myproject"}'

# Search
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "authentication logic"}'

# List GitHub repos
curl http://localhost:8000/github/repos
curl "http://localhost:8000/github/repos?user=torvalds&limit=10"

# Generate PR summary
curl -X POST http://localhost:8000/github/pr/summary \
  -H "Content-Type: application/json" \
  -d '{"url": "https://github.com/owner/repo/pull/123"}'

# Get PR summary directly
curl "http://localhost:8000/github/pr/owner/repo/123"

# Run automated code review
curl -X POST http://localhost:8000/github/review \
  -H "Content-Type: application/json" \
  -H "Authorization: token YOUR_GITHUB_TOKEN" \
  -d '{"url": "https://github.com/owner/repo/pull/123"}'

# Review with dry run (preview only)
curl -X POST http://localhost:8000/github/review \
  -d '{"url": "https://github.com/owner/repo/pull/123", "dry_run": true}'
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
