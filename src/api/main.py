"""
FastAPI application for greptile-clone REST API.

Provides endpoints for:
- Health checks
- Indexing repositories
- Searching code
- Managing collections
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
import logging

from fastapi import FastAPI, HTTPException, status, BackgroundTasks, Request
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Configuration from environment
DATA_DIR = os.environ.get("GREPTILE_DATA_DIR", "./chroma_data")
DEFAULT_MODEL = os.environ.get("GREPTILE_MODEL", "all-MiniLM-L6-v2")


# ============================================================================
# Request/Response Models
# ============================================================================

class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    version: str = "0.1.0"
    data_dir: str = DATA_DIR


class SearchRequest(BaseModel):
    """Search request payload."""
    query: str = Field(..., min_length=1, description="Natural language search query")
    collection: str = Field(default="default", description="Collection to search")
    limit: int = Field(default=10, ge=1, le=100, description="Maximum results to return")
    threshold: float = Field(default=0.3, ge=0, le=1, description="Minimum similarity score")
    language: str | None = Field(default=None, description="Filter by programming language")
    chunk_type: str | None = Field(default=None, description="Filter by chunk type (function, class, method)")


class SearchResultItem(BaseModel):
    """Single search result."""
    content: str
    score: float
    file_path: str | None
    start_line: int | None
    end_line: int | None
    language: str | None
    chunk_type: str | None
    name: str | None
    docstring: str | None
    location: str


class SearchResponse(BaseModel):
    """Search response payload."""
    query: str
    collection: str
    results: list[SearchResultItem]
    total: int


class IndexRequest(BaseModel):
    """Index request payload."""
    path: str = Field(..., description="Path to repository or directory")
    collection: str = Field(default="default", description="Collection name")
    recursive: bool = Field(default=True, description="Index subdirectories")
    clear_existing: bool = Field(default=True, description="Clear existing collection data")


class IndexResponse(BaseModel):
    """Index response payload."""
    status: str
    message: str
    path: str
    collection: str
    files_indexed: int = 0
    chunks_created: int = 0


class IndexProgressResponse(BaseModel):
    """Index progress for async indexing."""
    status: str  # pending, running, complete, error
    path: str
    collection: str
    files_indexed: int = 0
    chunks_created: int = 0
    error: str | None = None


class CollectionInfo(BaseModel):
    """Information about a collection."""
    name: str
    document_count: int
    metadata: dict = {}


class CollectionsResponse(BaseModel):
    """List of collections."""
    collections: list[CollectionInfo]


class DeleteResponse(BaseModel):
    """Delete operation response."""
    status: str
    message: str


# ============================================================================
# Global State
# ============================================================================

# Indexing jobs status tracking
_indexing_jobs: dict[str, IndexProgressResponse] = {}


# ============================================================================
# Application Setup
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup/shutdown."""
    # Startup
    logger.info("🚀 Greptile Clone API starting up...")
    logger.info(f"   Data directory: {DATA_DIR}")
    logger.info(f"   Default model: {DEFAULT_MODEL}")
    
    # Pre-load embedder to warm up
    try:
        from src.indexer.embedder import get_embedder
        embedder = get_embedder(model_name=DEFAULT_MODEL)
        embedder.warmup()
        logger.info("   Embedder warmed up")
    except Exception as e:
        logger.warning(f"   Could not warm up embedder: {e}")
    
    yield
    
    # Shutdown
    logger.info("👋 Greptile Clone API shutting down...")


app = FastAPI(
    title="Greptile Clone API",
    description="""
AI-powered codebase search and understanding.

## Features

- **Semantic Search**: Find code using natural language queries
- **Multi-language Support**: Python, JavaScript, TypeScript, and more
- **AST-aware Parsing**: Intelligent extraction of functions, classes, and methods
- **Collection Management**: Organize multiple codebases

## Quick Start

1. Index a codebase: `POST /index` with `{"path": "/path/to/repo"}`
2. Search: `POST /search` with `{"query": "authentication logic"}`
    """,
    version="0.1.0",
    lifespan=lifespan,
)


# ============================================================================
# Endpoints
# ============================================================================

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """
    Health check endpoint.
    
    Returns the service status, version, and configuration.
    """
    return HealthResponse(data_dir=DATA_DIR)


@app.get("/", tags=["System"])
async def root() -> dict[str, Any]:
    """Root endpoint with API information."""
    return {
        "name": "Greptile Clone API",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "search": "POST /search",
            "index": "POST /index",
            "collections": "GET /collections",
        },
    }


@app.post("/search", response_model=SearchResponse, tags=["Search"])
async def search(request: SearchRequest) -> SearchResponse:
    """
    Search the indexed codebase.
    
    Performs semantic similarity search using the query text
    against indexed code embeddings.
    
    **Example request:**
    ```json
    {
        "query": "function to validate email addresses",
        "collection": "myproject",
        "limit": 10,
        "threshold": 0.3
    }
    ```
    """
    from src.indexer.embedder import get_embedder
    from src.search.vector_store import VectorStore
    
    # Initialize components
    embedder = get_embedder(model_name=DEFAULT_MODEL)
    store = VectorStore(persist_directory=DATA_DIR, collection_name=request.collection)
    
    # Check if collection has data
    if store.count() == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection '{request.collection}' is empty. Index a codebase first.",
        )
    
    # Build metadata filter
    where = {}
    if request.language:
        where["language"] = request.language
    if request.chunk_type:
        where["chunk_type"] = request.chunk_type
    
    # Perform search
    results = store.search_by_text(
        query_text=request.query,
        embedder=embedder,
        n_results=request.limit,
        where=where if where else None,
        min_score=request.threshold,
    )
    
    # Convert to response format
    result_items = [
        SearchResultItem(
            content=r.content,
            score=r.score,
            file_path=r.file_path,
            start_line=r.start_line,
            end_line=r.end_line,
            language=r.language,
            chunk_type=r.chunk_type,
            name=r.name,
            docstring=r.metadata.get("docstring"),
            location=r.location,
        )
        for r in results
    ]
    
    return SearchResponse(
        query=request.query,
        collection=request.collection,
        results=result_items,
        total=len(result_items),
    )


@app.post("/index", response_model=IndexResponse, tags=["Indexing"])
async def index_repository(
    request: IndexRequest,
    background_tasks: BackgroundTasks,
) -> IndexResponse:
    """
    Index a repository or directory.
    
    Parses source files, generates embeddings, and stores them
    in the vector database for later searching.
    
    **Example request:**
    ```json
    {
        "path": "/path/to/repository",
        "collection": "myproject",
        "recursive": true
    }
    ```
    
    Note: For large repositories, consider using the async endpoint.
    """
    from src.indexer.parser import CodeParser
    from src.indexer.embedder import get_embedder
    from src.search.vector_store import VectorStore
    
    path = Path(request.path).resolve()
    
    # Validate path
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Path not found: {request.path}",
        )
    
    # Initialize components
    parser = CodeParser()
    embedder = get_embedder(model_name=DEFAULT_MODEL)
    store = VectorStore(persist_directory=DATA_DIR, collection_name=request.collection)
    
    # Parse files
    if path.is_file():
        chunks = list(parser.parse_file(path))
    else:
        chunks = list(parser.parse_directory(path, recursive=request.recursive))
    
    if not chunks:
        return IndexResponse(
            status="complete",
            message="No source files found to index",
            path=str(path),
            collection=request.collection,
            files_indexed=0,
            chunks_created=0,
        )
    
    # Clear existing data if requested
    if request.clear_existing and store.count() > 0:
        store.delete_collection()
        store.set_collection(request.collection)
    
    # Generate embeddings
    embedded_chunks = embedder.embed_code_chunks(chunks, show_progress=False)
    
    # Store in vector database
    store.add_chunks(embedded_chunks)
    
    files_indexed = len(set(c.file_path for c in chunks))
    
    return IndexResponse(
        status="complete",
        message=f"Successfully indexed {files_indexed} files",
        path=str(path),
        collection=request.collection,
        files_indexed=files_indexed,
        chunks_created=len(chunks),
    )


@app.get("/collections", response_model=CollectionsResponse, tags=["Collections"])
async def list_collections() -> CollectionsResponse:
    """List all indexed collections with their document counts."""
    from src.search.vector_store import VectorStore
    
    store = VectorStore(persist_directory=DATA_DIR)
    
    collections = []
    for name in store.list_collections():
        info = store.get_collection_info(name)
        collections.append(CollectionInfo(
            name=name,
            document_count=info["count"],
            metadata=info.get("metadata", {}),
        ))
    
    return CollectionsResponse(collections=collections)


@app.get("/collections/{name}", response_model=CollectionInfo, tags=["Collections"])
async def get_collection(name: str) -> CollectionInfo:
    """Get detailed information about a specific collection."""
    from src.search.vector_store import VectorStore
    
    store = VectorStore(persist_directory=DATA_DIR)
    
    if name not in store.list_collections():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection '{name}' not found",
        )
    
    info = store.get_collection_info(name)
    return CollectionInfo(
        name=name,
        document_count=info["count"],
        metadata=info.get("metadata", {}),
    )


@app.delete("/collections/{name}", response_model=DeleteResponse, tags=["Collections"])
async def delete_collection(name: str) -> DeleteResponse:
    """Delete a collection and all its indexed data."""
    from src.search.vector_store import VectorStore
    
    store = VectorStore(persist_directory=DATA_DIR)
    
    if name not in store.list_collections():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection '{name}' not found",
        )
    
    info = store.get_collection_info(name)
    count = info["count"]
    
    store.delete_collection(name)
    
    return DeleteResponse(
        status="deleted",
        message=f"Deleted collection '{name}' with {count} documents",
    )


# ============================================================================
# Error Handlers
# ============================================================================

# ============================================================================
# GitHub Integration Endpoints
# ============================================================================

class GitHubIndexRequest(BaseModel):
    """Request to index a GitHub repository."""
    url: str = Field(..., description="GitHub repository URL")
    collection: str = Field(default=None, description="Collection name (default: owner_repo)")
    api_only: bool = Field(default=True, description="Index via API without cloning")
    branch: str | None = Field(default=None, description="Branch to index")


class GitHubIndexResponse(BaseModel):
    """Response from GitHub indexing."""
    status: str
    repo: str
    collection: str
    files_indexed: int
    chunks_created: int
    message: str


class GitHubRepoResponse(BaseModel):
    """GitHub repository information."""
    owner: str
    name: str
    full_name: str
    url: str
    description: str | None
    stars: int
    language: str | None
    private: bool
    default_branch: str


@app.post("/github/index", response_model=GitHubIndexResponse, tags=["GitHub"])
async def github_index(request: GitHubIndexRequest) -> GitHubIndexResponse:
    """
    Index a GitHub repository.
    
    Indexes a public or private (with token) GitHub repository
    directly via the GitHub API without cloning.
    
    **Example request:**
    ```json
    {
        "url": "https://github.com/owner/repo",
        "collection": "myproject",
        "api_only": true
    }
    ```
    """
    from src.github_integration import GitHubClient, GitHubAuth, GitHubIndexer
    
    auth = GitHubAuth()
    client = GitHubClient(auth)
    
    # Parse URL
    try:
        owner, name = client.parse_url(request.url)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid GitHub URL: {str(e)}"
        )
    
    # Get repo info
    try:
        repo = client.get_repo(owner, name)
    except requests.HTTPError as e:
        if e.response.status_code == 404:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Repository not found: {owner}/{name}"
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"GitHub API error: {str(e)}"
        )
    
    collection = request.collection or f"{owner}_{name}"
    
    # Index the repo
    indexer = GitHubIndexer(client)
    
    try:
        result = indexer.index_repo(owner, name, collection)
        
        return GitHubIndexResponse(
            status=result["status"],
            repo=repo.full_name,
            collection=result["collection"],
            files_indexed=result.get("files", 0),
            chunks_created=result.get("chunks", 0),
            message=f"Successfully indexed {repo.full_name}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Indexing failed: {str(e)}"
        )


@app.get("/github/repos", response_model=list[GitHubRepoResponse], tags=["GitHub"])
async def github_list_repos(
    user: str | None = None,
    limit: int = 30,
    sort: str = "updated"
) -> list[GitHubRepoResponse]:
    """
    List GitHub repositories.
    
    Lists repositories for authenticated user or specified username.
    """
    from src.github_integration import GitHubClient, GitHubAuth
    
    auth = GitHubAuth()
    client = GitHubClient(auth)
    
    try:
        repos = client.list_user_repos(username=user, per_page=limit, sort=sort)
        
        return [
            GitHubRepoResponse(
                owner=r.owner,
                name=r.name,
                full_name=r.full_name,
                url=r.url,
                description=r.description,
                stars=r.stars,
                language=r.language,
                private=r.private,
                default_branch=r.default_branch,
            )
            for r in repos
        ]
    except requests.HTTPError as e:
        raise HTTPException(
            status_code=e.response.status_code,
            detail=f"GitHub API error: {str(e)}"
        )


@app.get("/github/repo/{owner}/{name}", response_model=GitHubRepoResponse, tags=["GitHub"])
async def github_get_repo(owner: str, name: str) -> GitHubRepoResponse:
    """
    Get information about a GitHub repository.
    """
    from src.github_integration import GitHubClient, GitHubAuth
    
    auth = GitHubAuth()
    client = GitHubClient(auth)
    
    try:
        repo = client.get_repo(owner, name)
        
        return GitHubRepoResponse(
            owner=repo.owner,
            name=repo.name,
            full_name=repo.full_name,
            url=repo.url,
            description=repo.description,
            stars=repo.stars,
            language=repo.language,
            private=repo.private,
            default_branch=repo.default_branch,
        )
    except requests.HTTPError as e:
        if e.response.status_code == 404:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Repository not found: {owner}/{name}"
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"GitHub API error: {str(e)}"
        )


# ============================================================================
# PR Summary Endpoints
# ============================================================================

class PRSummaryRequest(BaseModel):
    """Request for PR summary generation."""
    url: str = Field(..., description="GitHub PR URL")
    include_diagram: bool = Field(default=True, description="Generate architecture diagram")


class PRFileBreakdown(BaseModel):
    """File breakdown in PR summary."""
    filename: str
    status: str
    changes: int
    additions: int
    deletions: int
    impact: str


class PRSummaryResponse(BaseModel):
    """PR summary response."""
    title: str
    overview: str
    key_changes: list[str]
    files_breakdown: list[PRFileBreakdown]
    architecture_changes: str | None
    confidence_score: float
    risk_assessment: str
    suggestions: list[str]
    pr_url: str
    repo: str
    pr_number: int


@app.post("/github/pr/summary", response_model=PRSummaryResponse, tags=["PR Analysis"])
async def github_pr_summary(request: PRSummaryRequest) -> PRSummaryResponse:
    """
    Generate AI summary of a GitHub Pull Request.
    
    Provides comprehensive PR analysis including:
    - Overview and key changes
    - File-by-file breakdown with impact scores
    - Confidence score (0-100)
    - Risk assessment
    - Architecture diagram (mermaid)
    - Actionable suggestions
    
    **Example request:**
    ```json
    {
        "url": "https://github.com/owner/repo/pull/123",
        "include_diagram": true
    }
    ```
    """
    from src.github_integration import GitHubClient, GitHubAuth
    from src.pr_analyzer import PRAnalyzer
    
    auth = GitHubAuth()
    client = GitHubClient(auth)
    analyzer = PRAnalyzer(client)
    
    # Parse URL
    try:
        owner, repo, number = analyzer.parse_pr_url(request.url)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid PR URL: {str(e)}"
        )
    
    # Generate summary
    try:
        summary = analyzer.generate_summary(
            owner, repo, number,
            include_diagram=request.include_diagram
        )
        
        return PRSummaryResponse(
            title=summary.title,
            overview=summary.overview,
            key_changes=summary.key_changes,
            files_breakdown=[
                PRFileBreakdown(**fb) for fb in summary.files_breakdown
            ],
            architecture_changes=summary.architecture_changes,
            confidence_score=summary.confidence_score,
            risk_assessment=summary.risk_assessment,
            suggestions=summary.suggestions,
            pr_url=request.url,
            repo=f"{owner}/{repo}",
            pr_number=number,
        )
    except requests.HTTPError as e:
        if e.response.status_code == 404:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="PR not found or no access"
            )
        elif e.response.status_code == 403:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Set GITHUB_TOKEN for higher limits."
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"GitHub API error: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error generating summary: {str(e)}"
        )


@app.get("/github/pr/{owner}/{repo}/{number}", response_model=PRSummaryResponse, tags=["PR Analysis"])
async def github_pr_summary_direct(
    owner: str,
    repo: str,
    number: int,
    include_diagram: bool = True
) -> PRSummaryResponse:
    """
    Generate PR summary directly from path parameters.
    
    Example: `GET /github/pr/facebook/react/12345`
    """
    from src.github_integration import GitHubClient, GitHubAuth
    from src.pr_analyzer import PRAnalyzer
    
    auth = GitHubAuth()
    client = GitHubClient(auth)
    analyzer = PRAnalyzer(client)
    
    try:
        summary = analyzer.generate_summary(
            owner, repo, number,
            include_diagram=include_diagram
        )
        
        return PRSummaryResponse(
            title=summary.title,
            overview=summary.overview,
            key_changes=summary.key_changes,
            files_breakdown=[
                PRFileBreakdown(**fb) for fb in summary.files_breakdown
            ],
            architecture_changes=summary.architecture_changes,
            confidence_score=summary.confidence_score,
            risk_assessment=summary.risk_assessment,
            suggestions=summary.suggestions,
            pr_url=f"https://github.com/{owner}/{repo}/pull/{number}",
            repo=f"{owner}/{repo}",
            pr_number=number,
        )
    except requests.HTTPError as e:
        if e.response.status_code == 404:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="PR not found or no access"
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"GitHub API error: {str(e)}"
        )


# ============================================================================
# Code Review Endpoints
# ============================================================================

class ReviewRequest(BaseModel):
    """Request for automated code review."""
    url: str = Field(..., description="GitHub PR URL")
    dry_run: bool = Field(default=False, description="Don't post comments to GitHub")


class ReviewCommentItem(BaseModel):
    """A single review comment."""
    path: str
    line: int
    message: str
    severity: str
    suggestion: str | None
    rule_id: str | None


class ReviewResponse(BaseModel):
    """Code review response."""
    pr_url: str
    error_count: int
    warning_count: int
    comments: list[ReviewCommentItem]
    summary: str
    posted: bool


@app.post("/github/review", response_model=ReviewResponse, tags=["Code Review"])
async def github_review(request: ReviewRequest) -> ReviewResponse:
    """
    Perform automated code review on a GitHub PR.
    
    Analyzes the PR for common issues and posts review comments.
    Set dry_run=true to preview without posting.
    
    **Example request:**
    ```json
    {
        "url": "https://github.com/owner/repo/pull/123",
        "dry_run": false
    }
    ```
    """
    from src.github_integration import GitHubClient, GitHubAuth
    from src.code_reviewer import review_pr
    from src.pr_analyzer import PRAnalyzer
    
    auth = GitHubAuth()
    client = GitHubClient(auth)
    
    # Parse URL
    try:
        analyzer = PRAnalyzer(client)
        owner, repo, number = analyzer.parse_pr_url(request.url)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid PR URL: {str(e)}"
        )
    
    # Check auth if not dry run
    if not request.dry_run and not auth.is_authenticated:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="GITHUB_TOKEN required to post review comments. Set dry_run=true to preview."
        )
    
    # Run review
    try:
        result = review_pr(client, owner, repo, number, post_comments=not request.dry_run)
        
        return ReviewResponse(
            pr_url=result.pr_url,
            error_count=result.error_count,
            warning_count=result.warning_count,
            comments=[
                ReviewCommentItem(
                    path=c.path,
                    line=c.line,
                    message=c.message,
                    severity=c.severity.value,
                    suggestion=c.suggestion,
                    rule_id=c.rule_id,
                )
                for c in result.comments
            ],
            summary=result.summary,
            posted=not request.dry_run and len(result.comments) > 0,
        )
    except requests.HTTPError as e:
        if e.response.status_code == 404:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="PR not found or no access"
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"GitHub API error: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Review failed: {str(e)}"
        )


@app.post("/github/review/{owner}/{repo}/{number}", response_model=ReviewResponse, tags=["Code Review"])
async def github_review_direct(
    owner: str,
    repo: str,
    number: int,
    dry_run: bool = False
) -> ReviewResponse:
    """
    Review a PR directly from path parameters.
    
    Example: `POST /github/review/owner/repo/123`
    """
    from src.github_integration import GitHubClient, GitHubAuth
    from src.code_reviewer import review_pr
    
    auth = GitHubAuth()
    client = GitHubClient(auth)
    
    if not dry_run and not auth.is_authenticated:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="GITHUB_TOKEN required to post review comments. Set dry_run=true to preview."
        )
    
    try:
        result = review_pr(client, owner, repo, number, post_comments=not dry_run)
        
        return ReviewResponse(
            pr_url=result.pr_url,
            error_count=result.error_count,
            warning_count=result.warning_count,
            comments=[
                ReviewCommentItem(
                    path=c.path,
                    line=c.line,
                    message=c.message,
                    severity=c.severity.value,
                    suggestion=c.suggestion,
                    rule_id=c.rule_id,
                )
                for c in result.comments
            ],
            summary=result.summary,
            posted=not dry_run and len(result.comments) > 0,
        )
    except requests.HTTPError as e:
        if e.response.status_code == 404:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="PR not found or no access"
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"GitHub API error: {str(e)}"
        )


# ============================================================================
# Repository Ingestion Endpoints
# ============================================================================

class IngestRequest(BaseModel):
    """Request to ingest a repository."""
    url: str = Field(..., description="GitHub repository URL")
    branch: str | None = Field(default=None, description="Branch to ingest")
    depth: int = Field(default=1, ge=0, description="Clone depth (0=full)")
    collection: str | None = Field(default=None, description="Collection name")
    exclude: list[str] = Field(default_factory=list, description="Exclude patterns")


class IngestResponse(BaseModel):
    """Repository ingestion response."""
    status: str
    repo_url: str
    collection: str
    files_indexed: int
    symbols_found: int
    graph_nodes: int
    graph_edges: int
    message: str


@app.post("/ingest", response_model=IngestResponse, tags=["Repository Ingestion"])
async def ingest_repository(request: IngestRequest) -> IngestResponse:
    """
    Ingest an entire GitHub repository.
    
    Clones the repository, parses all source files, builds a dependency graph,
    and stores everything in the vector database.
    
    **Example request:**
    ```json
    {
        "url": "https://github.com/facebook/react",
        "branch": "main",
        "depth": 1
    }
    ```
    """
    from src.repo_ingestor import RepoIngestor
    
    try:
        ingestor = RepoIngestor()
        
        collection_name = ingestor.ingest_repo(
            repo_url=request.url,
            branch=request.branch,
            depth=request.depth if request.depth > 0 else None,
            exclude_patterns=request.exclude if request.exclude else None
        )
        
        # Count stats
        files_indexed = sum(1 for n in ingestor.graph.nodes() if n.startswith("file:"))
        symbols_found = sum(1 for n in ingestor.graph.nodes() if n.startswith("symbol:"))
        
        return IngestResponse(
            status="complete",
            repo_url=request.url,
            collection=collection_name,
            files_indexed=files_indexed,
            symbols_found=symbols_found,
            graph_nodes=ingestor.graph.number_of_nodes(),
            graph_edges=ingestor.graph.number_of_edges(),
            message=f"Successfully ingested {request.url}",
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {str(e)}"
        )


@app.get("/ingest/status/{collection}", tags=["Repository Ingestion"])
async def get_ingestion_status(collection: str) -> dict:
    """Get status of an ingested repository."""
    from src.search.vector_store import VectorStore
    
    try:
        store = VectorStore(collection_name=collection)
        count = store.count()
        
        return {
            "collection": collection,
            "status": "active" if count > 0 else "empty",
            "chunks": count,
        }
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection '{collection}' not found"
        )


# ============================================================================
# GitHub App Webhook Endpoint
# ============================================================================

import hmac
import hashlib
import json

# GitHub App configuration from environment
GITHUB_APP_ID = os.environ.get("GITHUB_APP_ID", "")
GITHUB_WEBHOOK_SECRET = os.environ.get("GITHUB_WEBHOOK_SECRET", "")


class WebhookPayload(BaseModel):
    """GitHub webhook payload."""
    action: str | None = None
    pull_request: dict | None = None
    repository: dict | None = None
    installation: dict | None = None


def verify_webhook_signature(payload: bytes, signature: str, secret: str) -> bool:
    """Verify GitHub webhook signature."""
    if not secret:
        return True  # Skip verification if no secret set
    
    if not signature.startswith("sha256="):
        return False
    
    expected = "sha256=" + hmac.new(
        secret.encode(),
        payload,
        hashlib.sha256
    ).hexdigest()
    
    return hmac.compare_digest(expected, signature)


@app.post("/webhook", tags=["GitHub App"])
async def github_webhook(
    request: Request,
    background_tasks: BackgroundTasks
):
    """
    Receive GitHub App webhooks.
    
    Handles PR events and automatically reviews new pull requests.
    """
    # Get raw body for signature verification
    body = await request.body()
    signature = request.headers.get("X-Hub-Signature-256", "")
    event_type = request.headers.get("X-GitHub-Event", "")
    
    # Verify signature
    if GITHUB_WEBHOOK_SECRET and not verify_webhook_signature(
        body, signature, GITHUB_WEBHOOK_SECRET
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid signature"
        )
    
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON"
        )
    
    # Log the event
    action = payload.get("action", "unknown")
    repo_name = payload.get("repository", {}).get("full_name", "unknown")
    logger.info(f"📩 Webhook: {event_type} - {action} on {repo_name}")
    
    # Handle pull request events
    if event_type == "pull_request":
        pr_data = payload.get("pull_request", {})
        pr_number = pr_data.get("number")
        
        # Review when PR is opened or synchronized
        if action in ["opened", "synchronize"]:
            background_tasks.add_task(
                _review_pr_from_webhook,
                owner=payload["repository"]["owner"]["login"],
                repo=payload["repository"]["name"],
                number=pr_number,
                pr_title=pr_data.get("title", ""),
                pr_body=pr_data.get("body", "")
            )
            return {"status": "accepted", "action": "review_scheduled"}
    
    # Handle pull request review comment events
    if event_type == "pull_request_review_comment":
        comment_body = payload.get("comment", {}).get("body", "")
        
        # Check for @semantic mentions
        if "@semantic" in comment_body.lower():
            background_tasks.add_task(
                _handle_semantic_mention,
                owner=payload["repository"]["owner"]["login"],
                repo=payload["repository"]["name"],
                pr_number=payload["pull_request"]["number"],
                comment_id=payload["comment"]["id"],
                comment_body=comment_body
            )
            return {"status": "accepted", "action": "semantic_query_scheduled"}
    
    return {"status": "received", "event": event_type}


async def _review_pr_from_webhook(
    owner: str,
    repo: str,
    number: int,
    pr_title: str,
    pr_body: str
):
    """Background task to review PR from webhook."""
    from src.github_integration import GitHubClient, GitHubAuth
    from src.code_reviewer import review_pr
    
    try:
        auth = GitHubAuth()
        client = GitHubClient(auth)
        
        logger.info(f"🔍 Auto-reviewing {owner}/{repo}#{number}")
        result = review_pr(client, owner, repo, number, post_comments=True)
        
        logger.info(
            f"✅ Review complete: {result.error_count} errors, "
            f"{result.warning_count} warnings"
        )
    except Exception as e:
        logger.error(f"❌ Auto-review failed: {e}")


async def _handle_semantic_mention(
    owner: str,
    repo: str,
    pr_number: int,
    comment_id: int,
    comment_body: str
):
    """Background task to handle @semantic mention."""
    from src.github_integration import GitHubClient, GitHubAuth
    from src.followup_handler import SemanticResponder, GitHubFollowUpHandler
    
    try:
        auth = GitHubAuth()
        client = GitHubClient(auth)
        responder = SemanticResponder(None)
        handler = GitHubFollowUpHandler(client, responder)
        
        logger.info(f"💬 Processing @semantic mention on {owner}/{repo}#{pr_number}")
        handler.process_pr_comments(owner, repo, pr_number)
        
    except Exception as e:
        logger.error(f"❌ @semantic handling failed: {e}")


# ============================================================================
# @semantic Follow-up Endpoints
# ============================================================================

class SemanticQueryRequest(BaseModel):
    """Request for @semantic follow-up query"""
    query: str = Field(..., description="User's follow-up question")
    original_comment: str = Field(..., description="Original review comment being replied to")
    file_path: str | None = Field(default=None, description="File path")
    line_number: int = Field(default=1, description="Line number")


class SemanticQueryResponse(BaseModel):
    """Response from @semantic"""
    answer: str
    code_example: str | None
    query_type: str
    confidence: float
    formatted_response: str


@app.post("/semantic/query", response_model=SemanticQueryResponse, tags=["@semantic Follow-ups"])
async def semantic_query(request: SemanticQueryRequest) -> SemanticQueryResponse:
    """
    Process an @semantic follow-up query.
    
    Provides intelligent responses to questions about code review comments.
    Supports queries like:
    - "why is this risky?"
    - "how do I fix this?"
    - "what's the impact?"
    
    **Example request:**
    ```json
    {
        "query": "why is this risky?",
        "original_comment": "Found duplicate sort key in line 42",
        "file_path": "src/utils.py",
        "line_number": 42
    }
    ```
    """
    from src.followup_handler import SemanticResponder
    
    try:
        responder = SemanticResponder(None)
        
        query = responder.parse_query(
            request.query,
            request.file_path or "",
            request.line_number
        )
        query.original_comment = request.original_comment
        
        response = responder.respond(query)
        
        return SemanticQueryResponse(
            answer=response.answer,
            code_example=response.code_example,
            query_type=query.query_type.value,
            confidence=response.confidence,
            formatted_response=responder.format_response(response)
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query processing failed: {str(e)}"
        )


@app.post("/github/pr/{owner}/{repo}/{number}/followups", tags=["@semantic Follow-ups"])
async def process_pr_followups(owner: str, repo: str, number: int):
    """
    Process @semantic follow-ups on a PR.
    
    Scans PR comments for @semantic mentions and generates responses.
    """
    from src.github_integration import GitHubClient, GitHubAuth
    from src.followup_handler import SemanticResponder, GitHubFollowUpHandler
    
    auth = GitHubAuth()
    client = GitHubClient(auth)
    responder = SemanticResponder(None)
    handler = GitHubFollowUpHandler(client, responder)
    
    try:
        handler.process_pr_comments(owner, repo, number)
        return {"status": "processed", "message": "Checked for @semantic mentions"}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process follow-ups: {str(e)}"
        )


@app.exception_handler(Exception)
async def generic_exception_handler(request, exc):
    """Handle unexpected errors."""
    logger.exception(f"Unhandled error: {exc}")
    return {
        "error": "Internal server error",
        "detail": str(exc),
    }
