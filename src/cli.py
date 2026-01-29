"""
CLI entry point for greptile-clone.

Usage:
    greptile index <path>     Index a repository
    greptile search <query>   Search indexed codebase
    greptile serve            Start the API server
    greptile status           Show indexing status
"""

import sys
import time
from pathlib import Path

import click


def setup_logging(verbose: bool = False):
    """Configure logging based on verbosity."""
    import logging
    
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s" if not verbose else "%(levelname)s: %(message)s",
    )


@click.group()
@click.version_option(version="0.1.0", prog_name="greptile")
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose output")
@click.pass_context
def main(ctx: click.Context, verbose: bool) -> None:
    """Greptile Clone - AI-powered codebase search."""
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    setup_logging(verbose)


@main.command()
@click.argument("path", type=click.Path(exists=True))
@click.option("--collection", "-c", default="default", help="Collection name for storing embeddings")
@click.option("--data-dir", "-d", default="./chroma_data", help="Directory for ChromaDB storage")
@click.option("--model", "-m", default=None, help="Embedding model name")
@click.option("--batch-size", "-b", default=32, help="Embedding batch size")
@click.pass_context
def index(
    ctx: click.Context,
    path: str,
    collection: str,
    data_dir: str,
    model: str | None,
    batch_size: int,
) -> None:
    """Index a repository or directory.
    
    Parses source files, generates embeddings, and stores them in the vector database.
    
    Examples:
        greptile index .
        greptile index ~/projects/myrepo -c myrepo
        greptile index ./src --model all-mpnet-base-v2
    """
    from src.indexer.parser import CodeParser
    from src.indexer.embedder import CodeEmbedder
    from src.search.vector_store import VectorStore
    
    verbose = ctx.obj.get("verbose", False)
    path_obj = Path(path).resolve()
    
    click.echo(f"🔍 Indexing: {path_obj}")
    click.echo(f"   Collection: {collection}")
    click.echo(f"   Data directory: {data_dir}")
    
    # Initialize components
    click.echo("\n📦 Loading components...")
    
    start_time = time.time()
    
    parser = CodeParser()
    embedder = CodeEmbedder(model_name=model, batch_size=batch_size)
    store = VectorStore(persist_directory=data_dir, collection_name=collection)
    
    # Warm up embedder (loads model)
    click.echo(f"   Model: {embedder.model_name}")
    embedder.warmup()
    
    # Parse files
    click.echo("\n📄 Parsing source files...")
    
    if path_obj.is_file():
        chunks = list(parser.parse_file(path_obj))
    else:
        chunks = list(parser.parse_directory(path_obj, recursive=True))
    
    if not chunks:
        click.echo("⚠️  No source files found to index")
        return
    
    click.echo(f"   Found {len(chunks)} code chunks")
    
    # Show some stats
    chunk_types = {}
    languages = {}
    for chunk in chunks:
        chunk_types[chunk.chunk_type] = chunk_types.get(chunk.chunk_type, 0) + 1
        languages[chunk.language] = languages.get(chunk.language, 0) + 1
    
    if verbose:
        click.echo(f"   Types: {chunk_types}")
        click.echo(f"   Languages: {languages}")
    
    # Generate embeddings
    click.echo("\n🧮 Generating embeddings...")
    
    embedded_chunks = embedder.embed_code_chunks(chunks, show_progress=True)
    
    click.echo(f"   Generated {len(embedded_chunks)} embeddings")
    
    # Store in vector database
    click.echo("\n💾 Storing in vector database...")
    
    # Clear existing data for this collection (re-index)
    existing_count = store.count()
    if existing_count > 0:
        click.echo(f"   Clearing {existing_count} existing entries...")
        store.delete_collection()
        store.set_collection(collection)  # Recreate
    
    ids = store.add_chunks(embedded_chunks)
    
    click.echo(f"   Stored {len(ids)} chunks")
    
    # Summary
    elapsed = time.time() - start_time
    click.echo(f"\n✅ Indexing complete in {elapsed:.1f}s")
    click.echo(f"   Files processed: {len(set(c.file_path for c in chunks))}")
    click.echo(f"   Chunks indexed: {len(chunks)}")
    click.echo(f"   Collection: {collection}")


@main.command()
@click.argument("query")
@click.option("--collection", "-c", default="default", help="Collection to search")
@click.option("--data-dir", "-d", default="./chroma_data", help="Directory for ChromaDB storage")
@click.option("--limit", "-n", default=10, help="Number of results to return")
@click.option("--threshold", "-t", default=0.3, type=float, help="Similarity threshold (0-1)")
@click.option("--model", "-m", default=None, help="Embedding model name")
@click.option("--show-content", "-s", is_flag=True, help="Show full content of results")
@click.option("--language", "-l", default=None, help="Filter by language (e.g., python)")
@click.option("--type", "chunk_type", default=None, help="Filter by type (function, class, method)")
@click.pass_context
def search(
    ctx: click.Context,
    query: str,
    collection: str,
    data_dir: str,
    limit: int,
    threshold: float,
    model: str | None,
    show_content: bool,
    language: str | None,
    chunk_type: str | None,
) -> None:
    """Search the indexed codebase with a natural language query.
    
    Examples:
        greptile search "function to parse JSON"
        greptile search "authentication logic" -n 5
        greptile search "database connection" --language python
        greptile search "unit tests" --type function -s
    """
    from src.indexer.embedder import CodeEmbedder
    from src.search.vector_store import VectorStore
    
    verbose = ctx.obj.get("verbose", False)
    
    # Build metadata filter
    where = {}
    if language:
        where["language"] = language
    if chunk_type:
        where["chunk_type"] = chunk_type
    
    # Initialize components
    embedder = CodeEmbedder(model_name=model)
    store = VectorStore(persist_directory=data_dir, collection_name=collection)
    
    # Check if collection exists
    if store.count() == 0:
        click.echo(f"⚠️  Collection '{collection}' is empty. Run 'greptile index' first.")
        sys.exit(1)
    
    if verbose:
        click.echo(f"🔎 Searching: {query}")
        click.echo(f"   Collection: {collection} ({store.count()} chunks)")
        if where:
            click.echo(f"   Filters: {where}")
    
    # Perform search
    results = store.search_by_text(
        query_text=query,
        embedder=embedder,
        n_results=limit,
        where=where if where else None,
        min_score=threshold,
    )
    
    if not results:
        click.echo("No results found matching your query.")
        return
    
    # Display results
    click.echo(f"\n📊 Found {len(results)} results:\n")
    
    for i, result in enumerate(results, 1):
        score_bar = "█" * int(result.score * 10) + "░" * (10 - int(result.score * 10))
        
        # Header with score
        click.echo(f"{'─' * 60}")
        click.echo(f"[{i}] {result.location}")
        click.echo(f"    Score: {score_bar} {result.score:.3f}")
        
        # Metadata
        meta_parts = []
        if result.chunk_type:
            meta_parts.append(result.chunk_type)
        if result.name:
            meta_parts.append(result.name)
        if result.language:
            meta_parts.append(result.language)
        
        if meta_parts:
            click.echo(f"    Type: {' | '.join(meta_parts)}")
        
        # Docstring if available
        docstring = result.metadata.get("docstring")
        if docstring:
            # Truncate long docstrings
            if len(docstring) > 100:
                docstring = docstring[:100] + "..."
            click.echo(f"    Doc: {docstring}")
        
        # Content preview or full content
        if show_content:
            click.echo(f"\n{result.content}\n")
        else:
            # Show first few lines
            lines = result.content.split("\n")[:5]
            preview = "\n    ".join(lines)
            if len(result.content.split("\n")) > 5:
                preview += "\n    ..."
            click.echo(f"\n    {preview}\n")
    
    click.echo(f"{'─' * 60}")


@main.command()
@click.option("--host", default="127.0.0.1", help="Host to bind to")
@click.option("--port", "-p", default=8000, help="Port to bind to")
@click.option("--reload", is_flag=True, help="Enable auto-reload for development")
@click.option("--data-dir", "-d", default="./chroma_data", help="Directory for ChromaDB storage")
def serve(host: str, port: int, reload: bool, data_dir: str) -> None:
    """Start the API server.
    
    Examples:
        greptile serve
        greptile serve --host 0.0.0.0 --port 8080
        greptile serve --reload  # Development mode
    """
    import os
    
    # Set environment variable for data directory
    os.environ["GREPTILE_DATA_DIR"] = data_dir
    
    click.echo(f"🚀 Starting server at http://{host}:{port}")
    click.echo(f"   Data directory: {data_dir}")
    click.echo(f"   API docs: http://{host}:{port}/docs")
    
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host=host,
        port=port,
        reload=reload,
    )


@main.command()
@click.option("--collection", "-c", default=None, help="Specific collection to show")
@click.option("--data-dir", "-d", default="./chroma_data", help="Directory for ChromaDB storage")
def status(collection: str | None, data_dir: str) -> None:
    """Show indexing status and statistics.
    
    Examples:
        greptile status
        greptile status -c myrepo
    """
    from src.search.vector_store import VectorStore
    
    click.echo("📊 Greptile Clone Status")
    click.echo("=" * 50)
    
    store = VectorStore(persist_directory=data_dir)
    
    collections = store.list_collections()
    
    if not collections:
        click.echo("\n⚠️  No collections found. Run 'greptile index' to create one.")
        return
    
    click.echo(f"\n📁 Data directory: {data_dir}")
    click.echo(f"📚 Collections: {len(collections)}\n")
    
    for coll_name in collections:
        if collection and coll_name != collection:
            continue
        
        info = store.get_collection_info(coll_name)
        click.echo(f"  [{coll_name}]")
        click.echo(f"    Documents: {info['count']}")
        
        if info.get("metadata"):
            for key, value in info["metadata"].items():
                if not key.startswith("hnsw"):  # Skip internal config
                    click.echo(f"    {key}: {value}")
        click.echo()


@main.command()
@click.argument("name")
@click.option("--data-dir", "-d", default="./chroma_data", help="Directory for ChromaDB storage")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation")
def delete(name: str, data_dir: str, yes: bool) -> None:
    """Delete a collection.
    
    Examples:
        greptile delete myrepo
        greptile delete old-collection -y
    """
    from src.search.vector_store import VectorStore
    
    store = VectorStore(persist_directory=data_dir)
    
    # Check if collection exists
    collections = store.list_collections()
    if name not in collections:
        click.echo(f"⚠️  Collection '{name}' not found")
        return
    
    info = store.get_collection_info(name)
    
    if not yes:
        click.confirm(
            f"Delete collection '{name}' with {info['count']} documents?",
            abort=True,
        )
    
    store.delete_collection(name)
    click.echo(f"✅ Deleted collection '{name}'")


@main.command()
@click.argument("url")
@click.option("--collection", "-c", default=None, help="Collection name (default: owner_repo)")
@click.option("--branch", "-b", default=None, help="Branch to clone/index")
@click.option("--api-only", is_flag=True, help="Index via API without local clone")
@click.option("--data-dir", "-d", default="./chroma_data", help="Directory for ChromaDB storage")
@click.pass_context
def github(
    ctx: click.Context,
    url: str,
    collection: Optional[str],
    branch: Optional[str],
    api_only: bool,
    data_dir: str,
) -> None:
    """Index a GitHub repository.
    
    Supports indexing via API (no download) or local clone.
    
    Examples:
        greptile github https://github.com/torvalds/linux
        greptile github https://github.com/facebook/react -c react-source
        greptile github https://github.com/owner/repo --api-only
    """
    from src.github_integration import GitHubClient, GitHubAuth, GitHubIndexer
    
    verbose = ctx.obj.get("verbose", False)
    
    # Setup auth
    auth = GitHubAuth()
    client = GitHubClient(auth)
    
    # Parse URL
    try:
        owner, name = client.parse_url(url)
        click.echo(f"📦 Repository: {owner}/{name}")
    except ValueError as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)
    
    # Get repo info
    try:
        repo = client.get_repo(owner, name)
        click.echo(f"   Description: {repo.description or 'N/A'}")
        click.echo(f"   Language: {repo.language or 'N/A'}")
        click.echo(f"   Stars: {repo.stars:,}")
        if repo.private:
            click.echo("   ⚠️  Private repository")
    except Exception as e:
        click.echo(f"❌ Could not fetch repo info: {e}", err=True)
        sys.exit(1)
    
    collection_name = collection or f"{owner}_{name}"
    
    if api_only:
        # Index via API without clone
        click.echo(f"\n🚀 Indexing via GitHub API...")
        indexer = GitHubIndexer(client)
        
        try:
            result = indexer.index_repo(owner, name, collection_name)
            
            if result["status"] == "complete":
                click.echo(f"\n✅ Indexed successfully!")
                click.echo(f"   Files: {result['files']}")
                click.echo(f"   Chunks: {result['chunks']}")
                click.echo(f"   Collection: {result['collection']}")
            else:
                click.echo("⚠️  No code files found to index")
                
        except Exception as e:
            click.echo(f"❌ Indexing failed: {e}", err=True)
            sys.exit(1)
    else:
        # Clone and index locally
        import tempfile
        from pathlib import Path
        
        click.echo(f"\n📥 Cloning repository...")
        
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                dest = Path(tmpdir)
                cloned_path = client.clone_repo(
                    repo, 
                    dest, 
                    branch=branch,
                    depth=1  # Shallow clone for faster indexing
                )
                
                click.echo(f"   Cloned to: {cloned_path}")
                
                # Now index the cloned repo
                from src.indexer.parser import CodeParser
                from src.indexer.embedder import CodeEmbedder
                from src.search.vector_store import VectorStore
                
                click.echo("\n📄 Parsing and indexing...")
                
                parser = CodeParser()
                embedder = CodeEmbedder()
                store = VectorStore(persist_directory=data_dir, collection_name=collection_name)
                
                chunks = list(parser.parse_directory(cloned_path, recursive=True))
                
                if not chunks:
                    click.echo("⚠️  No source files found")
                    return
                
                click.echo(f"   Found {len(chunks)} code chunks")
                
                # Clear existing
                if store.count() > 0:
                    store.delete_collection()
                    store.set_collection(collection_name)
                
                # Embed and store
                embedded = embedder.embed_code_chunks(chunks, show_progress=True)
                store.add_chunks(embedded)
                
                click.echo(f"\n✅ Indexed successfully!")
                click.echo(f"   Files: {len(set(c.file_path for c in chunks))}")
                click.echo(f"   Chunks: {len(chunks)}")
                click.echo(f"   Collection: {collection_name}")
                
            except Exception as e:
                click.echo(f"❌ Clone/Index failed: {e}", err=True)
                sys.exit(1)


@main.command(name="github-repos")
@click.option("--user", "-u", default=None, help="GitHub username (default: authenticated user)")
@click.option("--limit", "-n", default=30, help="Number of repos to list")
@click.option("--sort", default="updated", help="Sort by: created, updated, pushed, full_name")
def github_repos(user: Optional[str], limit: int, sort: str) -> None:
    """List GitHub repositories.
    
    Lists repos for authenticated user or specified username.
    
    Examples:
        greptile github-repos
        greptile github-repos -u torvalds -n 10
        greptile github-repos --sort stars
    """
    from src.github_integration import GitHubClient, GitHubAuth
    
    auth = GitHubAuth()
    client = GitHubClient(auth)
    
    if not auth.is_authenticated and not user:
        click.echo("⚠️  Not authenticated. Set GITHUB_TOKEN or specify --user")
        click.echo("   Public repos only, lower rate limits apply.")
    
    try:
        repos = client.list_user_repos(username=user, per_page=limit, sort=sort)
        
        if not repos:
            click.echo("No repositories found.")
            return
        
        target = user or "your"
        click.echo(f"\n📚 {target}'s repositories ({len(repos)} shown):")
        click.echo("=" * 70)
        
        for repo in repos:
            private_indicator = "🔒" if repo.private else "📁"
            click.echo(f"{private_indicator} {repo.full_name}")
            if repo.description:
                # Truncate long descriptions
                desc = repo.description[:60] + "..." if len(repo.description) > 60 else repo.description
                click.echo(f"   {desc}")
            click.echo(f"   ⭐ {repo.stars:,} | 📝 {repo.language or 'N/A'}")
            click.echo()
            
    except Exception as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)


@main.command()
@click.argument("url")
@click.option("--format", "fmt", default="text", type=click.Choice(["text", "json"]), help="Output format")
@click.option("--no-diagram", is_flag=True, help="Skip architecture diagram generation")
def pr_summary(url: str, fmt: str, no_diagram: bool) -> None:
    """Generate AI summary of a GitHub Pull Request.
    
    Provides:
    - Overview of changes
    - Key changes list
    - File-by-file breakdown
    - Confidence score
    - Risk assessment
    - Architecture diagram (mermaid)
    - Suggestions
    
    Examples:
        greptile pr-summary https://github.com/owner/repo/pull/123
        greptile pr-summary https://github.com/facebook/react/pull/12345 --format json
    """
    from src.github_integration import GitHubClient, GitHubAuth
    from src.pr_analyzer import PRAnalyzer, format_pr_summary
    import json as json_lib
    
    click.echo("🔍 Analyzing Pull Request...")
    click.echo()
    
    # Setup
    auth = GitHubAuth()
    client = GitHubClient(auth)
    analyzer = PRAnalyzer(client)
    
    # Parse URL
    try:
        owner, repo, number = analyzer.parse_pr_url(url)
        click.echo(f"📦 Repository: {owner}/{repo}")
        click.echo(f"🔢 PR Number: #{number}")
        click.echo()
    except ValueError as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)
    
    # Generate summary
    try:
        summary = analyzer.generate_summary(
            owner, repo, number,
            include_diagram=not no_diagram
        )
        
        if fmt == "json":
            # JSON output
            output = {
                "title": summary.title,
                "overview": summary.overview,
                "key_changes": summary.key_changes,
                "files_breakdown": summary.files_breakdown,
                "architecture_changes": summary.architecture_changes,
                "confidence_score": summary.confidence_score,
                "risk_assessment": summary.risk_assessment,
                "suggestions": summary.suggestions,
            }
            click.echo(json_lib.dumps(output, indent=2))
        else:
            # Text output
            click.echo(format_pr_summary(summary))
            
    except requests.HTTPError as e:
        if e.response.status_code == 404:
            click.echo(f"❌ PR not found or no access", err=True)
        elif e.response.status_code == 403:
            click.echo(f"❌ Rate limit exceeded. Set GITHUB_TOKEN for higher limits.", err=True)
        else:
            click.echo(f"❌ GitHub API error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"❌ Error generating summary: {e}", err=True)
        sys.exit(1)


@main.command()
@click.argument("url")
@click.option("--dry-run", is_flag=True, help="Don't post comments, just show what would be reviewed")
@click.option("--format", "fmt", default="text", type=click.Choice(["text", "json"]), help="Output format")
def review(url: str, dry_run: bool, fmt: str) -> None:
    """Review a GitHub PR and post automated comments.
    
    Performs automated code review on a PR and posts comments for issues found.
    
    Detects:
    - Duplicate sort keys
    - Unused imports
    - Bare except clauses
    - Mutable default arguments
    - Debug print statements
    - And more...
    
    Examples:
        greptile review https://github.com/owner/repo/pull/123
        greptile review https://github.com/owner/repo/pull/123 --dry-run
        greptile review https://github.com/owner/repo/pull/123 --format json
    """
    from src.github_integration import GitHubClient, GitHubAuth
    from src.code_reviewer import review_pr, ReviewResult
    from src.pr_analyzer import PRAnalyzer
    from src.code_reviewer import CodeReviewer
    import json as json_lib
    
    click.echo("🔍 Starting automated code review...")
    click.echo()
    
    # Setup
    auth = GitHubAuth()
    client = GitHubClient(auth)
    
    # Parse PR URL
    try:
        analyzer = PRAnalyzer(client)
        owner, repo, number = analyzer.parse_pr_url(url)
        click.echo(f"📦 Repository: {owner}/{repo}")
        click.echo(f"🔢 PR Number: #{number}")
        click.echo()
    except ValueError as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)
    
    # Check auth for posting
    if not dry_run and not auth.is_authenticated:
        click.echo("⚠️  Warning: No GITHUB_TOKEN set. Cannot post review comments.")
        click.echo("   Set GITHUB_TOKEN to enable posting reviews.")
        click.echo("   Running in dry-run mode...")
        click.echo()
        dry_run = True
    
    # Run review
    try:
        result = review_pr(client, owner, repo, number, post_comments=not dry_run)
        
        if fmt == "json":
            output = {
                "pr_url": result.pr_url,
                "error_count": result.error_count,
                "warning_count": result.warning_count,
                "comments": [
                    {
                        "path": c.path,
                        "line": c.line,
                        "message": c.message,
                        "severity": c.severity.value,
                        "suggestion": c.suggestion,
                        "rule_id": c.rule_id,
                    }
                    for c in result.comments
                ],
                "summary": result.summary,
            }
            click.echo(json_lib.dumps(output, indent=2))
        else:
            # Text output
            click.echo("=" * 70)
            click.echo("🤖 Code Review Results")
            click.echo("=" * 70)
            click.echo()
            click.echo(f"📊 Summary: {result.summary}")
            click.echo()
            
            if result.error_count > 0:
                click.echo(f"❌ Errors: {result.error_count}")
            if result.warning_count > 0:
                click.echo(f"⚠️  Warnings: {result.warning_count}")
            
            if result.comments:
                click.echo()
                click.echo("📋 Issues Found:")
                click.echo("-" * 70)
                
                for i, comment in enumerate(result.comments, 1):
                    icon = {"error": "❌", "warning": "⚠️", "info": "ℹ️"}.get(comment.severity.value, "•")
                    click.echo(f"\n{i}. {icon} {comment.path}:{comment.line}")
                    click.echo(f"   Rule: `{comment.rule_id}`")
                    click.echo(f"   {comment.message}")
                    if comment.suggestion:
                        click.echo(f"   💡 Suggestion: {comment.suggestion}")
                
                click.echo()
                click.echo("-" * 70)
            
            if dry_run:
                click.echo("\n🔍 This was a dry run. No comments were posted to GitHub.")
                click.echo("   Run without --dry-run to post the review.")
            else:
                click.echo("\n✅ Review posted to GitHub!")
        
        # Exit with error code if issues found
        if result.error_count > 0:
            sys.exit(1)
            
    except Exception as e:
        click.echo(f"❌ Review failed: {e}", err=True)
        sys.exit(1)


@main.command()
@click.argument("url")
@click.option("--branch", "-b", default=None, help="Branch to ingest (default: default branch)")
@click.option("--depth", "-d", default=1, help="Git clone depth (1=shallow, 0=full)")
@click.option("--collection", "-c", default=None, help="Collection name (default: auto-generated)")
@click.option("--exclude", "-e", multiple=True, help="Exclude patterns (can use multiple times)")
def ingest(url: str, branch: Optional[str], depth: int, collection: Optional[str], exclude: tuple[str, ...]) -> None:
    """Ingest an entire GitHub repository for semantic analysis.
    
    Clones the full repository, parses all source files, builds a dependency
    graph, and stores everything in the vector database for context-aware
    search and review.
    
    Examples:
        greptile ingest https://github.com/facebook/react
        greptile ingest https://github.com/torvalds/linux --depth 0
        greptile ingest https://github.com/owner/repo -b main -c myproject
        greptile ingest https://github.com/owner/repo -e "test_" -e "*.min.js"
    """
    from src.repo_ingestor import RepoIngestor
    
    click.echo(f"🚀 Ingesting repository: {url}")
    if branch:
        click.echo(f"   Branch: {branch}")
    click.echo(f"   Depth: {'full' if depth == 0 else depth}")
    if exclude:
        click.echo(f"   Excluding: {', '.join(exclude)}")
    click.echo()
    
    try:
        ingestor = RepoIngestor()
        
        collection_name = ingestor.ingest_repo(
            repo_url=url,
            branch=branch,
            depth=depth if depth > 0 else None,
            exclude_patterns=list(exclude) if exclude else None
        )
        
        click.echo(f"\n✅ Repository ingested successfully!")
        click.echo(f"   Collection: {collection_name}")
        click.echo(f"   Graph nodes: {ingestor.graph.number_of_nodes()}")
        click.echo(f"   Graph edges: {ingestor.graph.number_of_edges()}")
        click.echo()
        click.echo(f"Search with: greptile search <query> --collection {collection_name}")
        
    except Exception as e:
        click.echo(f"❌ Ingestion failed: {e}", err=True)
        sys.exit(1)


@main.command()
@click.argument("url")
@click.option("--repo-collection", "-c", default=None, help="Collection name of ingested repo (for context)")
def review_context(url: str, repo_collection: Optional[str]) -> None:
    """Review a PR with full repository context.
    
    Analyzes the PR diff with understanding of:
    - Cross-file dependencies and impacts
    - Pattern consistency with rest of codebase
    - Style conventions used in the repo
    - Related functions/classes that might be affected
    
    Examples:
        greptile review-context https://github.com/owner/repo/pull/123
        greptile review-context https://github.com/owner/repo/pull/123 -c myrepo_ingested
    """
    from src.github_integration import GitHubClient, GitHubAuth
    from src.pr_analyzer import PRAnalyzer
    from src.context_reviewer import ContextAwareReviewer, review_pr_with_context
    from src.repo_ingestor import RepoIngestor
    
    click.echo("🧠 Starting context-aware code review...")
    click.echo()
    
    # Setup
    auth = GitHubAuth()
    client = GitHubClient(auth)
    
    # Parse PR URL
    try:
        analyzer = PRAnalyzer(client)
        owner, repo, number = analyzer.parse_pr_url(url)
        click.echo(f"📦 Repository: {owner}/{repo}")
        click.echo(f"🔢 PR Number: #{number}")
        click.echo()
    except ValueError as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)
    
    # Load repo context
    if repo_collection:
        click.echo(f"📚 Loading repository context from: {repo_collection}")
        ingestor = RepoIngestor()
        # In real impl, would load from stored collection
        click.echo("   (Using default context)")
    else:
        click.echo("⚠️  No repo collection specified. Ingest repo first for best results:")
        click.echo(f"   greptile ingest https://github.com/{owner}/{repo}")
        click.echo()
    
    # Run context-aware review
    try:
        insights = review_pr_with_context(client, owner, repo, number, repo_collection or "")
        
        if not insights:
            click.echo("✅ No contextual issues found!")
            return
        
        click.echo("=" * 70)
        click.echo("🧠 Context-Aware Review Results")
        click.echo("=" * 70)
        click.echo()
        
        for i, insight in enumerate(insights, 1):
            icon = {
                'impact': '🌊',
                'pattern': '📐',
                'dependency': '📦',
                'style': '🎨'
            }.get(insight.type, '💡')
            
            click.echo(f"{i}. {icon} [{insight.type.upper()}] {insight.severity.value}")
            click.echo(f"   {insight.message}")
            
            if insight.related_files:
                click.echo(f"   Related: {', '.join(insight.related_files[:3])}")
            
            if insight.suggestion:
                click.echo(f"   💡 {insight.suggestion}")
            
            click.echo()
        
        click.echo("=" * 70)
        click.echo(f"Found {len(insights)} contextual insight(s)")
        click.echo("=" * 70)
        
    except Exception as e:
        click.echo(f"❌ Review failed: {e}", err=True)
        sys.exit(1)


@main.command()
@click.argument("query_text")
@click.option("--original-comment", "-c", default="", help="Original review comment being replied to")
@click.option("--file", "-f", default="", help="File path")
@click.option("--line", "-l", default=1, help="Line number")
def semantic(query_text: str, original_comment: str, file: str, line: int) -> None:
    """Test @semantic follow-up responses (interactive mode).
    
    Examples:
        greptile semantic "why is this risky?" -c "Found duplicate sort key"
        greptile semantic "how do I fix this?" -f src/utils.py -l 42
        greptile semantic "what's the impact?"
    """
    from src.followup_handler import SemanticResponder
    
    click.echo("🧠 @semantic response:")
    click.echo("=" * 70)
    
    responder = SemanticResponder(None)
    
    query = responder.parse_query(query_text, file, line)
    query.original_comment = original_comment or "Code review comment here"
    
    response = responder.respond(query)
    formatted = responder.format_response(response)
    
    click.echo(formatted)
    click.echo("=" * 70)
    click.echo(f"Query type: {query.query_type.value}")
    click.echo(f"Confidence: {response.confidence:.0%}")


if __name__ == "__main__":
    main()
