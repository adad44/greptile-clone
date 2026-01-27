"""
CLI entry point for greptile-clone.

Usage:
    greptile index <path>     Index a repository
    greptile search <query>   Search indexed codebase
    greptile serve            Start the API server
"""

import click


@click.group()
@click.version_option(version="0.1.0", prog_name="greptile")
def main() -> None:
    """Greptile Clone - AI-powered codebase search."""
    pass


@main.command()
@click.argument("path", type=click.Path(exists=True))
@click.option("--collection", "-c", default="default", help="Collection name for storing embeddings")
@click.option("--chunk-size", default=512, help="Maximum chunk size in tokens")
def index(path: str, collection: str, chunk_size: int) -> None:
    """Index a repository or directory.
    
    Parses source files, generates embeddings, and stores them in the vector database.
    """
    click.echo(f"🔍 Indexing: {path}")
    click.echo(f"   Collection: {collection}")
    click.echo(f"   Chunk size: {chunk_size}")
    
    # TODO: Implement indexing pipeline
    # 1. Walk directory and find source files
    # 2. Parse files with CodeParser
    # 3. Generate embeddings with CodeEmbedder
    # 4. Store in VectorStore
    
    click.echo("⚠️  Indexing not yet implemented")


@main.command()
@click.argument("query")
@click.option("--collection", "-c", default="default", help="Collection to search")
@click.option("--limit", "-n", default=10, help="Number of results to return")
@click.option("--threshold", "-t", default=0.5, type=float, help="Similarity threshold (0-1)")
def search(query: str, collection: str, limit: int, threshold: float) -> None:
    """Search the indexed codebase with a natural language query."""
    click.echo(f"🔎 Searching: {query}")
    click.echo(f"   Collection: {collection}")
    click.echo(f"   Limit: {limit}, Threshold: {threshold}")
    
    # TODO: Implement search
    # 1. Generate embedding for query
    # 2. Search VectorStore
    # 3. Format and display results
    
    click.echo("⚠️  Search not yet implemented")


@main.command()
@click.option("--host", default="127.0.0.1", help="Host to bind to")
@click.option("--port", "-p", default=8000, help="Port to bind to")
@click.option("--reload", is_flag=True, help="Enable auto-reload for development")
def serve(host: str, port: int, reload: bool) -> None:
    """Start the API server."""
    click.echo(f"🚀 Starting server at http://{host}:{port}")
    
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host=host,
        port=port,
        reload=reload,
    )


@main.command()
def status() -> None:
    """Show indexing status and statistics."""
    click.echo("📊 Greptile Clone Status")
    click.echo("=" * 40)
    
    # TODO: Implement status
    # - Show indexed collections
    # - Document counts
    # - Storage size
    
    click.echo("⚠️  Status not yet implemented")


if __name__ == "__main__":
    main()
