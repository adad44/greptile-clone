"""
GitHub integration for greptile-clone.

Features:
- OAuth/token authentication
- Clone repositories from GitHub URLs
- List user repositories
- Webhook support for auto-sync (future)
- PR review capabilities (future)
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import requests


@dataclass
class GitHubRepo:
    """Represents a GitHub repository."""
    owner: str
    name: str
    url: str
    description: Optional[str] = None
    stars: int = 0
    language: Optional[str] = None
    private: bool = False
    default_branch: str = "main"
    
    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.name}"
    
    @property
    def clone_url(self) -> str:
        return f"https://github.com/{self.full_name}.git"


class GitHubAuth:
    """Handle GitHub authentication (token or GitHub App)."""
    
    def __init__(self, token: Optional[str] = None):
        self.token = token or os.environ.get("GITHUB_TOKEN")
        self.app_id = os.environ.get("GITHUB_APP_ID")
        self.private_key_path = os.environ.get("GITHUB_APP_PRIVATE_KEY_PATH")
        self._headers = {}
        self._installation_token = None
        
        if self.token:
            self._headers["Authorization"] = f"token {self.token}"
            self._headers["Accept"] = "application/vnd.github.v3+json"
    
    def _generate_jwt(self) -> str:
        """Generate JWT for GitHub App authentication."""
        import time
        import jwt
        from pathlib import Path
        
        # Read private key
        if not self.private_key_path or not Path(self.private_key_path).exists():
            raise ValueError("GitHub App private key not found")
        
        with open(self.private_key_path) as f:
            private_key = f.read()
        
        # Generate JWT
        now = int(time.time())
        payload = {
            "iat": now,
            "exp": now + 600,  # 10 minutes
            "iss": self.app_id
        }
        
        return jwt.encode(payload, private_key, algorithm="RS256")
    
    def get_installation_token(self, installation_id: int) -> str:
        """Get installation access token."""
        if self._installation_token:
            return self._installation_token
        
        jwt_token = self._generate_jwt()
        
        response = requests.post(
            f"https://api.github.com/app/installations/{installation_id}/access_tokens",
            headers={
                "Authorization": f"Bearer {jwt_token}",
                "Accept": "application/vnd.github.v3+json"
            },
            timeout=30
        )
        response.raise_for_status()
        
        self._installation_token = response.json()["token"]
        return self._installation_token
    
    def get_installation_for_repo(self, owner: str, repo: str) -> int:
        """Get installation ID for a repository."""
        if not self.app_id:
            raise ValueError("GitHub App ID not configured")
        
        jwt_token = self._generate_jwt()
        
        response = requests.get(
            f"https://api.github.com/repos/{owner}/{repo}/installation",
            headers={
                "Authorization": f"Bearer {jwt_token}",
                "Accept": "application/vnd.github.v3+json"
            },
            timeout=30
        )
        response.raise_for_status()
        
        return response.json()["id"]
    
    def get_auth_headers_for_repo(self, owner: str, repo: str) -> dict:
        """Get authentication headers for a specific repo."""
        if self.token:
            return self.headers
        
        if self.app_id and self.private_key_path:
            installation_id = self.get_installation_for_repo(owner, repo)
            token = self.get_installation_token(installation_id)
            return {
                "Authorization": f"token {token}",
                "Accept": "application/vnd.github.v3+json"
            }
        
        return {}
    
    @property
    def headers(self) -> dict:
        return self._headers
    
    @property
    def is_authenticated(self) -> bool:
        return bool(self.token) or bool(self.app_id)
    
    def verify(self) -> bool:
        """Verify token is valid."""
        if not self.token:
            return False
        response = requests.get(
            "https://api.github.com/user",
            headers=self.headers,
            timeout=30
        )
        return response.status_code == 200


class GitHubClient:
    """GitHub API client for greptile-clone."""
    
    BASE_URL = "https://api.github.com"
    
    def __init__(self, auth: Optional[GitHubAuth] = None):
        self.auth = auth or GitHubAuth()
        self.session = requests.Session()
        if self.auth.headers:
            self.session.headers.update(self.auth.headers)
    
    def _get(self, endpoint: str, params: Optional[dict] = None) -> dict:
        """Make authenticated GET request."""
        url = f"{self.BASE_URL}/{endpoint.lstrip('/')}"
        response = self.session.get(url, params=params, timeout=30)
        response.raise_for_status()
        return response.json()
    
    def parse_url(self, url: str) -> tuple[str, str]:
        """Parse GitHub URL to (owner, repo)."""
        # Handle various GitHub URL formats
        patterns = [
            r"github\.com/([^/]+)/([^/]+?)(?:\.git)?/?$",
            r"github\.com/([^/]+)/([^/]+?)(?:/|$)",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1), match.group(2)
        
        raise ValueError(f"Invalid GitHub URL: {url}")
    
    def get_repo(self, owner: str, name: str) -> GitHubRepo:
        """Fetch repository information."""
        data = self._get(f"/repos/{owner}/{name}")
        return GitHubRepo(
            owner=data["owner"]["login"],
            name=data["name"],
            url=data["html_url"],
            description=data.get("description"),
            stars=data.get("stargazers_count", 0),
            language=data.get("language"),
            private=data.get("private", False),
            default_branch=data.get("default_branch", "main"),
        )
    
    def list_user_repos(
        self,
        username: Optional[str] = None,
        per_page: int = 30,
        page: int = 1,
        sort: str = "updated"
    ) -> list[GitHubRepo]:
        """List repositories for a user."""
        endpoint = f"/users/{username}/repos" if username else "/user/repos"
        params = {"per_page": per_page, "page": page, "sort": sort}
        
        data = self._get(endpoint, params)
        
        return [
            GitHubRepo(
                owner=r["owner"]["login"],
                name=r["name"],
                url=r["html_url"],
                description=r.get("description"),
                stars=r.get("stargazers_count", 0),
                language=r.get("language"),
                private=r.get("private", False),
                default_branch=r.get("default_branch", "main"),
            )
            for r in data
        ]
    
    def clone_repo(
        self,
        repo: GitHubRepo,
        destination: Path,
        branch: Optional[str] = None,
        depth: Optional[int] = None
    ) -> Path:
        """Clone a GitHub repository."""
        import subprocess
        
        # Use token in URL if authenticated
        if self.auth.token:
            clone_url = f"https://{self.auth.token}@github.com/{repo.full_name}.git"
        else:
            clone_url = repo.clone_url
        
        # Build git command
        cmd = ["git", "clone"]
        
        if branch:
            cmd.extend(["-b", branch])
        if depth:
            cmd.extend(["--depth", str(depth)])
        
        cmd.extend([clone_url, str(destination)])
        
        # Execute clone
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )
        
        return destination / repo.name
    
    def get_repo_tree(
        self,
        owner: str,
        name: str,
        recursive: bool = True
    ) -> list[dict]:
        """Get file tree of a repository via API (no clone needed)."""
        params = {"recursive": "1" if recursive else "0"}
        data = self._get(f"/repos/{owner}/{name}/git/trees/{self.get_repo(owner, name).default_branch}", params)
        return data.get("tree", [])
    
    def get_file_content(
        self,
        owner: str,
        name: str,
        path: str,
        ref: Optional[str] = None
    ) -> str:
        """Get content of a file via API (no clone needed)."""
        ref = ref or self.get_repo(owner, name).default_branch
        data = self._get(f"/repos/{owner}/{name}/contents/{path}?ref={ref}")
        
        import base64
        content = base64.b64decode(data["content"]).decode("utf-8")
        return content


class GitHubIndexer:
    """Index GitHub repositories directly via API (no local clone)."""
    
    def __init__(self, client: GitHubClient):
        self.client = client
    
    def index_repo(
        self,
        owner: str,
        name: str,
        collection_name: Optional[str] = None
    ) -> dict:
        """Index a GitHub repository via API.
        
        This fetches files via API and indexes them without cloning.
        """
        from src.indexer.parser import CodeParser
        from src.indexer.embedder import get_embedder
        from src.search.vector_store import VectorStore
        
        repo = self.client.get_repo(owner, name)
        collection = collection_name or f"{owner}_{name}"
        
        # Get file tree
        tree = self.client.get_repo_tree(owner, name, recursive=True)
        
        # Filter for code files
        code_extensions = {".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs", ".cpp", ".c", ".h"}
        code_files = [
            item for item in tree
            if item["type"] == "blob" and any(item["path"].endswith(ext) for ext in code_extensions)
        ]
        
        # Initialize indexer components
        parser = CodeParser()
        embedder = get_embedder()
        store = VectorStore(collection_name=collection)
        
        # Fetch and index each file
        chunks = []
        for file_item in code_files:
            try:
                content = self.client.get_file_content(owner, name, file_item["path"])
                # Create chunks from content
                file_chunks = list(parser.parse_string(content, filename=file_item["path"]))
                chunks.extend(file_chunks)
            except Exception as e:
                print(f"Warning: Could not index {file_item['path']}: {e}")
                continue
        
        if not chunks:
            return {"status": "empty", "files": 0, "chunks": 0}
        
        # Generate embeddings and store
        embedded_chunks = embedder.embed_code_chunks(chunks, show_progress=True)
        store.add_chunks(embedded_chunks)
        
        return {
            "status": "complete",
            "repo": repo.full_name,
            "files": len(code_files),
            "chunks": len(chunks),
            "collection": collection,
        }


def setup_github_auth() -> GitHubAuth:
    """Interactive setup for GitHub authentication."""
    token = os.environ.get("GITHUB_TOKEN")
    
    if not token:
        print("🔑 GitHub Token Setup")
        print("=" * 50)
        print("To access private repos and higher rate limits:")
        print("1. Go to https://github.com/settings/tokens")
        print("2. Generate new token with 'repo' scope")
        print("3. Set environment variable: export GITHUB_TOKEN=your_token")
        print()
        print("Or enter token now (will not be saved):")
        token = input("Token (press Enter to skip): ").strip()
    
    auth = GitHubAuth(token if token else None)
    
    if auth.is_authenticated:
        if auth.verify():
            print("✅ GitHub authentication verified!")
        else:
            print("⚠️  Invalid token")
    else:
        print("⚠️  No token provided — public repos only, lower rate limits")
    
    return auth
