"""
PR Summary and Review functionality for greptile-clone.

Features:
- AI-generated PR summaries
- File-by-file breakdowns
- Mermaid diagrams for architecture changes
- Confidence scores for changes
"""

import re
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urlparse

import requests


@dataclass
class PRFile:
    """Represents a file changed in a PR."""
    filename: str
    status: str  # added, removed, modified, renamed
    additions: int
    deletions: int
    changes: int
    patch: Optional[str] = None
    previous_filename: Optional[str] = None
    
    @property
    def is_new(self) -> bool:
        return self.status == "added"
    
    @property
    def is_deleted(self) -> bool:
        return self.status == "removed"
    
    @property
    def is_renamed(self) -> bool:
        return self.status == "renamed"
    
    @property
    def change_ratio(self) -> float:
        """Ratio of additions to total changes."""
        total = self.additions + self.deletions
        return self.additions / total if total > 0 else 0.0


@dataclass
class PRSummary:
    """AI-generated summary of a PR."""
    title: str
    overview: str
    key_changes: list[str]
    files_breakdown: list[dict]
    architecture_changes: Optional[str] = None  # Mermaid diagram
    confidence_score: float = 0.0  # 0-100
    risk_assessment: str = ""
    suggestions: list[str] = field(default_factory=list)


@dataclass
class PullRequest:
    """Represents a GitHub Pull Request."""
    number: int
    title: str
    body: Optional[str]
    state: str
    user: str
    head_branch: str
    base_branch: str
    created_at: str
    updated_at: str
    mergeable: Optional[bool]
    additions: int
    deletions: int
    changed_files: int
    commits: int
    url: str
    html_url: str


class PRAnalyzer:
    """Analyze GitHub PRs and generate summaries."""
    
    def __init__(self, client):
        self.client = client
    
    def parse_pr_url(self, url: str) -> tuple[str, str, int]:
        """Parse GitHub PR URL to (owner, repo, pr_number)."""
        patterns = [
            r"github\.com/([^/]+)/([^/]+)/pull/(\d+)",
            r"github\.com/([^/]+)/([^/]+)/pulls/(\d+)",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1), match.group(2), int(match.group(3))
        
        raise ValueError(f"Invalid GitHub PR URL: {url}")
    
    def get_pr(self, owner: str, repo: str, number: int) -> PullRequest:
        """Fetch PR details."""
        data = self.client._get(f"/repos/{owner}/{repo}/pulls/{number}")
        
        return PullRequest(
            number=data["number"],
            title=data["title"],
            body=data.get("body"),
            state=data["state"],
            user=data["user"]["login"],
            head_branch=data["head"]["ref"],
            base_branch=data["base"]["ref"],
            created_at=data["created_at"],
            updated_at=data["updated_at"],
            mergeable=data.get("mergeable"),
            additions=data["additions"],
            deletions=data["deletions"],
            changed_files=data["changed_files"],
            commits=data["commits"],
            url=data["url"],
            html_url=data["html_url"],
        )
    
    def get_pr_files(self, owner: str, repo: str, number: int) -> list[PRFile]:
        """Fetch files changed in a PR."""
        files_data = self.client._get(f"/repos/{owner}/{repo}/pulls/{number}/files")
        
        return [
            PRFile(
                filename=f["filename"],
                status=f["status"],
                additions=f["additions"],
                deletions=f["deletions"],
                changes=f["changes"],
                patch=f.get("patch"),
                previous_filename=f.get("previous_filename"),
            )
            for f in files_data
        ]
    
    def generate_summary(
        self,
        owner: str,
        repo: str,
        number: int,
        include_diagram: bool = True,
        use_llm: bool = True
    ) -> PRSummary:
        """Generate AI summary of a PR."""
        # Fetch PR data
        pr = self.get_pr(owner, repo, number)
        files = self.get_pr_files(owner, repo, number)
        
        # Build key changes list
        key_changes = self._extract_key_changes(pr, files)
        
        # File breakdown
        files_breakdown = self._analyze_files(files)
        
        # Generate architecture diagram if requested
        architecture_changes = None
        if include_diagram:
            architecture_changes = self._generate_architecture_diagram(files)
        
        # Calculate confidence score
        confidence = self._calculate_confidence(pr, files)
        
        # Risk assessment
        risk = self._assess_risk(pr, files)
        
        # Suggestions
        suggestions = self._generate_suggestions(pr, files)
        
        # Generate overview with LLM if available
        if use_llm:
            try:
                from src.llm_client import get_llm
                llm = get_llm()
                
                overview = llm.generate_pr_summary(
                    pr_title=pr.title,
                    pr_description=pr.body,
                    files_changed=[{"filename": f.filename, "additions": f.additions, "deletions": f.deletions} for f in files[:20]],
                    total_changes={"additions": pr.additions, "deletions": pr.deletions, "files": pr.changed_files}
                )
            except Exception as e:
                # Fallback to rule-based
                overview = self._generate_overview(pr, files)
        else:
            overview = self._generate_overview(pr, files)
        
        return PRSummary(
            title=pr.title,
            overview=overview,
            key_changes=key_changes,
            files_breakdown=files_breakdown,
            architecture_changes=architecture_changes,
            confidence_score=confidence,
            risk_assessment=risk,
            suggestions=suggestions,
        )
    
    def _extract_key_changes(self, pr: PullRequest, files: list[PRFile]) -> list[str]:
        """Extract key changes from PR."""
        changes = []
        
        # Analyze PR title and body
        title_lower = pr.title.lower()
        
        # Check for common patterns
        if any(word in title_lower for word in ["fix", "bug", "resolve", "issue"]):
            changes.append("🐛 Bug fix")
        if any(word in title_lower for word in ["feat", "feature", "add", "implement"]):
            changes.append("✨ New feature")
        if any(word in title_lower for word in ["refactor", "clean", "improve"]):
            changes.append("♻️ Code refactoring")
        if any(word in title_lower for word in ["test", "spec"]):
            changes.append("🧪 Tests added/modified")
        if any(word in title_lower for word in ["doc", "readme", "comment"]):
            changes.append("📝 Documentation")
        
        # Analyze file changes
        new_files = [f for f in files if f.is_new]
        deleted_files = [f for f in files if f.is_deleted]
        
        if new_files:
            changes.append(f"📁 {len(new_files)} new file(s) added")
        if deleted_files:
            changes.append(f"🗑️ {len(deleted_files)} file(s) removed")
        
        # Large changes
        if pr.additions + pr.deletions > 500:
            changes.append(f"📊 Large change: +{pr.additions}/-{pr.deletions} lines")
        
        return changes
    
    def _analyze_files(self, files: list[PRFile]) -> list[dict]:
        """Analyze each file in the PR."""
        breakdown = []
        
        for f in files:
            analysis = {
                "filename": f.filename,
                "status": f.status,
                "changes": f.changes,
                "additions": f.additions,
                "deletions": f.deletions,
                "impact": self._assess_file_impact(f),
            }
            breakdown.append(analysis)
        
        # Sort by impact (changes descending)
        breakdown.sort(key=lambda x: x["changes"], reverse=True)
        
        return breakdown
    
    def _assess_file_impact(self, file: PRFile) -> str:
        """Assess the impact level of a file change."""
        if file.is_new and file.changes > 100:
            return "high"
        elif file.changes > 50:
            return "medium"
        elif file.is_deleted:
            return "high" if ".py" in file.filename else "medium"
        else:
            return "low"
    
    def _generate_architecture_diagram(self, files: list[PRFile]) -> Optional[str]:
        """Generate a mermaid diagram showing architecture changes."""
        # Filter for relevant files
        code_files = [f for f in files if f.filename.endswith(('.py', '.js', '.ts', '.go', '.rs'))]
        
        if not code_files:
            return None
        
        # Extract module/class names from filenames
        modules = []
        for f in code_files[:10]:  # Limit to top 10 files
            name = f.filename.split('/')[-1].replace('.py', '').replace('.js', '').replace('.ts', '')
            modules.append(name)
        
        # Generate mermaid diagram
        diagram = ["graph TD"]
        
        # Add changed modules
        for i, module in enumerate(modules):
            diagram.append(f"    M{i}[{module}]")
        
        # Add relationships (simplified)
        if len(modules) > 1:
            for i in range(len(modules) - 1):
                diagram.append(f"    M{i} --> M{i+1}")
        
        return "\n".join(diagram)
    
    def _calculate_confidence(self, pr: PullRequest, files: list[PRFile]) -> float:
        """Calculate confidence score (0-100)."""
        score = 70.0  # Base score
        
        # Boost for small, focused PRs
        if pr.changed_files <= 5:
            score += 10
        if pr.additions + pr.deletions < 200:
            score += 10
        
        # Boost for tests
        test_files = [f for f in files if 'test' in f.filename.lower()]
        if test_files:
            score += 10
        
        # Penalty for very large PRs
        if pr.changed_files > 20:
            score -= 10
        if pr.additions + pr.deletions > 1000:
            score -= 15
        
        # Penalty for deleted files without tests
        deleted = [f for f in files if f.is_deleted]
        if deleted and not test_files:
            score -= 5
        
        return max(0, min(100, score))
    
    def _assess_risk(self, pr: PullRequest, files: list[PRFile]) -> str:
        """Assess the risk level of the PR."""
        risks = []
        
        # Check for deleted files
        if any(f.is_deleted for f in files):
            risks.append("Contains file deletions")
        
        # Check for modified core files
        core_files = [f for f in files if any(x in f.filename.lower() for x in ['main', 'app', 'core', 'config'])]
        if core_files:
            risks.append(f"Modifies core files ({len(core_files)})")
        
        # Large changes
        if pr.additions + pr.deletions > 500:
            risks.append("Large change set")
        
        # No tests
        test_files = [f for f in files if 'test' in f.filename.lower()]
        if not test_files and pr.additions > 50:
            risks.append("No test changes detected")
        
        if not risks:
            return "Low risk — routine changes"
        elif len(risks) <= 2:
            return f"Medium risk — {', '.join(risks[:2])}"
        else:
            return f"High risk — {', '.join(risks[:3])}, etc."
    
    def _generate_suggestions(self, pr: PullRequest, files: list[PRFile]) -> list[str]:
        """Generate suggestions for the PR."""
        suggestions = []
        
        # Check for tests
        test_files = [f for f in files if 'test' in f.filename.lower()]
        code_files = [f for f in files if f.filename.endswith(('.py', '.js', '.ts', '.go')) and 'test' not in f.filename.lower()]
        
        if code_files and not test_files:
            suggestions.append("🧪 Consider adding tests for new/changed functionality")
        
        # Large PRs
        if pr.changed_files > 10:
            suggestions.append("📦 Consider splitting into smaller PRs for easier review")
        
        # Documentation
        if any(f.is_new for f in files):
            suggestions.append("📝 Ensure new files have proper documentation/comments")
        
        # Check for WIP
        if any(x in pr.title.upper() for x in ['WIP', 'DRAFT', 'TODO']):
            suggestions.append("⚠️ PR marked as work-in-progress — convert to ready for review when done")
        
        return suggestions
    
    def _generate_overview(self, pr: PullRequest, files: list[PRFile]) -> str:
        """Generate a high-level overview of the PR."""
        parts = [
            f"**{pr.title}** by @{pr.user}",
            "",
            f"📊 **Stats:** +{pr.additions}/-{pr.deletions} lines across {pr.changed_files} files",
            f"🌿 **Branch:** {pr.head_branch} → {pr.base_branch}",
        ]
        
        if pr.body:
            # Clean up body
            body_clean = pr.body[:500] + "..." if len(pr.body) > 500 else pr.body
            parts.extend(["", "📝 **Description:**", body_clean])
        
        return "\n".join(parts)


def format_pr_summary(summary: PRSummary) -> str:
    """Format PR summary for display."""
    lines = [
        "=" * 70,
        f"📋 PR Summary: {summary.title}",
        "=" * 70,
        "",
        summary.overview,
        "",
        "🎯 Key Changes:",
    ]
    
    for change in summary.key_changes:
        lines.append(f"  • {change}")
    
    lines.extend([
        "",
        f"🎚️ Confidence Score: {summary.confidence_score:.0f}/100",
        f"⚠️ Risk Assessment: {summary.risk_assessment}",
    ])
    
    if summary.suggestions:
        lines.extend([
            "",
            "💡 Suggestions:",
        ])
        for suggestion in summary.suggestions:
            lines.append(f"  • {suggestion}")
    
    lines.extend([
        "",
        "📁 File Breakdown:",
    ])
    
    for fb in summary.files_breakdown[:10]:  # Top 10 files
        icon = {"added": "+", "removed": "-", "modified": "~", "renamed": "→"}.get(fb["status"], "?")
        lines.append(f"  {icon} {fb['filename']} ({fb['changes']} changes) — {fb['impact']} impact")
    
    if len(summary.files_breakdown) > 10:
        lines.append(f"  ... and {len(summary.files_breakdown) - 10} more files")
    
    if summary.architecture_changes:
        lines.extend([
            "",
            "🏗️ Architecture Diagram:",
            "```mermaid",
            summary.architecture_changes,
            "```",
        ])
    
    lines.append("=" * 70)
    
    return "\n".join(lines)
