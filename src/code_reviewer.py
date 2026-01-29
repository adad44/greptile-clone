"""
Automated code review system for greptile-clone.

Features:
- Detect code issues, bugs, anti-patterns
- Post review comments on PRs
- Suggest fixes
- Integration with GitHub PR review API
"""

import ast
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import requests


class Severity(Enum):
    """Issue severity levels."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass
class ReviewComment:
    """A review comment to post on a PR."""
    path: str  # File path
    line: int  # Line number (1-indexed)
    message: str  # Comment text
    severity: Severity = Severity.WARNING
    suggestion: Optional[str] = None  # Suggested fix
    rule_id: Optional[str] = None  # Rule that triggered this
    
    def to_github_payload(self, commit_id: str) -> dict:
        """Convert to GitHub API payload format."""
        body = f"**{self.severity.value.upper()}**: {self.message}"
        if self.rule_id:
            body += f"\n\n*Rule: `{self.rule_id}`*"
        if self.suggestion:
            body += f"\n\n**Suggestion:**\n```suggestion\n{self.suggestion}\n```"
        
        return {
            "path": self.path,
            "line": self.line,
            "body": body,
            "commit_id": commit_id,
        }


@dataclass
class ReviewResult:
    """Result of reviewing a PR."""
    pr_url: str
    comments: list[ReviewComment] = field(default_factory=list)
    summary: str = ""
    event: Optional[str] = None  # "APPROVE", "REQUEST_CHANGES", "COMMENT"
    
    @property
    def has_issues(self) -> bool:
        return len(self.comments) > 0
    
    @property
    def error_count(self) -> int:
        return sum(1 for c in self.comments if c.severity == Severity.ERROR)
    
    @property
    def warning_count(self) -> int:
        return sum(1 for c in self.comments if c.severity == Severity.WARNING)


class CodeReviewer:
    """Review code changes and detect issues."""
    
    def __init__(self):
        self.rules = self._load_rules()
    
    def _load_rules(self) -> list:
        """Load all review rules."""
        return [
            DuplicateSortKeyRule(),
            UnusedImportRule(),
            BareExceptRule(),
            MutableDefaultArgRule(),
            DebugPrintRule(),
            ComparisonToNoneRule(),
            ChainedComparisonRule(),
            ListComprehensionRule(),
        ]
    
    def review_file(self, path: str, content: str, patch: Optional[str] = None) -> list[ReviewComment]:
        """Review a single file and return comments."""
        comments = []
        
        for rule in self.rules:
            if rule.applies_to(path):
                issues = rule.check(path, content, patch)
                comments.extend(issues)
        
        return comments
    
    def review_patch(self, path: str, patch: str) -> list[ReviewComment]:
        """Review only the changed lines in a patch."""
        comments = []
        
        # Parse patch to get changed lines
        changed_lines = self._parse_patch(patch)
        
        for line_num, line_content in changed_lines:
            for rule in self.rules:
                if rule.applies_to(path):
                    issue = rule.check_line(path, line_num, line_content)
                    if issue:
                        comments.append(issue)
        
        return comments
    
    def _parse_patch(self, patch: str) -> list[tuple[int, str]]:
        """Parse git patch to extract changed lines."""
        lines = []
        current_line = 0
        
        for line in patch.split('\n'):
            if line.startswith('@@'):
                # Parse hunk header: @@ -old_start,old_count +new_start,new_count @@
                match = re.match(r'@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@', line)
                if match:
                    current_line = int(match.group(1)) - 1
            elif line.startswith('+') and not line.startswith('+++'):
                current_line += 1
                lines.append((current_line, line[1:]))
            elif not line.startswith('-') and not line.startswith('\\'):
                current_line += 1
        
        return lines


class ReviewRule:
    """Base class for review rules."""
    
    rule_id: str = ""
    severity: Severity = Severity.WARNING
    
    def applies_to(self, path: str) -> bool:
        """Check if this rule applies to the given file."""
        return path.endswith('.py')
    
    def check(self, path: str, content: str, patch: Optional[str] = None) -> list[ReviewComment]:
        """Check the file content for issues."""
        return []
    
    def check_line(self, path: str, line_num: int, line_content: str) -> Optional[ReviewComment]:
        """Check a single line for issues."""
        return None


class DuplicateSortKeyRule(ReviewRule):
    """
    Detect duplicate keys in sort functions.
    
    Example:
        tiles.sort(key=lambda tile: (tile.y, tile.y))  # Bug!
    """
    rule_id = "duplicate-sort-key"
    severity = Severity.ERROR
    
    def check(self, path: str, content: str, patch: Optional[str] = None) -> list[ReviewComment]:
        comments = []
        
        # Pattern: .sort(key=lambda x: (x.a, x.a)) or sorted(..., key=lambda x: (x.a, x.a))
        pattern = r'\.(sort|sorted)\s*\([^)]*key\s*=\s*lambda\s+\w+\s*:\s*\(([^)]+)\)'
        
        for match in re.finditer(pattern, content):
            line_num = content[:match.start()].count('\n') + 1
            tuple_content = match.group(2)
            
            # Check for duplicates in the tuple
            parts = [p.strip() for p in tuple_content.split(',')]
            seen = set()
            for part in parts:
                if part in seen:
                    comments.append(ReviewComment(
                        path=path,
                        line=line_num,
                        message=f"Duplicate sort key `{part}` has no effect. Did you mean to use a different key?",
                        severity=Severity.ERROR,
                        suggestion=self._suggest_fix(match.group(0), parts, part),
                        rule_id=self.rule_id,
                    ))
                seen.add(part)
        
        return comments
    
    def _suggest_fix(self, original: str, parts: list[str], duplicate: str) -> str:
        """Suggest a fix for the duplicate key."""
        # Try to find what the second key should be
        # Common patterns: x.y -> x.x, a.b -> a.c, etc.
        suggestions = []
        
        for part in parts:
            if part != duplicate:
                # Suggest using the non-duplicate key
                base = duplicate.rsplit('.', 1)[0] if '.' in duplicate else duplicate
                if '.' in part:
                    other_attr = part.rsplit('.', 1)[-1]
                    suggestions.append(f"{base}.{other_attr}")
        
        if suggestions:
            new_tuple = ', '.join([duplicate, suggestions[0]])
            return original.replace(f"({', '.join(parts)})", f"({new_tuple})")
        
        return original


class UnusedImportRule(ReviewRule):
    """Detect unused imports."""
    rule_id = "unused-import"
    severity = Severity.WARNING
    
    def check(self, path: str, content: str, patch: Optional[str] = None) -> list[ReviewComment]:
        comments = []
        
        try:
            tree = ast.parse(content)
        except SyntaxError:
            return comments
        
        # Find all imports
        imports = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.asname if alias.asname else alias.name
                    imports[name] = node
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    name = alias.asname if alias.asname else alias.name
                    if name == '*':
                        continue
                    imports[name] = node
        
        # Find all usages
        used = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                used.add(node.id)
            elif isinstance(node, ast.Attribute):
                # For "module.func", check if "module" is used
                if isinstance(node.value, ast.Name):
                    used.add(node.value.id)
        
        # Find unused
        for name, node in imports.items():
            if name not in used:
                comments.append(ReviewComment(
                    path=path,
                    line=node.lineno,
                    message=f"Unused import `{name}`. Consider removing it.",
                    severity=Severity.WARNING,
                    suggestion="# Remove this line",
                    rule_id=self.rule_id,
                ))
        
        return comments


class BareExceptRule(ReviewRule):
    """Detect bare except clauses."""
    rule_id = "bare-except"
    severity = Severity.ERROR
    
    def check_line(self, path: str, line_num: int, line_content: str) -> Optional[ReviewComment]:
        if re.search(r'^\s*except\s*:', line_content):
            return ReviewComment(
                path=path,
                line=line_num,
                message="Bare `except:` clause catches all exceptions including KeyboardInterrupt. Use `except Exception:` instead.",
                severity=Severity.ERROR,
                suggestion=line_content.replace("except:", "except Exception:"),
                rule_id=self.rule_id,
            )
        return None


class MutableDefaultArgRule(ReviewRule):
    """Detect mutable default arguments."""
    rule_id = "mutable-default-arg"
    severity = Severity.ERROR
    
    def check(self, path: str, content: str, patch: Optional[str] = None) -> list[ReviewComment]:
        comments = []
        
        try:
            tree = ast.parse(content)
        except SyntaxError:
            return comments
        
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for default in node.args.defaults + node.args.kw_defaults:
                    if default is None:
                        continue
                    if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                        comments.append(ReviewComment(
                            path=path,
                            line=node.lineno,
                            message=f"Mutable default argument in function `{node.name}`. Use `None` as default and initialize inside function.",
                            severity=Severity.ERROR,
                            suggestion=self._fix_mutable_default(node, default),
                            rule_id=self.rule_id,
                        ))
        
        return comments
    
    def _fix_mutable_default(self, func: ast.FunctionDef, default: ast.AST) -> str:
        """Generate fix for mutable default argument."""
        # This is a simplified fix suggestion
        return f"def {func.name}(..., arg=None):\n    if arg is None:\n        arg = []"


class DebugPrintRule(ReviewRule):
    """Detect print statements (likely debug code)."""
    rule_id = "debug-print"
    severity = Severity.WARNING
    
    def check_line(self, path: str, line_num: int, line_content: str) -> Optional[ReviewComment]:
        # Match print( but not print(f"...") in a nice way or print statements in general
        if re.search(r'\bprint\s*\(', line_content):
            # Skip if it's a comment or string
            stripped = line_content.strip()
            if not stripped.startswith('#') and not stripped.startswith('"""') and not stripped.startswith("'''"):
                return ReviewComment(
                    path=path,
                    line=line_num,
                    message="Debug `print` statement found. Consider using a proper logging framework.",
                    severity=Severity.WARNING,
                    suggestion=line_content.replace("print(", "logger.debug(", 1),
                    rule_id=self.rule_id,
                )
        return None


class ComparisonToNoneRule(ReviewRule):
    """Detect '== None' instead of 'is None'."""
    rule_id = "comparison-to-none"
    severity = Severity.WARNING
    
    def check_line(self, path: str, line_num: int, line_content: str) -> Optional[ReviewComment]:
        if re.search(r'==\s*None\b', line_content):
            return ReviewComment(
                path=path,
                line=line_num,
                message="Use `is None` instead of `== None` for identity comparison.",
                severity=Severity.WARNING,
                suggestion=line_content.replace("== None", "is None"),
                rule_id=self.rule_id,
            )
        if re.search(r'!=\s*None\b', line_content):
            return ReviewComment(
                path=path,
                line=line_num,
                message="Use `is not None` instead of `!= None` for identity comparison.",
                severity=Severity.WARNING,
                suggestion=line_content.replace("!= None", "is not None"),
                rule_id=self.rule_id,
            )
        return None


class ChainedComparisonRule(ReviewRule):
    """Suggest chained comparisons."""
    rule_id = "chained-comparison"
    severity = Severity.INFO
    
    def check_line(self, path: str, line_num: int, line_content: str) -> Optional[ReviewComment]:
        # Pattern: a < b and b < c -> a < b < c
        pattern = r'(\w+)\s*([<>=]+)\s*(\w+)\s+and\s+\3\s*([<>=]+)\s*(\w+)'
        match = re.search(pattern, line_content)
        if match:
            return ReviewComment(
                path=path,
                line=line_num,
                message=f"Consider using chained comparison: `{match.group(1)} {match.group(2)} {match.group(3)} {match.group(4)} {match.group(5)}`",
                severity=Severity.INFO,
                rule_id=self.rule_id,
            )
        return None


class ListComprehensionRule(ReviewRule):
    """Suggest list comprehensions over map/filter."""
    rule_id = "list-comprehension"
    severity = Severity.INFO
    
    def check_line(self, path: str, line_num: int, line_content: str) -> Optional[ReviewComment]:
        # Pattern: list(map(lambda x: ..., items))
        if re.search(r'list\s*\(\s*map\s*\(\s*lambda', line_content):
            return ReviewComment(
                path=path,
                line=line_num,
                message="Consider using a list comprehension instead of `list(map(lambda ...))`.",
                severity=Severity.INFO,
                suggestion="# Replace with: [f(x) for x in items]",
                rule_id=self.rule_id,
            )
        return None


class GitHubReviewPoster:
    """Post reviews to GitHub PRs."""
    
    def __init__(self, client):
        self.client = client
    
    def submit_review(
        self,
        owner: str,
        repo: str,
        pr_number: int,
        review: ReviewResult,
        commit_id: Optional[str] = None
    ) -> dict:
        """Submit a review to a GitHub PR."""
        
        # Get PR info to get commit ID if not provided
        if not commit_id:
            pr_data = self.client._get(f"/repos/{owner}/{repo}/pulls/{pr_number}")
            commit_id = pr_data["head"]["sha"]
        
        # Build review payload
        payload = {
            "commit_id": commit_id,
            "body": review.summary or self._generate_summary(review),
            "event": review.event or ("REQUEST_CHANGES" if review.error_count > 0 else "COMMENT"),
            "comments": [c.to_github_payload(commit_id) for c in review.comments],
        }
        
        # Submit review
        url = f"{self.client.BASE_URL}/repos/{owner}/{repo}/pulls/{pr_number}/reviews"
        response = self.client.session.post(url, json=payload, timeout=30)
        response.raise_for_status()
        
        return response.json()
    
    def _generate_summary(self, review: ReviewResult) -> str:
        """Generate a summary for the review."""
        lines = [
            "## 🤖 Automated Code Review",
            "",
        ]
        
        if review.error_count > 0:
            lines.append(f"⚠️ Found **{review.error_count}** error(s) that should be fixed.")
        
        if review.warning_count > 0:
            lines.append(f"⚡ Found **{review.warning_count}** warning(s) to consider.")
        
        if not review.has_issues:
            lines.append("✅ No issues found! Great job!")
        
        lines.extend([
            "",
            "Please review the comments below and address any issues.",
            "",
            "---",
            "*Powered by greptile-clone*",
        ])
        
        return "\n".join(lines)


def review_pr(client, owner: str, repo: str, pr_number: int, post_comments: bool = True) -> ReviewResult:
    """
    Review a PR and optionally post comments.
    
    Args:
        client: GitHubClient instance
        owner: Repository owner
        repo: Repository name
        pr_number: PR number
        post_comments: Whether to post review comments to GitHub
    
    Returns:
        ReviewResult with all findings
    """
    from src.pr_analyzer import PRAnalyzer
    
    analyzer = PRAnalyzer(client)
    reviewer = CodeReviewer()
    poster = GitHubReviewPoster(client)
    
    # Get PR files
    files = analyzer.get_pr_files(owner, repo, pr_number)
    
    all_comments = []
    
    for file in files:
        # Only review Python files
        if not file.filename.endswith('.py'):
            continue
        
        # Review the patch (changed lines only)
        if file.patch:
            comments = reviewer.review_patch(file.filename, file.patch)
            all_comments.extend(comments)
    
    # Build review result
    result = ReviewResult(
        pr_url=f"https://github.com/{owner}/{repo}/pull/{pr_number}",
        comments=all_comments,
    )
    
    # Post to GitHub if requested and there are issues
    if post_comments and all_comments:
        try:
            poster.submit_review(owner, repo, pr_number, result)
            result.summary = f"Posted {len(all_comments)} review comment(s) to GitHub."
        except Exception as e:
            result.summary = f"Review completed but failed to post: {e}"
    else:
        result.summary = f"Found {len(all_comments)} issue(s)."
    
    return result
