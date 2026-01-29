"""
Context-aware code review for Semantic Engine.

Uses full repository context (not just PR diff) to provide smarter reviews.
"""

from dataclasses import dataclass
from typing import List, Optional
import ast
import re

from src.code_reviewer import ReviewComment, Severity
from src.repo_ingestor import RepoIngestor, CodeSymbol


@dataclass
class ContextualInsight:
    """An insight derived from repository context"""
    type: str  # pattern, dependency, impact, style
    message: str
    severity: Severity
    related_files: List[str]
    suggestion: Optional[str] = None


class ContextAwareReviewer:
    """Review code changes with full repository context"""
    
    def __init__(self, ingestor: RepoIngestor):
        self.ingestor = ingestor
        self.graph = ingestor.graph
    
    def review_with_context(
        self,
        file_path: str,
        changed_code: str,
        change_type: str = "modified"  # added, removed, modified
    ) -> List[ContextualInsight]:
        """
        Review a code change with full repository context.
        
        Args:
            file_path: Path to the changed file
            changed_code: The new/changed code
            change_type: Type of change
        
        Returns:
            List of contextual insights
        """
        insights = []
        
        # 1. Cross-file impact analysis
        impact_insights = self._analyze_cross_file_impact(file_path, changed_code)
        insights.extend(impact_insights)
        
        # 2. Pattern consistency check
        pattern_insights = self._check_pattern_consistency(file_path, changed_code)
        insights.extend(pattern_insights)
        
        # 3. Dependency analysis
        dep_insights = self._analyze_dependencies(file_path, changed_code)
        insights.extend(dep_insights)
        
        # 4. Style consistency
        style_insights = self._check_style_consistency(file_path, changed_code)
        insights.extend(style_insights)
        
        return insights
    
    def _analyze_cross_file_impact(
        self,
        file_path: str,
        changed_code: str
    ) -> List[ContextualInsight]:
        """Analyze what other files might be affected by this change"""
        insights = []
        
        # Get symbols defined in this file
        try:
            tree = ast.parse(changed_code)
        except SyntaxError:
            return insights
        
        defined_symbols = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                defined_symbols.append(node.name)
        
        # Find files that depend on these symbols
        impacted_files = []
        for symbol in defined_symbols:
            # Look for usages in other files
            for node_id in self.graph.nodes():
                if node_id.startswith("symbol:") and symbol in node_id:
                    # Check if other files call this symbol
                    for predecessor in self.graph.predecessors(node_id):
                        if predecessor.startswith("file:"):
                            other_file = predecessor.replace("file:", "")
                            if other_file != file_path and other_file not in impacted_files:
                                impacted_files.append(other_file)
        
        if impacted_files:
            insights.append(ContextualInsight(
                type="impact",
                message=f"This change may affect {len(impacted_files)} other file(s): " + 
                        ", ".join(impacted_files[:5]),
                severity=Severity.INFO,
                related_files=impacted_files,
                suggestion="Consider running tests on these files"
            ))
        
        return insights
    
    def _check_pattern_consistency(
        self,
        file_path: str,
        changed_code: str
    ) -> List[ContextualInsight]:
        """Check if the change follows existing patterns in the repo"""
        insights = []
        
        # Extract patterns from the changed code
        patterns = self._extract_patterns(changed_code)
        
        # Compare with patterns in the rest of the repo
        repo_patterns = self._get_repo_patterns(file_path)
        
        # Check for inconsistent error handling
        if patterns.get('uses_try_except') and not repo_patterns.get('uses_try_except'):
            insights.append(ContextualInsight(
                type="pattern",
                message="This file introduces try/except blocks while the rest of the codebase doesn't use them extensively",
                severity=Severity.WARNING,
                related_files=[file_path],
                suggestion="Ensure this follows the project's error handling conventions"
            ))
        
        # Check for inconsistent logging
        if patterns.get('uses_print') and repo_patterns.get('uses_logging'):
            insights.append(ContextualInsight(
                type="pattern",
                message="Using print() instead of logging (which is used elsewhere in the repo)",
                severity=Severity.WARNING,
                related_files=[file_path],
                suggestion="Replace print() with logger calls for consistency"
            ))
        
        return insights
    
    def _extract_patterns(self, code: str) -> dict:
        """Extract code patterns from source"""
        patterns = {
            'uses_try_except': False,
            'uses_print': False,
            'uses_logging': False,
            'function_count': 0,
            'class_count': 0,
        }
        
        try:
            tree = ast.parse(code)
        except:
            return patterns
        
        for node in ast.walk(tree):
            if isinstance(node, ast.Try):
                patterns['uses_try_except'] = True
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id == 'print':
                        patterns['uses_print'] = True
            elif isinstance(node, ast.Attribute):
                if node.attr in ['debug', 'info', 'warning', 'error']:
                    patterns['uses_logging'] = True
            elif isinstance(node, ast.FunctionDef):
                patterns['function_count'] += 1
            elif isinstance(node, ast.ClassDef):
                patterns['class_count'] += 1
        
        return patterns
    
    def _get_repo_patterns(self, exclude_file: str) -> dict:
        """Get aggregate patterns from the repo (excluding the changed file)"""
        # This would scan other files - simplified for now
        return {
            'uses_try_except': True,  # Assume common
            'uses_print': False,
            'uses_logging': True,
        }
    
    def _analyze_dependencies(
        self,
        file_path: str,
        changed_code: str
    ) -> List[ContextualInsight]:
        """Analyze new dependencies introduced"""
        insights = []
        
        # Parse imports
        try:
            tree = ast.parse(changed_code)
        except:
            return insights
        
        new_imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    new_imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for alias in node.names:
                    new_imports.append(f"{module}.{alias.name}")
        
        # Check for unusual imports
        unusual = [i for i in new_imports if i not in ['os', 'sys', 'json', 'typing', 'datetime']]
        
        if unusual:
            insights.append(ContextualInsight(
                type="dependency",
                message=f"New dependencies introduced: {', '.join(unusual[:3])}",
                severity=Severity.INFO,
                related_files=[file_path],
                suggestion="Ensure these dependencies are in requirements.txt"
            ))
        
        return insights
    
    def _check_style_consistency(
        self,
        file_path: str,
        changed_code: str
    ) -> List[ContextualInsight]:
        """Check style consistency with rest of repo"""
        insights = []
        
        # Check docstring presence
        try:
            tree = ast.parse(changed_code)
        except:
            return insights
        
        functions_without_docs = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                if not ast.get_docstring(node):
                    functions_without_docs.append(node.name)
        
        if functions_without_docs:
            insights.append(ContextualInsight(
                type="style",
                message=f"{len(functions_without_docs)} function(s)/class(es) missing docstrings",
                severity=Severity.INFO,
                related_files=[file_path],
                suggestion=f"Add docstrings to: {', '.join(functions_without_docs[:3])}"
            ))
        
        return insights
    
    def convert_to_comments(
        self,
        insights: List[ContextualInsight],
        line_number: int = 1
    ) -> List[ReviewComment]:
        """Convert insights to review comments"""
        comments = []
        
        for insight in insights:
            # Map severity
            severity_map = {
                'info': Severity.INFO,
                'warning': Severity.WARNING,
                'error': Severity.ERROR,
            }
            
            comment = ReviewComment(
                path="",  # Will be set by caller
                line=line_number,
                message=insight.message,
                severity=insight.severity,
                suggestion=insight.suggestion,
                rule_id=f"context-{insight.type}"
            )
            comments.append(comment)
        
        return comments


def review_pr_with_context(
    client,
    owner: str,
    repo: str,
    pr_number: int,
    repo_collection: str
) -> List[ContextualInsight]:
    """
    Review a PR with full repository context.
    
    This is the main entry point for context-aware reviews.
    """
    from src.pr_analyzer import PRAnalyzer
    from src.github_integration import GitHubClient, GitHubAuth
    
    # Load repository context
    ingestor = RepoIngestor()
    # Note: In real implementation, would load from stored collection
    
    reviewer = ContextAwareReviewer(ingestor)
    analyzer = PRAnalyzer(client)
    
    # Get PR files
    files = analyzer.get_pr_files(owner, repo, pr_number)
    
    all_insights = []
    
    for file in files:
        if not file.filename.endswith('.py'):
            continue
        
        # Get the changed code from patch
        if file.patch:
            # Extract added lines
            changed_lines = []
            for line in file.patch.split('\n'):
                if line.startswith('+') and not line.startswith('+++'):
                    changed_lines.append(line[1:])
            
            changed_code = '\n'.join(changed_lines)
            
            # Review with context
            insights = reviewer.review_with_context(
                file.filename,
                changed_code,
                file.status
            )
            
            all_insights.extend(insights)
    
    return all_insights
