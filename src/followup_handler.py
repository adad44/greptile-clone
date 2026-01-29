"""
Interactive follow-up system for Semantic Engine.

Handles replies to review comments with @semantic mentions.
Provides intelligent answers based on repository context.
"""

import re
from dataclasses import dataclass
from typing import Optional, List
from enum import Enum


class QueryType(Enum):
    """Types of follow-up queries"""
    WHY = "why"  # Why is this an issue?
    HOW = "how"  # How do I fix this?
    WHAT = "what"  # What does this mean?
    IMPACT = "impact"  # What's the impact?
    ALTERNATIVE = "alternative"  # Are there alternatives?
    EXPLAIN = "explain"  # Explain this more
    OTHER = "other"


@dataclass
class FollowUpQuery:
    """A follow-up query from a user"""
    original_comment: str  # The review comment being replied to
    query_text: str  # The user's query
    query_type: QueryType
    mentioned_symbols: List[str]  # Functions/classes mentioned
    file_path: str
    line_number: int


@dataclass
class FollowUpResponse:
    """Response to a follow-up query"""
    answer: str
    code_example: Optional[str] = None
    related_docs: List[str] = None
    confidence: float = 1.0


class SemanticResponder:
    """Respond to @semantic follow-up queries"""
    
    TRIGGER_PATTERN = r'@semantic\b'
    
    def __init__(self, ingestor):
        self.ingestor = ingestor
        self.graph = ingestor.graph if ingestor else None
    
    def is_follow_up(self, comment_text: str) -> bool:
        """Check if a comment is a follow-up to @semantic"""
        return bool(re.search(self.TRIGGER_PATTERN, comment_text, re.IGNORECASE))
    
    def parse_query(self, comment_text: str, file_path: str = "", line_number: int = 0) -> FollowUpQuery:
        """Parse a follow-up comment into a structured query"""
        # Remove the @semantic trigger
        query_text = re.sub(self.TRIGGER_PATTERN, '', comment_text, flags=re.IGNORECASE).strip()
        
        # Determine query type
        query_type = self._classify_query(query_text)
        
        # Extract mentioned symbols (function/class names)
        symbols = self._extract_symbols(query_text)
        
        return FollowUpQuery(
            original_comment="",  # Set by caller
            query_text=query_text,
            query_type=query_type,
            mentioned_symbols=symbols,
            file_path=file_path,
            line_number=line_number
        )
    
    def _classify_query(self, text: str) -> QueryType:
        """Classify the type of query"""
        text_lower = text.lower()
        
        if any(w in text_lower for w in ['why', 'risk', 'danger', 'bad', 'problem']):
            return QueryType.WHY
        elif any(w in text_lower for w in ['how', 'fix', 'solve', 'correct', 'do']):
            return QueryType.HOW
        elif any(w in text_lower for w in ['what', 'mean', 'is this']):
            return QueryType.WHAT
        elif any(w in text_lower for w in ['impact', 'affect', 'break', 'change']):
            return QueryType.IMPACT
        elif any(w in text_lower for w in ['alternative', 'instead', 'other way', 'better']):
            return QueryType.ALTERNATIVE
        elif any(w in text_lower for w in ['explain', 'more', 'detail', 'elaborate']):
            return QueryType.EXPLAIN
        else:
            return QueryType.OTHER
    
    def _extract_symbols(self, text: str) -> List[str]:
        """Extract function/class names from text"""
        # Look for CamelCase or snake_case identifiers
        patterns = [
            r'\b[A-Z][a-zA-Z0-9_]*\b',  # CamelCase classes
            r'\b[a-z_][a-z0-9_]*\b',  # snake_case functions/vars
        ]
        
        symbols = []
        for pattern in patterns:
            matches = re.findall(pattern, text)
            # Filter out common words
            common = {'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 'her', 'was', 'one', 'our', 'out', 'day', 'get', 'has', 'him', 'his', 'how', 'its', 'may', 'new', 'now', 'old', 'see', 'two', 'who', 'boy', 'did', 'she', 'use', 'her', 'way', 'many', 'oil', 'sit', 'set', 'run', 'eat', 'far', 'sea', 'eye', 'ago', 'off', 'too', 'any', 'say', 'man', 'try', 'ask', 'end', 'why', 'let', 'put', 'say', 'she', 'try', 'way', 'own', 'say', 'too', 'old', 'tell', 'very', 'when', 'come', 'could', 'would', 'there', 'their', 'said', 'have', 'each', 'which', 'will', 'about', 'could', 'other', 'after', 'first', 'never', 'these', 'think', 'where', 'being', 'every', 'great', 'might', 'shall', 'still', 'those', 'while', 'this', 'that', 'with', 'have', 'from', 'they', 'know', 'want', 'been', 'good', 'much', 'some', 'time', 'very', 'what', 'would', 'make', 'like', 'into', 'over', 'think', 'also', 'back', 'after', 'use', 'two', 'how', 'our', 'work', 'first', 'well', 'way', 'even', 'new', 'want', 'because', 'any', 'these', 'give', 'day', 'most', 'us'}
            symbols.extend([m for m in matches if m not in common and len(m) > 1])
        
        return list(set(symbols))
    
    def respond(self, query: FollowUpQuery, repo_context: dict = None) -> FollowUpResponse:
        """
        Generate a response to a follow-up query.
        
        Uses the query type and repository context to provide intelligent answers.
        """
        handlers = {
            QueryType.WHY: self._handle_why,
            QueryType.HOW: self._handle_how,
            QueryType.WHAT: self._handle_what,
            QueryType.IMPACT: self._handle_impact,
            QueryType.ALTERNATIVE: self._handle_alternative,
            QueryType.EXPLAIN: self._handle_explain,
            QueryType.OTHER: self._handle_other,
        }
        
        handler = handlers.get(query.query_type, self._handle_other)
        return handler(query, repo_context)
    
    def _handle_why(self, query: FollowUpQuery, context: dict) -> FollowUpResponse:
        """Handle 'why is this an issue?' queries using LLM"""
        try:
            from src.llm_client import get_llm
            llm = get_llm()
            
            # Extract code from original comment if present
            code_match = re.search(r'```python\s*\n(.*?)\n```', query.original_comment, re.DOTALL)
            code = code_match.group(1) if code_match else query.original_comment
            
            # Get issue type from comment
            issue_type = self._extract_issue_type(query.original_comment)
            
            explanation = llm.explain_code_issue(
                code_snippet=code,
                issue_type=issue_type,
                severity="error" if "error" in query.original_comment.lower() else "warning"
            )
            
            return FollowUpResponse(
                answer=explanation,
                confidence=0.9
            )
            
        except Exception as e:
            # Fallback to hardcoded response
            return self._fallback_why_response(query)
    
    def _fallback_why_response(self, query: FollowUpQuery) -> FollowUpResponse:
        """Fallback when LLM fails"""
        if "duplicate" in query.original_comment.lower():
            return FollowUpResponse(
                answer="This is risky because duplicate sort keys have **no effect**.",
                code_example="items.sort(key=lambda x: (x.y, x.x))  # ✅ Use different keys",
                confidence=0.8
            )
        return FollowUpResponse(
            answer="This pattern can lead to bugs or maintenance issues.",
            confidence=0.6
        )
    
    def _extract_issue_type(self, comment: str) -> str:
        """Extract issue type from comment"""
        comment_lower = comment.lower()
        if "duplicate" in comment_lower:
            return "duplicate_key"
        elif "bare except" in comment_lower:
            return "bare_except"
        elif "mutable default" in comment_lower:
            return "mutable_default"
        elif "unused import" in comment_lower:
            return "unused_import"
        else:
            return "general"
    
    def _handle_how(self, query: FollowUpQuery, context: dict) -> FollowUpResponse:
        """Handle 'how do I fix this?' queries using LLM"""
        try:
            from src.llm_client import get_llm
            llm = get_llm()
            
            # Extract code from original comment
            code_match = re.search(r'```python\s*\n(.*?)\n```', query.original_comment, re.DOTALL)
            code = code_match.group(1) if code_match else query.original_comment
            
            issue_type = self._extract_issue_type(query.original_comment)
            
            fix = llm.suggest_fix(
                code_snippet=code,
                issue_type=issue_type
            )
            
            return FollowUpResponse(
                answer="Here's the suggested fix:",
                code_example=fix,
                confidence=0.9
            )
            
        except Exception as e:
            # Fallback
            return FollowUpResponse(
                answer="I'd need to see the specific code to give you an exact fix.",
                confidence=0.5
            )
    
    def _handle_what(self, query: FollowUpQuery, context: dict) -> FollowUpResponse:
        """Handle 'what does this mean?' queries"""
        if "duplicate" in query.original_comment.lower():
            return FollowUpResponse(
                answer="A 'duplicate sort key' means you're using the same value twice in a sort tuple. "
                       "Python ignores the second occurrence, so `(x.y, x.y)` is the same as `(x.y,)`. "
                       "This is usually a typo where you meant to use two different attributes.",
                confidence=0.9
            )
        
        return FollowUpResponse(
            answer="This is an automated code review comment highlighting a potential issue. "
                   "I'm detecting patterns that historically correlate with bugs or code smells.",
            confidence=0.7
        )
    
    def _handle_impact(self, query: FollowUpQuery, context: dict) -> FollowUpResponse:
        """Handle 'what's the impact?' queries using LLM"""
        try:
            from src.llm_client import get_llm
            llm = get_llm()
            
            # Get related files from graph
            related_files = []
            if self.graph and query.mentioned_symbols:
                for symbol in query.mentioned_symbols:
                    for node in self.graph.nodes():
                        if symbol in node:
                            for pred in self.graph.predecessors(node):
                                if pred.startswith("file:"):
                                    related_files.append(pred.replace("file:", ""))
            
            # Get code context
            code_match = re.search(r'```python\s*\n(.*?)\n```', query.original_comment, re.DOTALL)
            code = code_match.group(1) if code_match else ""
            
            symbol = query.mentioned_symbols[0] if query.mentioned_symbols else "this function"
            
            impact = llm.analyze_impact(
                changed_code=code,
                symbol_name=symbol,
                dependent_files=related_files
            )
            
            return FollowUpResponse(
                answer=impact,
                related_docs=related_files,
                confidence=0.85
            )
            
        except Exception as e:
            # Fallback to basic response
            return FollowUpResponse(
                answer="The impact depends on how this code is used throughout the codebase.",
                confidence=0.5
            )
    
    def _handle_alternative(self, query: FollowUpQuery, context: dict) -> FollowUpResponse:
        """Handle 'are there alternatives?' queries"""
        return FollowUpResponse(
            answer="Alternatives depend on your specific use case. Common alternatives include:\n"
                   "1. Refactoring into smaller functions\n"
                   "2. Using existing library functions\n"
                   "3. Different design patterns (strategy, factory, etc.)\n\n"
                   "Would you like me to suggest a specific alternative based on your codebase patterns?",
            confidence=0.7
        )
    
    def _handle_explain(self, query: FollowUpQuery, context: dict) -> FollowUpResponse:
        """Handle 'explain more' queries"""
        return FollowUpResponse(
            answer=f"Original issue: {query.original_comment}\n\n"
                   f"This is part of an automated code review. The bot detected this pattern by analyzing "
                   f"{len(self.graph.nodes()) if self.graph else 'many'} symbols in your codebase "
                   f"and comparing against known bug patterns.\n\n"
                   f"Your follow-up query: '{query.query_text}'\n\n"
                   f"Is there a specific aspect you'd like me to elaborate on?",
            confidence=0.8
        )
    
    def _handle_other(self, query: FollowUpQuery, context: dict) -> FollowUpResponse:
        """Handle other/unclear queries using LLM"""
        try:
            from src.llm_client import get_llm
            llm = get_llm()
            
            # Get code context
            code_match = re.search(r'```python\s*\n(.*?)\n```', query.original_comment, re.DOTALL)
            code = code_match.group(1) if code_match else ""
            
            answer = llm.answer_followup(
                query=query.query_text,
                original_comment=query.original_comment,
                code_snippet=code
            )
            
            return FollowUpResponse(
                answer=answer,
                confidence=0.85
            )
            
        except Exception as e:
            # Fallback
            return FollowUpResponse(
                answer=f"I see you mentioned @semantic. I'm here to help!\n\n"
                       f"You asked: '{query.query_text}'\n\n"
                       f"Try asking:\n"
                       f"- '@semantic why is this risky?'\n"
                       f"- '@semantic how do I fix this?'\n"
                       f"- '@semantic what does this mean?'",
                confidence=0.7
            )
    
    def format_response(self, response: FollowUpResponse) -> str:
        """Format a response for posting to GitHub"""
        lines = [response.answer]
        
        if response.code_example:
            lines.append("")
            lines.append("```python")
            lines.append(response.code_example)
            lines.append("```")
        
        if response.related_docs:
            lines.append("")
            lines.append("Related files:")
            for doc in response.related_docs[:5]:
                lines.append(f"- {doc}")
        
        lines.append("")
        lines.append("---")
        lines.append("*Reply with @semantic for follow-up questions*")
        
        return "\n".join(lines)


class GitHubFollowUpHandler:
    """Handle @semantic follow-ups on GitHub PRs"""
    
    def __init__(self, client, responder: SemanticResponder):
        self.client = client
        self.responder = responder
    
    def process_pr_comments(self, owner: str, repo: str, pr_number: int):
        """
        Scan PR comments for @semantic mentions and respond.
        
        This would be called by a webhook or polling job.
        """
        # Get all PR comments
        comments = self._get_pr_comments(owner, repo, pr_number)
        
        for comment in comments:
            if self.responder.is_follow_up(comment['body']):
                # Check if we haven't already replied
                if not self._has_replied(comment['id']):
                    # Generate response
                    query = self.responder.parse_query(
                        comment['body'],
                        comment.get('path', ''),
                        comment.get('line', 0)
                    )
                    
                    # Get original comment context
                    query.original_comment = self._get_original_comment(comment)
                    
                    # Generate response
                    response = self.responder.respond(query)
                    
                    # Post reply
                    reply_text = self.responder.format_response(response)
                    self._post_reply(owner, repo, pr_number, comment, reply_text)
    
    def _get_pr_comments(self, owner: str, repo: str, pr_number: int) -> list:
        """Get all comments on a PR"""
        endpoint = f"/repos/{owner}/{repo}/pulls/{pr_number}/comments"
        return self.client._get(endpoint)
    
    def _has_replied(self, comment_id: str) -> bool:
        """Check if we've already replied to this comment"""
        # In real implementation, would track replied comments
        return False
    
    def _get_original_comment(self, reply_comment: dict) -> str:
        """Get the original review comment being replied to"""
        # In real implementation, would look up parent comment
        return reply_comment.get('in_reply_to_id', '')
    
    def _post_reply(self, owner: str, repo: str, pr_number: int, 
                    parent_comment: dict, reply_text: str):
        """Post a reply to a comment"""
        endpoint = f"/repos/{owner}/{repo}/pulls/{pr_number}/comments"
        
        payload = {
            "body": reply_text,
            "in_reply_to": parent_comment['id']
        }
        
        url = f"{self.client.BASE_URL}{endpoint}"
        response = self.client.session.post(url, json=payload, timeout=30)
        response.raise_for_status()
        
        return response.json()


# CLI command for testing
if __name__ == "__main__":
    # Test the responder
    responder = SemanticResponder(None)
    
    test_queries = [
        "@semantic why is this risky?",
        "@semantic how do I fix this?",
        "@semantic what does this mean?",
        "@semantic explain more",
    ]
    
    for query_text in test_queries:
        print(f"\nQuery: {query_text}")
        print("-" * 50)
        
        query = responder.parse_query(query_text)
        query.original_comment = "Found duplicate sort key in line 42"
        
        response = responder.respond(query)
        print(responder.format_response(response))
