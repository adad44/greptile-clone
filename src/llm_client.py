"""
LLM integration for Semantic Engine using Kimi.

Provides intelligent, contextual responses powered by Kimi K2.5.
"""

import os
import json
from typing import Optional, List
from dataclasses import dataclass
from pathlib import Path

import requests


@dataclass
class LLMResponse:
    """Response from LLM"""
    text: str
    usage: dict
    model: str


class KimiClient:
    """Client for Kimi LLM API"""
    
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):
        # Try to get from config
        config = self._get_config()
        
        self.api_key = api_key or os.environ.get("KIMI_API_KEY") or config.get("api_key")
        self.base_url = base_url or config.get("base_url", "https://api.moonshot.ai/v1")
        self.model = "kimi-k2.5"  # Standard model name
        
        if not self.api_key:
            raise ValueError("Kimi API key required. Set KIMI_API_KEY env var or configure in clawdbot.")
    
    def _get_config(self) -> dict:
        """Get config from clawdbot"""
        try:
            import json
            config_path = Path.home() / ".clawdbot" / "clawdbot.json"
            if config_path.exists():
                with open(config_path) as f:
                    config = json.load(f)
                providers = config.get("models", {}).get("providers", {})
                moonshot = providers.get("moonshot", {})
                return {
                    "api_key": moonshot.get("apiKey"),
                    "base_url": moonshot.get("baseUrl", "https://api.moonshot.ai/v1")
                }
        except Exception as e:
            print(f"Config error: {e}")
        return {}
    
    def _get_key_from_config(self) -> Optional[str]:
        """Try to get key from clawdbot config"""
        try:
            import json
            config_path = Path.home() / ".clawdbot" / "clawdbot.json"
            if config_path.exists():
                with open(config_path) as f:
                    config = json.load(f)
                # Look for moonshot provider
                providers = config.get("models", {}).get("providers", {})
                moonshot = providers.get("moonshot", {})
                return moonshot.get("apiKey")
        except:
            pass
        return None
    
    def chat(self, 
             messages: List[dict], 
             temperature: float = 0.3,
             max_tokens: int = 2000) -> LLMResponse:
        """
        Send chat completion request to Kimi.
        
        Args:
            messages: List of {"role": "system"/"user"/"assistant", "content": "..."}
            temperature: 0-1, lower = more deterministic
            max_tokens: Max response length
        
        Returns:
            LLMResponse with generated text
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 1,  # Must be 1 for kimi-k2.5
            "max_tokens": max_tokens,
            "stream": False
        }
        
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=60
        )
        response.raise_for_status()
        
        data = response.json()
        
        return LLMResponse(
            text=data["choices"][0]["message"]["content"],
            usage=data.get("usage", {}),
            model=data.get("model", self.model)
        )
    
    def complete(self, prompt: str, **kwargs) -> str:
        """Simple completion wrapper"""
        messages = [{"role": "user", "content": prompt}]
        response = self.chat(messages, **kwargs)
        return response.text


class SemanticLLM:
    """LLM-powered features for Semantic Engine"""
    
    def __init__(self, client: Optional[KimiClient] = None):
        self.client = client or KimiClient()
    
    def explain_code_issue(self, 
                          code_snippet: str, 
                          issue_type: str,
                          severity: str) -> str:
        """
        Generate AI explanation of why code is problematic.
        
        Args:
            code_snippet: The problematic code
            issue_type: Type of issue (duplicate_key, bare_except, etc.)
            severity: error, warning, info
        
        Returns:
            Natural language explanation
        """
        system_prompt = """You are an expert code reviewer explaining why code is problematic.
Be concise but thorough. Explain:
1. Why this is an issue (the risk/problem)
2. What the developer probably meant to do
3. The correct approach

Use markdown formatting. Include code examples showing wrong vs right."""
        
        user_prompt = f"""Explain this {severity} issue in the code:

Issue type: {issue_type}

Code:
```python
{code_snippet}
```

Provide a clear explanation suitable for a junior developer."""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        response = self.client.chat(messages, temperature=0.3)
        return response.text
    
    def suggest_fix(self, 
                   code_snippet: str, 
                   issue_type: str,
                   context: Optional[str] = None) -> str:
        """
        Generate AI-suggested fix for code issue.
        
        Args:
            code_snippet: The problematic code
            issue_type: Type of issue
            context: Optional surrounding code context
        
        Returns:
            Suggested corrected code
        """
        system_prompt = """You are an expert Python developer providing code fixes.
Provide only the corrected code, minimal changes needed.
Include brief comments explaining key changes."""
        
        context_str = f"\nSurrounding context:\n```python\n{context}\n```" if context else ""
        
        user_prompt = f"""Fix this code issue:

Issue type: {issue_type}

Problematic code:
```python
{code_snippet}
```
{context_str}

Provide the corrected version."""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        response = self.client.chat(messages, temperature=0.2)
        return response.text
    
    def generate_pr_summary(self, 
                           pr_title: str,
                           pr_description: Optional[str],
                           files_changed: List[dict],
                           total_changes: dict) -> str:
        """
        Generate AI-powered PR summary.
        
        Args:
            pr_title: PR title
            pr_description: PR body
            files_changed: List of changed files with stats
            total_changes: {additions, deletions, files}
        
        Returns:
            Markdown summary
        """
        system_prompt = """You are summarizing a Pull Request for a code review.
Provide a concise but informative summary covering:
1. What changed (high-level)
2. Key areas of focus
3. Potential risks or concerns
4. Suggestions for reviewers

Use markdown formatting with bullet points."""
        
        files_summary = "\n".join([
            f"- {f['filename']} (+{f.get('additions', 0)}/-{f.get('deletions', 0)})"
            for f in files_changed[:10]
        ])
        
        user_prompt = f"""Summarize this Pull Request:

Title: {pr_title}

Description:
{pr_description or "(No description provided)"}

Stats:
- {total_changes.get('files', 0)} files changed
- +{total_changes.get('additions', 0)} additions
- -{total_changes.get('deletions', 0)} deletions

Files:
{files_summary}

Provide a helpful summary for reviewers."""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        response = self.client.chat(messages, temperature=0.4, max_tokens=1500)
        return response.text
    
    def answer_followup(self,
                       query: str,
                       original_comment: str,
                       code_snippet: Optional[str],
                       repo_context: Optional[str] = None) -> str:
        """
        Answer follow-up question about a review comment.
        
        Args:
            query: User's question
            original_comment: The review comment being asked about
            code_snippet: Relevant code
            repo_context: Optional repo-wide context
        
        Returns:
            Helpful answer
        """
        system_prompt = """You are a helpful code review assistant.
Answer the user's question about a code review comment.
Be conversational but technical. Provide code examples when helpful."""
        
        code_context = f"\nRelevant code:\n```python\n{code_snippet}\n```" if code_snippet else ""
        repo_ctx = f"\nRepository context:\n{repo_context}" if repo_context else ""
        
        user_prompt = f"""Original review comment:
{original_comment}

{code_context}
{repo_ctx}

User's question:
{query}

Please provide a helpful answer."""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        response = self.client.chat(messages, temperature=0.5)
        return response.text
    
    def analyze_impact(self,
                      changed_code: str,
                      symbol_name: str,
                      dependent_files: List[str]) -> str:
        """
        Analyze impact of a code change.
        
        Args:
            changed_code: The code that changed
            symbol_name: Function/class name that changed
            dependent_files: Files that depend on this symbol
        
        Returns:
            Impact analysis
        """
        system_prompt = """You are analyzing the impact of a code change.
Explain what could break and what to test. Be specific about risks."""
        
        files_list = "\n".join([f"- {f}" for f in dependent_files[:5]])
        
        user_prompt = f"""Analyzing impact of change to `{symbol_name}`:

Changed code:
```python
{changed_code}
```

Files that depend on this:
{files_list}

What are the risks? What should be tested?"""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        response = self.client.chat(messages, temperature=0.3)
        return response.text


# Singleton for reuse
_llm_instance: Optional[SemanticLLM] = None


def get_llm() -> SemanticLLM:
    """Get or create LLM instance"""
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = SemanticLLM()
    return _llm_instance


# Test if run directly
if __name__ == "__main__":
    # Test with a simple example
    llm = get_llm()
    
    test_code = """items.sort(key=lambda x: (x.y, x.y))"""
    
    print("Testing explain_code_issue:")
    print("=" * 60)
    explanation = llm.explain_code_issue(test_code, "duplicate_key", "error")
    print(explanation)
    print("=" * 60)
    
    print("\nTesting suggest_fix:")
    print("=" * 60)
    fix = llm.suggest_fix(test_code, "duplicate_key")
    print(fix)
    print("=" * 60)
