"""Thin wrapper so the rest of the project doesn't care which LLM answers."""
import requests


def generate(system, user, provider="anthropic", model=None, max_tokens=700):
    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY from the environment
        msg = client.messages.create(
            model=model or "claude-haiku-5-5", max_tokens=max_tokens, temperature=0,
            system=system, messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if b.type == "text")
    if provider == "ollama":
        r = requests.post("http://localhost:11434/api/chat", timeout=900, json={
            "model": model or "llama3.1:8b", "stream": False, "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 400},   # default 4096 is tight with 5+ passages
            
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        })
        r.raise_for_status()
        return r.json()["message"]["content"]
    raise ValueError(f"unknown provider {provider}")
