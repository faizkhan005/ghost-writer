"""Component 12 - Grascii MCP server (stdio). Run: python -m ghostwriter.mcp_server

Lets Kiro's agent look up real Gregg shorthand forms while it writes our lookup
code and tests: "which words share this outline?", "how is 'write' spelled?".
It wraps the same CandidateLookup the app uses, so the agent sees exactly
what the pipeline sees.

Started by Kiro from .kiro/settings/mcp.json, or by the gregg-shorthand power.
Needs: pip install -e "backend[mcp]"         (grascii + mcp)
"""
from __future__ import annotations

from functools import lru_cache

try:  # MCP Python SDK 2.x renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # SDK 1.x
    from mcp.server.fastmcp import FastMCP as _Server

from .lookup import CandidateLookup, normalize_word
from .models import ReaderGuess

mcp = _Server("grascii")


@lru_cache(maxsize=1)
def _lookup() -> CandidateLookup:
    return CandidateLookup(uncertainty=1, max_candidates=10)


@mcp.tool()
def search_grascii(grascii: str, uncertainty: int = 1, limit: int = 25) -> list[dict]:
    """English words whose 1916 Gregg outline matches a Grascii spelling.

    uncertainty 0 = exact strokes, 1 = similar strokes, 2 = loosely similar.
    Example: search_grascii("RAT") -> Rate, Writ, Ride, Late, ...
    """
    hits = _lookup().search(grascii, max(0, min(2, uncertainty)))
    return [{"grascii": g, "english": t} for g, t in hits[:limit]]


@mcp.tool()
def reverse_lookup(word: str, limit: int = 10) -> list[dict]:
    """Grascii spellings of an English word or phrase in the 1916 dictionary
    (the word itself, then phrases that start with it)."""
    lk = _lookup()
    out = []
    for g in lk.reverse(word)[: limit * 3]:
        for _, t in lk.search(g, 0):
            if normalize_word(t).startswith(normalize_word(word)):
                out.append({"grascii": g, "english": t})
                break
        if len(out) >= limit:
            break
    return out


@mcp.tool()
def words_sharing_outline(word: str) -> dict:
    """FR-4: all dictionary words written with the same outline as ``word``.
    These are exactly the words only sentence context can tell apart."""
    lk = _lookup()
    for g in lk.reverse(word):
        same = [t for _, t in lk.search(g, 0)]
        if any(normalize_word(t) == normalize_word(word) for t in same):
            return {"word": word, "grascii": g, "shares_outline_with": same}
    return {"word": word, "grascii": None, "shares_outline_with": [],
            "note": "not in the 1916 dictionary as a single entry"}


@mcp.tool()
def candidates_for(guesses: list[dict]) -> list[dict]:
    """Run the app's candidate lookup (component 5) on reader guesses.

    guesses: [{"grascii": "RAT", "prob": 0.6}, {"grascii": "RI", "prob": 0.4}]
    Returns the ranked candidates with base_score, exactly as the decoder gets them.
    """
    parsed = [ReaderGuess(grascii=g["grascii"], prob=float(g["prob"])) for g in guesses]
    return [c.model_dump() for c in _lookup().candidates(parsed)]


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
