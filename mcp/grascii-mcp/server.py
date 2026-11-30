"""Launcher for the Grascii MCP server (component 12) from a repo checkout.

The server itself lives in backend/ghostwriter/mcp_server.py so it can also be
started as `python -m ghostwriter.mcp_server` once the backend is installed
(that is how the gregg-shorthand power starts it).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from ghostwriter.mcp_server import main  # noqa: E402

if __name__ == "__main__":
    main()
