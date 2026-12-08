"""Application entrypoint for LLM Search (REST + Streamable HTTP MCP or stdio MCP)."""

import argparse

import uvicorn
from src.mcp_server.stdio import main_stdio


def main() -> None:
    """Run either the FastAPI REST/MCP HTTP server or the local stdio MCP server."""
    parser = argparse.ArgumentParser(description="LLM Search service entrypoint")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for HTTP server")
    parser.add_argument("--port", type=int, default=8000, help="Bind port for HTTP server")
    parser.add_argument(
        "--mcp-stdio",
        action="store_true",
        help="Run local MCP stdio server instead of HTTP server",
    )
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="In --mcp-stdio mode, run without REST proxy (cache disabled)",
    )
    args = parser.parse_args()

    if args.mcp_stdio:
        main_stdio(standalone=args.standalone)
        return

    uvicorn.run(
        "src.api.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        workers=1,
    )


if __name__ == "__main__":
    main()
