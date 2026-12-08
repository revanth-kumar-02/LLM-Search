"""Application entrypoint for LLM Search."""

import argparse

import uvicorn


def main() -> None:
    """Run the FastAPI REST server with a single worker."""
    parser = argparse.ArgumentParser(description="LLM Search service entrypoint")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    args = parser.parse_args()

    uvicorn.run(
        "src.api.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        workers=1,
    )


if __name__ == "__main__":
    main()
