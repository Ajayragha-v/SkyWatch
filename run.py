"""Run the SkyWatch FastAPI backend server."""

from __future__ import annotations

import argparse
import uvicorn

from backend.config.settings import settings


def main() -> None:
    parser = argparse.ArgumentParser(description="SkyWatch FastAPI Backend")
    parser.add_argument("--host", type=str, default=settings.HOST)
    parser.add_argument("--port", type=int, default=settings.PORT)
    parser.add_argument("--reload", action="store_true", default=settings.DEBUG)
    args = parser.parse_args()
    uvicorn.run("backend.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
