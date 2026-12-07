import argparse
import asyncio
from itertools import cycle

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response


VIDEO_PATH = "/v1/videos/sync"


async def serve(backends: list[str], port: int) -> None:
    """轮询 Wan server，并转发同步视频请求。"""
    app = FastAPI()
    replicas = cycle(backend.rstrip("/") for backend in backends)

    async with httpx.AsyncClient(timeout=httpx.Timeout(660.0, connect=5.0)) as client:

        @app.post(VIDEO_PATH)
        async def forward_video(request: Request) -> Response:
            backend = next(replicas)
            response = await client.post(
                backend + VIDEO_PATH,
                content=await request.body(),
                headers={"content-type": request.headers["content-type"]},
            )
            headers = {
                name: value
                for name, value in response.headers.items()
                if name == "content-type" or name.startswith("x-")
            }
            headers["x-upstream"] = backend
            return Response(response.content, status_code=response.status_code, headers=headers)

        await uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port)).serve()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wan2.2 round-robin video router")
    parser.add_argument("--port", type=int, default=18090)
    parser.add_argument("backends", nargs="+", help="Wan server base URLs")
    args = parser.parse_args()
    asyncio.run(serve(args.backends, args.port))
