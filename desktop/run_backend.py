import argparse
import asyncio
import base64
import json
import os
import struct
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit


async def serve(app, incoming, outgoing) -> None:
    write_lock = asyncio.Lock()
    tasks = set()

    async def reply(request_id, status, headers, body=b""):
        metadata = json.dumps({
            "id": request_id, "status": status, "headers": headers, "length": len(body),
        }).encode("utf-8")

        def write():
            outgoing.write(struct.pack("<I", len(metadata)))
            outgoing.write(metadata)
            outgoing.write(body)
            outgoing.flush()

        async with write_lock:
            await asyncio.to_thread(write)

    async def dispatch(request):
        request_id = request["id"]
        sent = False
        try:
            target = urlsplit(request["path"])
            if target.netloc or target.scheme or not target.path.startswith("/api/v1/"):
                await reply(request_id, 404, "")
                return
            headers = [(key.lower().encode("ascii"), value.encode("latin-1"))
                       for key, value in request["headers"].items()]
            scope = {
                "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
                "method": request["method"], "scheme": "https", "path": unquote(target.path),
                "raw_path": target.path.encode("ascii"), "query_string": target.query.encode("ascii"),
                "root_path": "", "headers": headers, "server": ("phosca.invalid", 443), "client": None,
            }
            body = base64.b64decode(request["body"], validate=True)
            received = False
            status, response_headers = 500, ""
            output = bytearray()

            async def receive():
                nonlocal received
                if not received:
                    received = True
                    return {"type": "http.request", "body": body, "more_body": False}
                await asyncio.Future()

            async def send(message):
                nonlocal status, response_headers, sent
                if message["type"] == "http.response.start":
                    status = message["status"]
                    response_headers = "\r\n".join(
                        f"{key.decode('latin-1')}: {value.decode('latin-1')}" for key, value in message["headers"]
                    )
                elif message["type"] == "http.response.body":
                    output.extend(message.get("body", b""))
                    if not message.get("more_body", False):
                        await reply(request_id, status, response_headers, output)
                        sent = True
                        output.clear()

            await app(scope, receive, send)
        except Exception:
            import traceback
            traceback.print_exc()
            if not sent:
                await reply(request_id, 500, "")

    async with app.router.lifespan_context(app):
        await reply(0, 200, "")
        while line := await asyncio.to_thread(incoming.readline):
            task = asyncio.create_task(dispatch(json.loads(line)))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        await asyncio.gather(*tasks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    # Keep application and native-library logs out of the binary response pipe.
    outgoing = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    root = Path(__file__).resolve().parents[1]
    data = args.data.resolve()
    data.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "backend"))
    os.chdir(data)
    models = root / "models"
    os.environ.update(
        DATABASE_URL=f"sqlite+aiosqlite:///{(data / 'production.db').as_posix()}",
        REDIS_URL="memory://", STORAGE_PATH=str(data / "storage"),
        AUTH_REQUIRED="false", CELERY_TASK_ALWAYS_EAGER="true", AUTO_ANALYZE_UPLOADS="false",
        ENABLE_LLM_FALLBACK="false", ENABLE_PADDLE_OCR="false",
        ENABLE_DEEP_ENHANCEMENT="false", ENABLE_PREMIUM_ENHANCEMENT="false",
        YOLO_MODEL_PATH=str(models / "yolov8-seg-album.onnx"),
        MODEL_MANIFEST_PATH=str(models / "manifest.json"),
        AUTO_MODEL_DIR=str(data / "model-releases"),
        SEGMENTATION_CALIBRATION_PATH=str(models / "segmentation-calibration.json"),
        CROP_VALIDATION_REPORT_PATH=str(models / "crop-validation.json"),
        PHOTO_ORIENTATION_MODEL_PATH=str(models / "photo-orientation.onnx"),
    )

    from alembic import command
    from alembic.config import Config

    migration = Config(str(root / "alembic.ini"))
    migration.set_main_option("script_location", str(root / "alembic"))
    command.upgrade(migration, "head")

    from app.desktop import create_desktop_app

    with outgoing:
        asyncio.run(serve(create_desktop_app(), sys.stdin.buffer, outgoing))


if __name__ == "__main__":
    main()
