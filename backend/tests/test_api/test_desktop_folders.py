import json
import struct
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from uuid import UUID, uuid4
from zipfile import ZipFile

from httpx import ASGITransport, AsyncClient
from PIL import Image


async def test_desktop_pipe_returns_binary_assets_and_response_headers():
    from fastapi import FastAPI, Request, Response

    from desktop.run_backend import serve

    app = FastAPI()

    @app.get("/api/v1/preview")
    async def preview(request: Request):
        assert request.query_params["thumbnail"] == "true"
        assert request.headers["range"] == "bytes=0-2"
        return Response(b"\xff\xd8\xff", status_code=206, media_type="image/jpeg")

    request = {"id": 1, "method": "GET", "path": "/api/v1/preview?thumbnail=true",
               "headers": {"Range": "bytes=0-2"}, "body": ""}
    output = BytesIO()
    await serve(app, BytesIO(json.dumps(request).encode() + b"\n"), output)
    output.seek(0)

    def read_header():
        length, = struct.unpack("<I", output.read(4))
        return json.loads(output.read(length))

    assert read_header()["id"] == 0
    result = read_header()
    assert result["id"] == 1 and result["status"] == 206
    assert "content-type: image/jpeg" in result["headers"]
    assert output.read(result["length"]) == b"\xff\xd8\xff"


def jpeg(color: str) -> bytes:
    with BytesIO() as buffer:
        Image.new("RGB", (70, 120), color).save(buffer, format="JPEG")
        return buffer.getvalue()


async def test_desktop_folder_settings_and_direct_export(client, tmp_path):
    from app.database import get_session_factory
    from app.desktop import create_desktop_app
    from app.models import ExtractedPhoto, Page, PageStatus, PhotoStatus
    from app.services.desktop_folders import scan_files

    incoming, destination = tmp_path / "incoming", tmp_path / "delivery"
    incoming.mkdir()
    destination.mkdir()
    saved = {"input_directory": str(incoming), "output_directory": None, "auto_scan": False}

    desktop = create_desktop_app()
    async with AsyncClient(transport=ASGITransport(app=desktop), base_url="https://phosca.invalid") as local:
        new_order = {"name": "Pilot", "order_number": "247", **saved}
        invalid = await local.post("/api/v1/desktop/orders", json={**new_order, "input_directory": str(incoming / "missing")})
        assert invalid.status_code == 422
        created = await local.post("/api/v1/desktop/orders", json=new_order)
        assert created.status_code == 201
        order_id = created.json()["id"]
        url = f"/api/v1/desktop/orders/{order_id}"
        assert (await local.get(f"{url}/folders")).json() == {**saved, "warning": ""}

        original = jpeg("green")
        (incoming / "scan.jpg").write_bytes(original)
        uploaded = await client.post(f"/api/v1/albums/{order_id}/pages/upload?analyze=false",
                                     files={"files": ("scan.jpg", original, "image/jpeg")})
        page_id = UUID(uploaded.json()["pages"][0]["page_id"])
        assert (await local.post(f"{url}/export")).status_code == 409
        crop = jpeg("blue")
        async with get_session_factory()() as db:
            page = await db.get(Page, page_id)
            page.status = PageStatus.completed
            path = Path(page.storage_path).with_name("result.jpg")
            path.write_bytes(crop)
            db.add(ExtractedPhoto(page_id=page.id, album_id=page.album_id, storage_path=str(path),
                                  bounding_box={}, status=PhotoStatus.completed))
            await db.commit()

        first = await local.post(f"{url}/export")
        assert first.json() == {"folder": str(incoming), "written": 1, "existing": 0}
        exported = incoming / "0247_p001_01.jpg"
        assert exported.read_bytes() == crop
        assert (incoming / "scan.jpg").read_bytes() == original
        assert (await local.post(f"{url}/export")).json()["existing"] == 1
        changed = {**saved, "output_directory": str(destination), "auto_scan": True}
        assert (await local.put(f"{url}/folders", json=changed)).status_code == 200
        assert (await local.get(f"{url}/folders")).json() == {**changed, "warning": ""}
        assert (await local.post(f"{url}/export")).json()["folder"] == str(destination)
        collision = destination / exported.name
        collision.write_bytes(original)
        assert (await local.post(f"{url}/export")).status_code == 409
        assert collision.read_bytes() == original

        async with get_session_factory()() as db:
            page = await db.get(Page, page_id)
            page.original_filename = "scan.WEBP"
            await db.commit()

        for choice, suffix, encoder in [("original", "WEBP", "WEBP"), ("png", "png", "PNG"), ("tiff", "tiff", "TIFF")]:
            result = await local.post(f"{url}/export", params={"format": choice})
            assert result.status_code == 200, result.text
            export = destination / f"0247_p001_01.{suffix}"
            with Image.open(export) as image:
                assert image.format == encoder and image.size == (70, 120)
            assert (await local.post(f"{url}/export", params={"format": choice})).json()["existing"] == 1
            archive = await client.get(f"/api/v1/library/{order_id}/export", params={"format": choice})
            with ZipFile(BytesIO(archive.content)) as saved:
                assert saved.namelist() == [export.name]
                assert saved.read(export.name) == export.read_bytes()

        assert set(scan_files(incoming)) == {incoming / "scan.jpg"}
        assert scan_files(destination) == {}


async def test_export_scopes_work_while_other_pages_are_pending(client, tmp_path):
    from app.database import get_session_factory
    from app.desktop import create_desktop_app
    from app.models import ExtractedPhoto, Page, PageStatus, PhotoStatus

    async with AsyncClient(transport=ASGITransport(app=create_desktop_app()), base_url="https://phosca.invalid") as local:
        order = await local.post("/api/v1/desktop/orders", json={
            "name": "Partial export", "order_number": "482", "output_directory": str(tmp_path),
        })
        order_id = order.json()["id"]
        files = [("files", (f"source-{index}.jpg", jpeg(color), "image/jpeg"))
                 for index, color in enumerate(("red", "blue", "yellow"))]
        uploaded = await client.post(f"/api/v1/albums/{order_id}/pages/upload?analyze=false", files=files)
        async with get_session_factory()() as db:
            created_at = datetime.now(timezone.utc)
            states = [PageStatus.completed, PageStatus.review_needed, PageStatus.processing]
            for index, (upload, state) in enumerate(zip(uploaded.json()["pages"], states, strict=True)):
                page = await db.get(Page, UUID(upload["page_id"]))
                page.status = state
                page.created_at = created_at + timedelta(seconds=index)
                db.add(ExtractedPhoto(page_id=page.id, album_id=page.album_id, storage_path=page.storage_path,
                                      bounding_box={}, created_at=created_at,
                                      status=PhotoStatus.review_needed if state == PageStatus.review_needed else PhotoStatus.completed))
                if state == PageStatus.review_needed:
                    db.add(ExtractedPhoto(page_id=page.id, album_id=page.album_id, storage_path="",
                                          bounding_box={}, created_at=created_at + timedelta(seconds=1),
                                          status=PhotoStatus.review_needed))
            await db.commit()

        base = f"/api/v1/library/{order_id}"
        desktop_url = f"/api/v1/desktop/orders/{order_id}/export"
        assert (await client.get(base + "/export")).status_code == 409
        ready, review = "0482_p001_01.jpg", "0482_p002_01.jpg"
        for scope, names, written in [("ready", [ready], 1), ("review", [review], 1), ("all", [ready, review], 0)]:
            response = await client.get(base + "/export", params={"scope": scope, "format": "jpg"})
            assert response.status_code == 200, response.text
            with ZipFile(BytesIO(response.content)) as archive:
                assert archive.namelist() == names
                exported = await local.post(desktop_url, params={"scope": scope, "format": "jpg"})
                assert exported.json() == {"folder": str(tmp_path), "written": written, "existing": len(names) - written}
                assert all((tmp_path / name).read_bytes() == archive.read(name) for name in names)

        assert {file.name for file in tmp_path.glob("*.jpg")} == {ready, review}
        pages = (await client.get(base)).json()["pages"]
        assert [page["state"] for page in pages] == ["ready", "check", "processing"]

        chosen = pages[1]["photos"][0]["id"]
        selected_name = "0482_p002_01.png"
        selected_params = {"scope": "selected", "format": "png"}
        response = await client.post(base + "/export", params=selected_params, data={"photo_ids": [chosen]})
        assert response.status_code == 200, response.text
        exported = await local.post(desktop_url, params=selected_params, data={"photo_ids": [chosen, chosen]})
        assert exported.json() == {"folder": str(tmp_path), "written": 1, "existing": 0}
        assert {file.name for file in tmp_path.glob("*.png")} == {selected_name}
        with ZipFile(BytesIO(response.content)) as archive:
            assert archive.namelist() == [selected_name]
            assert (tmp_path / selected_name).read_bytes() == archive.read(selected_name)

        for missing in (pages[2]["photos"][0]["id"], str(uuid4())):
            data = {"photo_ids": [pages[0]["photos"][0]["id"], missing]}
            assert (await local.post(desktop_url, params=selected_params, data=data)).status_code == 409
            assert (await client.post(base + "/export", params=selected_params, data=data)).status_code == 409
        assert {file.name for file in tmp_path.glob("*.png")} == {selected_name}
        assert (await local.post(desktop_url, params=selected_params)).status_code == 422
        assert (await client.get(base + "/export", params=selected_params)).status_code == 422


async def test_folder_watch_waits_for_stable_inputs_and_honors_mode(client, tmp_path, monkeypatch):
    from app.config import get_settings
    from app.database import get_session_factory
    from app.models import Album
    from app.services import desktop_folders

    order_id = UUID((await client.post("/api/v1/albums", json={"name": "Watcher", "order_number": "248"})).json()["id"])
    order_url = f"/api/v1/library/{order_id}"
    folder = tmp_path / "incoming"
    folder.mkdir()
    async with get_session_factory()() as db:
        order = await db.get(Album, order_id)
        order.directory_path = str(folder)
        await db.commit()

    scans = folder / "scan.TIFF"
    image = BytesIO()
    Image.new("RGB", (70, 120), "red").save(image, format="TIFF", compression="tiff_lzw")
    content = image.getvalue()
    scans.write_bytes(content[:30])
    (folder / "0248_p001_01.jpg").write_bytes(jpeg("blue"))
    settings = get_settings()
    monitor = desktop_folders.FolderWatch()
    await monitor.poll(settings)
    assert not (await client.get(order_url)).json()["pages"]
    scans.write_bytes(content)
    await monitor.poll(settings)
    assert not (await client.get(order_url)).json()["pages"]

    monitor.observed[order_id][scans] = (desktop_folders.stamp(scans), float("-inf"), False, None)
    await monitor.poll(settings)
    pages = (await client.get(order_url)).json()["pages"]
    assert [page["state"] for page in pages] == ["uploaded"]
    assert pages[0]["name"] == "scan.TIFF"
    assert not monitor.processing
    batches = []

    async def process(page_ids, _settings):
        batches.append(page_ids)

    monkeypatch.setattr(desktop_folders, "process_pages_serialized", process)
    async with get_session_factory()() as db:
        (await db.get(Album, order_id)).auto_scan = True
        await db.commit()
    # The watcher forgets its filesystem observations at restart; persisted hashes prevent duplicates.
    monitor = desktop_folders.FolderWatch()
    monitor.observed[order_id] = {scans: (desktop_folders.stamp(scans), float("-inf"), False, None)}
    await monitor.poll(settings)
    await monitor.processing
    assert batches == [[UUID(pages[0]["id"])]]
    assert len((await client.get(order_url)).json()["pages"]) == 1


async def test_automatic_scans_share_the_scanner_between_orders(client, monkeypatch):
    from datetime import datetime, timezone

    from app.config import get_settings
    from app.database import get_session_factory
    from app.models import Album, Page
    from app.services import desktop_folders

    oldest, next_order, wrapped = UUID(int=2), UUID(int=3), UUID(int=1)
    order_ids = [oldest, oldest, next_order, wrapped]
    async with get_session_factory()() as db:
        db.add_all(Album(id=order_id, name=f"Order {number}", order_number=str(number), auto_scan=True)
                   for number, order_id in enumerate((oldest, next_order, wrapped), 1))
        pages = [
            Page(album_id=order_id, original_filename=f"{number}.jpg", storage_path=f"{number}.jpg",
                 file_hash_sha256=f"{number:064x}", created_at=datetime(2026, 1, number, tzinfo=timezone.utc))
            for number, order_id in enumerate(order_ids, 1)
        ]
        db.add_all(pages)
        await db.commit()

    scanned = []

    async def process(page_ids, _settings):
        scanned.extend(page_ids)

    monkeypatch.setattr(desktop_folders, "process_pages_serialized", process)
    monitor = desktop_folders.FolderWatch()
    for _ in pages:
        await monitor.poll(get_settings())
        await monitor.processing

    assert scanned == [pages[index].id for index in (0, 2, 3, 1)]
