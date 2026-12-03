from io import BytesIO
from pathlib import Path
from uuid import UUID
from zipfile import ZipFile

from PIL import Image


def jpg(color):
    image = BytesIO()
    Image.new("RGB", (70, 120), color).save(image, format="JPEG")
    return image.getvalue()


async def test_local_production_exports_only_confirmed_pages_with_stable_names(client, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from app.database import get_session_factory
    from app.models import ExtractedPhoto, Page, PageStatus, PhotoStatus
    from app.routers import library

    albums = "/api/v1/albums"
    create = await client.post(albums, json={"name": "Familienalbum", "order_number": "247", "description": "Pilot"})
    assert create.status_code == 201, create.text
    order = create.json()
    assert order["order_number"] == "0247"
    assert not (await client.get("/api/v1/profile")).json()["has_local_library"]
    assert (await client.post(albums, json={"name": "Duplicate", "order_number": "0247"})).status_code == 409
    await client.post(albums, json={"name": "Personal"})
    assert [album["id"] for album in (await client.get(albums + "?production=true")).json()] == [order["id"]]

    uploaded = await client.post(f"{albums}/{order['id']}/pages/upload?analyze=false", files=[
        ("files", ("Page A.jpg", jpg("green"), "image/jpeg")),
        ("files", ("Page B.jpg", jpg("blue"), "image/jpeg")),
    ])
    assert uploaded.status_code == 201, uploaded.text
    first, second = [item["page_id"] for item in uploaded.json()["pages"]]
    base = f"/api/v1/library/{order['id']}"
    export = base + "/export"
    assert (await client.get(export)).status_code == 409
    batches = []
    monkeypatch.setattr(library.process_pages_task, "delay", batches.append)
    assert (await client.post(base + "/scan?only_uploaded=true")).json() == {"queued": 2}

    async with get_session_factory()() as db:
        page = await db.get(Page, UUID(first))
        page.status = PageStatus.completed
        now = datetime.now(timezone.utc)
        for number, color in enumerate(("orange", "yellow")):
            path = Path(page.storage_path).with_name(f"crop{number}.jpg")
            path.write_bytes(jpg(color))
            db.add(ExtractedPhoto(
                page_id=page.id, album_id=page.album_id, created_at=now + timedelta(microseconds=number),
                storage_path=str(path), bounding_box={"x1": .1, "y1": .1, "x2": .8, "y2": .8},
                status=PhotoStatus.completed,
            ))
        (await db.get(Page, UUID(second))).status = PageStatus.failed
        await db.commit()

    assert (await client.post(base + "/scan?only_uploaded=true")).json() == {"queued": 0}
    assert (await client.post(base + f"/scan?page_id={second}")).json() == {"queued": 1}
    assert batches == [[first, second], [second]]
    async with get_session_factory()() as db:
        (await db.get(Page, UUID(second))).status = PageStatus.review_needed
        await db.commit()

    data = (await client.get(base)).json()
    assert data["description"] == "Pilot"
    ready, empty = data["pages"]
    assert (ready["state"], empty["state"]) == ("ready", "check")
    assert (await client.post(f"{base}/pages/{second}/check", json={"revision": empty["revision"]})).status_code == 200
    removed = await client.delete(f"/api/v1/photos/{ready['photos'][0]['id']}?incorrect_outline=true")
    assert removed.status_code == 204
    ready = (await client.get(base)).json()["pages"][0]
    assert ready["state"] == "check"
    assert [photo["number"] for photo in ready["photos"]] == [2]
    assert (await client.get(export)).status_code == 409
    assert (await client.post(f"{base}/pages/{first}/check", json={"revision": ready["revision"]})).status_code == 200
    archive = await client.get(export)
    assert archive.status_code == 200
    with ZipFile(BytesIO(archive.content)) as zip_file:
        assert zip_file.namelist() == ["0247_p001_02.jpg"]
        assert zip_file.read("0247_p001_02.jpg") == jpg("yellow")


async def test_profiles_own_their_history_originals_and_deletions(client):
    profile = "/api/v1/profile"
    library = "/api/v1/library"
    await client.post("/api/v1/albums", json={"name": "Old album"})
    assert (await client.get(profile)).json()["has_local_library"]
    assert (await client.post(profile, json={"username": " Ada "})).json()["username"] == "Ada"
    assert (await client.get(library)).json() == []
    invalid = await client.post(library + "/quick-scans", files=[("files", ("bad.png", b"bad", "image/png"))])
    assert invalid.status_code == 400
    assert (await client.get(library)).json() == []
    originals = [jpg("red"), jpg("blue")]
    response = await client.post(library + "/quick-scans", files=[
        ("files", ("Lake.jpg", data, "image/jpeg")) for data in originals
    ])
    assert response.status_code == 201, response.text
    item = (await client.get(library)).json()[0]
    assert (item["kind"], item["name"], item["page_count"]) == ("scan", "Lake", 2)
    base = library + "/" + item["id"]
    pages = (await client.get(base)).json()["pages"]
    assert all(p["state"] == "uploaded" for p in pages)
    archive = await client.get(base + "/download/pages")
    with ZipFile(BytesIO(archive.content)) as z:
        assert len(set(z.namelist())) == 2
        assert {z.read(name) for name in z.namelist()} == set(originals)
    page_url = "/api/v1/pages/" + pages[0]["id"] + "/image"
    assert (await client.get(page_url + "?thumbnail=true")).headers["content-type"] == "image/jpeg"

    assert (await client.delete(profile)).status_code == 204
    assert (await client.get(base)).status_code == 401
    assert (await client.get(page_url)).status_code == 404
    await client.post(profile, json={"username": "Other"})
    assert (await client.get(base + "/download/pages")).status_code == 404
    assert (await client.get(library)).json() == []
    await client.post(profile, json={"username": "ada"})
    assert (await client.delete(base + "/pages/" + pages[0]["id"])).status_code == 204
    assert (await client.get(library)).json()[0]["page_count"] == 1
    assert (await client.get(page_url)).status_code == 404
    await client.post(profile, json={"username": "Local library"})
    assert [a["name"] for a in (await client.get(library)).json()] == ["Old album"]


async def test_scan_check_and_photo_downloads_match_visible_results(client, monkeypatch):
    from app.database import get_session_factory
    from app.models import ExtractedPhoto, Page, PageStatus, PhotoStatus
    from app.routers import library

    await client.post("/api/v1/profile", json={"username": "Tester"})
    album = (await client.post("/api/v1/albums", json={"name": "Weekend"})).json()["id"]
    base = "/api/v1/library/" + album
    result = await client.post(f"/api/v1/albums/{album}/pages/upload?analyze=false",
                               files={"files": ("Garden.jpg", jpg("green"), "image/jpeg")})
    page_id = result.json()["pages"][0]["page_id"]
    batches = []
    monkeypatch.setattr(library.process_pages_task, "delay", batches.append)
    assert (await client.post(base + "/scan")).json() == {"queued": 1}
    assert (await client.post(base + "/scan")).json() == {"queued": 0}
    assert batches == [[page_id]]
    assert (await client.delete(f"{base}/pages/{page_id}")).status_code == 409
    async with get_session_factory()() as db:
        page = await db.get(Page, UUID(page_id))
        page.status = PageStatus.review_needed
        photo_file = Path(page.storage_path).with_name("result.jpg")
        photo_file.write_bytes(jpg("yellow"))
        photo = ExtractedPhoto(page_id=page.id, album_id=page.album_id, storage_path=str(photo_file),
                               bounding_box={"x1": .1, "y1": .1, "x2": .8, "y2": .8}, geometry_valid=True,
                               status=PhotoStatus.review_needed, enhancement_applied={"review_reasons": ["BORDER_TRIM_UNCERTAIN"]})
        db.add(photo)
        await db.commit()
        photo_id = photo.id
    ready = (await client.get(base)).json()["pages"][0]
    assert ready["state"] == "ready"
    assert (await client.get(ready["photos"][0]["image"])).content == jpg("yellow")
    archive = await client.get(base + "/download/photos")
    with ZipFile(BytesIO(archive.content)) as z:
        assert z.read("001 - Garden - photo 01.jpg") == jpg("yellow")
    selection = await client.post(base + "/download/photos", data={"photo_ids": str(photo_id)})
    assert selection.status_code == 200
    with ZipFile(BytesIO(selection.content)) as z:
        assert z.namelist() == ["001 - Garden - photo 01.jpg"]
    async with get_session_factory()() as db:
        photo = await db.get(ExtractedPhoto, photo_id)
        photo.enhancement_applied = {"review_reasons": ["POSSIBLE_CONTENT_CUTOFF"]}
        await db.commit()
    flagged = (await client.get(base)).json()["pages"][0]
    assert flagged["state"] == "check"
    check = f"{base}/pages/{page_id}/check"
    assert (await client.post(check, json={"revision": ready["revision"]})).status_code == 409
    assert (await client.post(check, json={"revision": flagged["revision"]})).status_code == 200
    assert (await client.get(base)).json()["pages"][0]["state"] == "ready"
    assert (await client.delete(f"/api/v1/photos/{photo_id}")).status_code == 204
    assert (await client.get(base + "/download/photos")).status_code == 404
    assert (await client.get(ready["photos"][0]["image"])).status_code == 404


def test_verified_inner_photo_can_be_used_when_only_the_paper_edges_are_uncertain(tmp_path):
    from uuid import uuid4

    from app.models import ExtractedPhoto, PhotoStatus
    from app.services.library import customer_files, describe_photo

    path = tmp_path / "inner.jpg"
    path.write_bytes(jpg("green"))
    photo = ExtractedPhoto(id=uuid4(), storage_path="", geometry_valid=True, bounding_box={},
                           status=PhotoStatus.review_needed, enhancement_applied={
        "variants": {"image_only": {"path": str(path)}},
        "review_reasons": ["PRINT_ASPECT_UNCERTAIN"],
        "correction": {"crop_modes": {"image_only": {"status": "ready"},
                                      "full_print": {"status": "review_needed", "reason_codes": ["PRINT_ASPECT_UNCERTAIN"]}}},
    })
    result = describe_photo(photo)
    assert result["needs_check"] is False
    assert "variant=image_only" in result["image"]
    assert customer_files(photo).primary == path
