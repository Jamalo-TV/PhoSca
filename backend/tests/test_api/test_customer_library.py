from io import BytesIO
from pathlib import Path
from uuid import UUID, uuid4
from zipfile import ZipFile

import pytest
from PIL import Image


def jpg(color, size=(70, 120)):
    image = BytesIO()
    Image.new("RGB", size, color).save(image, format="JPEG")
    return image.getvalue()


def test_shared_form_printing_can_be_confirmed_without_adjusting_corners(tmp_path):
    from app.config import Settings
    from app.models import ExtractedPhoto, Page, PageStatus, PhotoStatus
    from app.pipeline.segmentation_filter import MATCHING_FORM_PRINT
    from app.services.library import page_review

    path = tmp_path / "keepsake.jpg"
    path.write_bytes(jpg("green"))
    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost")
    page = Page(id=uuid4(), original_filename="album.jpg", file_hash_sha256="d" * 64, status=PageStatus.review_needed)
    photo = ExtractedPhoto(id=uuid4(), storage_path=str(path), geometry_valid=True, status=PhotoStatus.review_needed,
                           enhancement_applied={"segmentation_review_reasons": [MATCHING_FORM_PRINT],
                                                "review_reasons": [MATCHING_FORM_PRINT]})
    result, receipt = page_review(page, [photo], settings)
    assert result["state"] == "check" and "separate photograph" in result["reason"]
    assert result["photos"][0]["image"] and result["photos"][0]["needs_check"]
    page.processing_metadata = {"customer_checked_crops": receipt}
    approved, _ = page_review(page, [photo], settings)
    assert approved["state"] == "ready" and not approved["photos"][0]["needs_check"]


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
    assert (await client.get(albums + "?production=true")).json()[0]["review_needed_count"] == 1
    assert (await client.get(export)).status_code == 409
    assert (await client.post(f"{base}/pages/{first}/check", json={"revision": ready["revision"]})).status_code == 200
    archive = await client.get(export)
    assert archive.status_code == 200
    with ZipFile(BytesIO(archive.content)) as zip_file:
        assert zip_file.namelist() == ["0247_p001_02.jpg"]
        assert zip_file.read("0247_p001_02.jpg") == jpg("yellow")
    async with get_session_factory()() as db:
        page = await db.get(Page, UUID(first))
        assert page.processing_metadata["customer_checked_crops"]
        page.processing_metadata = {**page.processing_metadata, "customer_checked": "an older review-policy revision"}
        await db.commit()
    assert (await client.get(base)).json()["pages"][0]["state"] == "ready"
    assert (await client.get(albums + "?production=true")).json()[0]["review_needed_count"] == 0
    assert (await client.get(f"{albums}/{order['id']}")).json()["review_needed_count"] == 0
    path.write_bytes(jpg("purple"))
    assert (await client.get(base)).json()["pages"][0]["state"] == "check"
    assert (await client.get(albums + "?production=true")).json()[0]["review_needed_count"] == 1
    assert (await client.get(export)).status_code == 409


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


@pytest.mark.parametrize("legacy_receipt", [False, True])
async def test_edit_only_reopens_changed_crops_on_an_approved_page(client, legacy_receipt):
    from app.database import get_session_factory
    from app.models import ExtractedPhoto, Page, PageStatus, PhotoStatus

    album = (await client.post("/api/v1/albums", json={"name": "Approved crops", "order_number": "3256"})).json()["id"]
    result = await client.post(f"/api/v1/albums/{album}/pages/upload?analyze=false",
                               files={"files": ("source.jpg", jpg("white"), "image/jpeg")})
    page_id = result.json()["pages"][0]["page_id"]
    base = f"/api/v1/library/{album}"
    confirm = f"{base}/pages/{page_id}/check"
    paths = {}
    async with get_session_factory()() as db:
        page = await db.get(Page, UUID(page_id))
        page.status = PageStatus.review_needed
        for n, color in enumerate(("blue", "red", "green")):
            path = Path(page.storage_path).with_name(f"{color}.jpg")
            path.write_bytes(jpg(color, (240, 20)) if n == 1 else jpg(color))
            photo = ExtractedPhoto(page_id=page.id, album_id=page.album_id, storage_path=str(path),
                                   bounding_box={"x1": .3*n, "y1": .2, "x2": .3*n+.24, "y2": .8 if n != 1 else .22},
                                   geometry_valid=n != 1,
                                   status=PhotoStatus.review_needed, enhancement_applied={"review_reasons": ["PRINT_CORNERS_UNCERTAIN"]})
            db.add(photo)
            await db.flush()
            paths[str(photo.id)] = path
        await db.commit()
    async def view():
        return (await client.get(base)).json()["pages"][0]

    before = await view()
    assert all(p["needs_check"] for p in before["photos"])
    assert (await client.post(confirm, json={"revision": before["revision"]})).status_code == 200
    if legacy_receipt:
        async with get_session_factory()() as db:
            page = await db.get(Page, UUID(page_id))
            page.processing_metadata = {k: v for k, v in page.processing_metadata.items() if k != "customer_checked_photos"}
            await db.commit()
    removed, first, second = paths
    assert (await client.delete(f"/api/v1/photos/{removed}?incorrect_outline=true")).status_code == 204
    changed = await view()
    assert changed["state"] == "check" and changed["edits_to_confirm"]
    assert {p["id"]: p["needs_check"] for p in changed["photos"]} == {first: False, second: False}
    assert (await client.post(confirm, json={"revision": before["revision"]})).status_code == 409
    assert (await client.get(base + "/export")).status_code == 409

    paths[first].write_bytes(jpg("purple"))
    changed = await view()
    assert {p["id"]: p["needs_check"] for p in changed["photos"]} == {first: True, second: False}
    async with get_session_factory()() as db:
        photo = await db.get(ExtractedPhoto, UUID(second))
        photo.bounding_box = {**photo.bounding_box, "y1": .24}
        await db.commit()
    changed = await view()
    assert all(p["needs_check"] for p in changed["photos"])
    assert (await client.post(confirm, json={"revision": changed["revision"]})).status_code == 200
    assert (await client.get(base + "/export")).status_code == 200
    paths[second].unlink()
    changed = await view()
    assert changed["state"] == "check" and not next(p for p in changed["photos"] if p["id"] == second)["image"]
    assert (await client.post(confirm, json={"revision": changed["revision"]})).status_code == 409


async def test_crop_history_restores_saved_images_and_detached_text(client, monkeypatch):
    from app.config import get_settings
    from app.database import get_session_factory
    from app.models import ExtractedPhoto, OCRResult, Page, PageStatus, PhotoStatus

    monkeypatch.setenv("ENABLE_PRECISE_PHOTO_CROPS", "false")
    get_settings.cache_clear()
    album = (await client.post("/api/v1/albums", json={"name": "Crop history", "order_number": "4310"})).json()["id"]
    upload = await client.post(f"/api/v1/albums/{album}/pages/upload?analyze=false",
                               files={"files": ("page.jpg", jpg("green", (300, 400)), "image/jpeg")})
    page_id = UUID(upload.json()["pages"][0]["page_id"])
    photo_id, text_id = uuid4(), uuid4()
    box = {"x1": .1, "y1": .1, "x2": .85, "y2": .9}
    old_image = jpg("blue")
    async with get_session_factory()() as db:
        page = await db.get(Page, page_id)
        page.status = PageStatus.completed
        page.processing_metadata = {"steps": {"protected_regions": {"regions": [{
            "type": "face", "source": "opencv_haarcascade_frontalface_default",
            "box": {"x1": .12, "y1": .37, "x2": .31, "y2": .56},
        }]}}}
        path = Path(page.storage_path).with_name("original-crop.jpg")
        path.write_bytes(old_image)
        db.add(ExtractedPhoto(id=photo_id, page_id=page.id, album_id=page.album_id, storage_path=str(path),
                              bounding_box=box, status=PhotoStatus.completed))
        await db.flush()
        db.add(OCRResult(id=text_id, page_id=page.id, photo_id=photo_id, text_content="Original caption", ocr_engine="fixture"))
        await db.commit()

    photo_url = f"/api/v1/photos/{photo_id}"
    collection = f"/api/v1/library/{album}"

    async def active_photos():
        return (await client.get(collection)).json()["pages"][0]["photos"]

    original = (await active_photos())[0]
    edit_id = uuid4()
    edit_url = f"{photo_url}/crop-edits/{edit_id}"
    updated = await client.patch(f"{photo_url}/bounding-box?edit_id={edit_id}", json={"bounding_box": {**box, "x1": .2}})
    assert updated.status_code == 200, updated.text
    protection = updated.json()["enhancement_applied"]["correction"]["protected_regions"]
    assert protection["review_untrimmed"] and not protection["passed"]
    edited = (await active_photos())[0]
    page_view = (await client.get(collection)).json()["pages"][0]
    assert page_view["state"] == "check" and "angeschnittene Gesichter" in page_view["reason"]
    assert edited["box"] != original["box"]
    edited_image = (await client.get(edited["image"])).content
    assert edited_image != old_image

    assert (await client.delete(f"{photo_url}?incorrect_outline=true")).status_code == 204
    assert await active_photos() == []
    assert (await client.put(edit_url + "/undo")).status_code == 409
    assert (await client.post(photo_url + "/restore-detection")).status_code == 204
    restored = (await active_photos())[0]
    assert restored["id"] == str(photo_id) and restored["number"] == original["number"]
    assert (await client.get(restored["image"])).content == edited_image
    async with get_session_factory()() as db:
        assert (await db.get(OCRResult, text_id)).photo_id == photo_id

    for direction, expected, pixels in [("undo", original, old_image), ("redo", edited, edited_image)]:
        for _ in range(2):
            response = await client.put(f"{edit_url}/{direction}")
            assert response.status_code == 204, response.text
        restored = (await active_photos())[0]
        assert restored["box"] == expected["box"] and restored["corners"] == expected["corners"]
        assert (await client.get(restored["image"])).content == pixels


def test_changed_file_on_an_otherwise_ready_page_requires_new_approval(tmp_path):
    from app.config import Settings
    from app.models import ExtractedPhoto, Page, PageStatus, PhotoStatus
    from app.services.library import checked_photo_signatures, page_review

    path = tmp_path / "ready.jpg"
    path.write_bytes(jpg("green"))
    page = Page(id=uuid4(), status=PageStatus.completed, file_hash_sha256="b" * 64, original_filename="scan.jpg")
    photo = ExtractedPhoto(id=uuid4(), geometry_valid=True, status=PhotoStatus.completed, storage_path=str(path))
    config = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost")
    view, digest = page_review(page, [photo], config)
    assert view["state"] == "ready"
    page.processing_metadata = {"customer_checked_crops": digest, "customer_checked_photos": checked_photo_signatures(page, view["photos"])}
    path.write_bytes(jpg("purple"))
    changed, _ = page_review(page, [photo], config)
    assert changed["state"] == "check" and "changed since approval" in changed["reason"]
    assert changed["photos"][0]["needs_check"]
    assert changed["revision"] != view["revision"]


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
    assert flagged["photos"][0]["needs_check"]
    photo_file.write_bytes(jpg("purple"))
    assert (await client.post(check, json={"revision": flagged["revision"]})).status_code == 409
    refreshed = (await client.get(base)).json()["pages"][0]
    assert refreshed["revision"] != flagged["revision"]
    assert refreshed["photos"][0]["image"] != flagged["photos"][0]["image"]
    assert (await client.get(refreshed["photos"][0]["image"])).content == jpg("purple")
    assert (await client.post(check, json={"revision": refreshed["revision"]})).status_code == 200
    accepted = (await client.get(base)).json()["pages"][0]
    assert accepted["state"] == "ready" and not accepted["photos"][0]["needs_check"]
    photo_file.write_bytes(jpg("blue"))
    changed = (await client.get(base)).json()["pages"][0]
    assert changed["state"] == "check" and changed["photos"][0]["needs_check"]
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


@pytest.mark.parametrize("transformer_proposal", [False, True])
async def test_corroborated_source_crop_skips_outline_prompt_and_respects_precise_variant_gates(client, monkeypatch, transformer_proposal):
    import numpy as np
    from app.config import get_settings
    from app.database import get_session_factory
    from app.models import ExtractedPhoto, Page
    from app.pipeline.segmentation import SegmentationDetection, SegmentationResult
    from app.services.library import describe_page
    from app.services.pipeline import process_page_pipeline

    # Wide, untextured page margins soften the page-wide score while the print itself is sharp.
    page = np.full((400, 600, 3), 75, np.uint8)
    page[120:281, 190:411] = 235
    y, x = np.indices((141, 201))
    pattern = 110 + 30 * ((x // 5 + y // 5) % 2)
    page[130:271, 200:401] = pattern[:, :, None]
    original = BytesIO()
    Image.fromarray(page).save(original, "PNG")
    quad = [{"x": x / 599, "y": y / 399} for x, y in [(190, 120), (410, 120), (410, 280), (190, 280)]]
    mask = {"source": "yolo_seg_mask", "detector_source": "yolo_onnx", "polygon": quad}
    if transformer_proposal:
        mask["transformer_proposal_polygon"] = quad
    detection = SegmentationDetection(
        bounding_box={"x1": 190 / 600, "y1": 120 / 400, "x2": 411 / 600, "y2": 281 / 400},
        mask=mask,
        confidence=.98, aspect_ratio=220 / 160, geometry_valid=True, review_reasons=[],
    )
    monkeypatch.setattr("app.services.pipeline.segment_album_page", lambda *a, **kw: SegmentationResult(
        [detection], {"model_artifact": {"sha256": "1" * 64}},
    ))
    monkeypatch.setenv("ENABLE_PADDLE_OCR", "false")
    monkeypatch.setenv("BLUR_THRESHOLD", "500")
    get_settings.cache_clear()
    album = (await client.post("/api/v1/albums", json={"name": "Source", "order_number": "2037"})).json()["id"]
    upload = await client.post(f"/api/v1/albums/{album}/pages/upload?analyze=false",
                               files={"files": ("page.png", original.getvalue(), "image/png")})
    assert upload.status_code == 201, upload.text
    page_id = UUID(upload.json()["pages"][0]["page_id"])
    await process_page_pipeline(page_id, get_settings())
    base = f"/api/v1/library/{album}"
    result = (await client.get(base)).json()["pages"][0]
    item, = result["photos"]
    assert result["state"] == "ready" and not item["needs_check"]
    assert (await client.get("/api/v1/albums?production=true")).json()[0]["review_needed_count"] == 0
    assert (await client.get(base + "/export")).status_code == 200
    assert (await client.get(f"/api/v1/photos/{item['id']}/image?variant=full_print")).status_code == 404
    assert (await client.get(f"/api/v1/photos/{item['id']}/image?variant=image_only")).status_code == 404

    # Genuine scan softness is an advisory when the outlines have independent support.
    monkeypatch.setenv("BLUR_THRESHOLD", "100000")
    get_settings.cache_clear()
    soft = (await client.get(base)).json()["pages"][0]
    assert soft["state"] == "ready" and "unscharf" in soft["quality_note"]
    assert (await client.get(base + "/export")).status_code == 200
    monkeypatch.setenv("BLUR_THRESHOLD", "500")
    get_settings.cache_clear()

    # A later contradictory detection invalidates the old decision, even with identical image bytes.
    async with get_session_factory()() as session:
        photo = await session.get(ExtractedPhoto, UUID(item["id"]))
        metadata = dict(photo.enhancement_applied)
        assert metadata["correction"]["source_blur_score"] >= get_settings().blur_threshold
        receipt = metadata["correction"]["source_footprint"]
        assert receipt["revision"] == 1 and len(receipt["jpeg_sha256"]) == 64
        transformer_receipt = metadata["correction"].get("transformer_crop_receipt")
        if transformer_proposal:
            assert transformer_receipt["binding"] == receipt["binding"]
            assert transformer_receipt["jpeg_sha256"] == receipt["jpeg_sha256"]
        else:
            assert transformer_receipt is None
        stored_page = await session.get(Page, page_id)
        steps = stored_page.processing_metadata["steps"]
        original_metadata = stored_page.processing_metadata
        stored_page.processing_metadata = {**original_metadata, "steps": {**steps, "segmentation": {
            **steps["segmentation"], "dense_tile_inference": {"tiles": 9},
        }}}
        assert describe_page(stored_page, [photo], get_settings())["state"] == "check"
        stored_page.processing_metadata = original_metadata
        metadata["review_reasons"] = [*metadata["review_reasons"], "POSSIBLE_CONTENT_CUTOFF"]
        photo.enhancement_applied = metadata
        await session.commit()
    changed = (await client.get(base)).json()["pages"][0]
    assert changed["state"] == "check" and changed["photos"][0]["needs_check"]
    assert (await client.get(base + "/export")).status_code == 409
    assert (await client.post(f"{base}/pages/{page_id}/check", json={"revision": result["revision"]})).status_code == 409


def test_secondary_outline_must_match_the_served_warp_and_respect_occlusion(tmp_path):
    import cv2
    import numpy as np
    from app.config import Settings
    from app.models import ExtractedPhoto, PhotoStatus
    from app.services.library import _supported_source_crop

    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost")
    outline = [{"x": x, "y": y} for x, y in [(0.1, 0.2), (0.8, 0.2), (0.8, 0.7), (0.1, 0.7)]]
    sides = {name: {"support": .9, "corner_support": .9} for name in ("top", "right", "bottom", "left")}
    sides["top"]["corner_support"] = .1
    path = str(tmp_path / "crop.jpg")
    full = {"status": "review_needed", "reason_codes": ["PRINT_CORNERS_UNCERTAIN"], "warp_quad": outline,
            "shape": {"width": 400, "height": 270}}
    metadata = {"correction": {"status": "completed", "untrimmed_path": path, "crop_modes": {"full_print": full},
                               "boundary_refinement": sides, "protected_regions": {"passed": True}}}
    photo = ExtractedPhoto(storage_path=path, geometry_valid=True, status=PhotoStatus.review_needed,
                           segmentation_confidence=.99, segmentation_mask={"polygon": outline, "source": "yolo_seg_mask"},
                           enhancement_applied=metadata)
    # A small real photographed scene surrounded by mostly blank paper still qualifies.
    sheet = cv2.imread("data/golden_fixtures/page_04.jpg")
    vertices = np.float32(Path("data/golden_fixtures/labels/page_04.txt").read_text().splitlines()[0].split()[1:]).reshape(-1, 2)
    x, y, w, h = cv2.boundingRect(vertices * np.float32(np.array(sheet.shape[1::-1]) - 1))
    scene = sheet[y + h // 6:y + 5 * h // 6, x + w // 6:x + 5 * w // 6]
    paper = np.full((270, 400, 3), 217, np.uint8)
    paper[108:162, 160:240] = cv2.resize(scene, (80, 54))
    assert cv2.imwrite(path, paper)
    for key in ("mirrored_print_polygon", "corroborated_print_polygon"):
        photo.segmentation_mask[key] = [{**p, "x": p["x"] + .1} for p in outline]
        assert not _supported_source_crop(photo, settings)
        photo.segmentation_mask[key] = outline
        assert _supported_source_crop(photo, settings)
        full["reason_codes"].append("PRINT_POSSIBLY_OCCLUDED")
        assert not _supported_source_crop(photo, settings)
        full["reason_codes"].pop()
        del photo.segmentation_mask[key]

    # Replicate a confidently outlined caption including its real, sharp stock boundary.
    paper[:] = 217
    for y, caption in [(100, "Summer holidays"), (155, "July 1957")]:
        cv2.putText(paper, caption, (48, y), cv2.FONT_HERSHEY_SIMPLEX, .9, (45, 45, 45), 2, cv2.LINE_AA)
    assert cv2.imwrite(path, paper)
    photo.segmentation_mask["corroborated_print_polygon"] = outline
    assert not _supported_source_crop(photo, settings)
    assert cv2.imwrite(path, cv2.rotate(paper, cv2.ROTATE_90_COUNTERCLOCKWISE))
    full["shape"] = {"width": 270, "height": 400}
    assert not _supported_source_crop(photo, settings)
    full["shape"] = {"width": 400, "height": 270}
    assert cv2.imwrite(path, paper)
    del photo.segmentation_mask["corroborated_print_polygon"]

    route = {"base_sha256": "a" * 64, "model_sha256": "b" * 64}
    photo.segmentation_mask.update(layout_consensus_polygon=outline, layout_consensus_models={
        "base_sha256": route["base_sha256"], "layout_sha256": route["model_sha256"],
    })
    assert not _supported_source_crop(photo, settings, route)
    assert cv2.imwrite(path, cv2.resize(scene, (400, 270)))
    assert _supported_source_crop(photo, settings, route)
    assert not _supported_source_crop(photo, settings, route | {"model_sha256": "c" * 64})
    from app.pipeline.model_registry import sha256
    from app.pipeline.source_footprint import crop_asset_receipt
    photo.segmentation_mask.update(transformer_proposal_polygon=outline, transformer_peer_polygon=outline)
    full["page_to_output"] = [[1, 0, -12], [0, 1, -10], [0, 0, 1]]
    metadata["correction"].update(quad_validation={"local_scale_variation": 1.01},
                                  transformer_crop_receipt=crop_asset_receipt(full, "a"*64, sha256(Path(path))))
    assert _supported_source_crop(photo, settings, page_hash="a"*64, neighbor_quads=[], transformer_verified=True)
    assert not _supported_source_crop(photo, settings, page_hash="b"*64, neighbor_quads=[], transformer_verified=True)
    assert not _supported_source_crop(photo, settings, page_hash="a"*64, neighbor_quads=[outline], transformer_verified=True)
    assert not _supported_source_crop(photo, settings, page_hash="a"*64, neighbor_quads=[])
    for side in sides.values():
        side["exterior_stock_band"] = True
    assert not _supported_source_crop(photo, settings, route)
    for side in sides.values():
        side["observed_rim_lab"] = [217, 128, 128]
    assert _supported_source_crop(photo, settings, route)
    full["reason_codes"].append("POSSIBLE_CONTENT_CUTOFF")
    assert not _supported_source_crop(photo, settings, route)
    full["reason_codes"].pop()
    paper[:] = 237
    cv2.putText(paper, "1974", (32, 150), cv2.FONT_HERSHEY_SIMPLEX, 2.7, (65, 65, 65), 3, cv2.LINE_AA)
    assert cv2.imwrite(path, paper)
    metadata["correction"]["transformer_crop_receipt"] = crop_asset_receipt(full, "a"*64, sha256(Path(path)))
    from app.services.library import _source_content
    assert _source_content(path, full["shape"]) == "caption"
    assert not _supported_source_crop(photo, settings, page_hash="a"*64, neighbor_quads=[], transformer_verified=True)


@pytest.mark.parametrize("receipt_field", ["transformer_crop_receipt", "source_footprint"])
def test_source_aspect_warning_clears_only_for_the_measured_uncut_jpeg(tmp_path, receipt_field):
    import cv2
    from app.config import Settings
    from app.models import ExtractedPhoto, PhotoStatus
    from app.pipeline.model_registry import sha256
    from app.pipeline.source_footprint import crop_asset_receipt
    from app.services.library import _supported_source_crop

    path = tmp_path / "crop.jpg"
    scene = cv2.imread("data/golden_fixtures/page_04.jpg")
    assert cv2.imwrite(str(path), cv2.resize(scene, (320, 230)))
    quad = [{"x": x, "y": y} for x, y in ((.1, .1), (.8, .1), (.8, .7), (.1, .7))]
    full = {"status": "review_needed", "reason_codes": ["PRINT_ASPECT_UNCERTAIN"], "warp_quad": quad,
            "page_to_output": [[1, 0, -10], [0, 1, -10], [0, 0, 1]], "shape": {"width": 320, "height": 230}}
    sides = {name: {"support": .9, "corner_support": .8, "ambiguous": False}
             for name in ("top", "right", "bottom", "left")}
    page_hash = "a" * 64
    correction = {"status": "completed", "untrimmed_path": str(path), "crop_modes": {"full_print": full},
                  "orientation": {"decision": "advisory_preserve"}, "protected_regions": {"passed": True},
                  "boundary_refinement": sides, "refined_visibility_source": "physical_print_boundary",
                  "quad_validation": {"local_scale_variation": 1.07},
                  receipt_field: crop_asset_receipt(full, page_hash, sha256(path))}
    photo = ExtractedPhoto(storage_path=str(path), geometry_valid=True, status=PhotoStatus.review_needed,
                           segmentation_confidence=.95, enhancement_applied={"correction": correction},
                           segmentation_mask={"source": "rf_detr_mask", "polygon": quad, "transformer_proposal_polygon": quad})
    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost")

    def accepted():
        return _supported_source_crop(photo, settings, page_hash=page_hash, neighbor_quads=[], transformer_verified=True)

    assert accepted()
    sides["faint_outer_paper"] = True
    assert not accepted()
    del sides["faint_outer_paper"]
    sides["left"]["ambiguous"] = True
    assert not accepted()
    sides["left"]["ambiguous"] = False
    full["reason_codes"].append("POSSIBLE_CONTENT_CUTOFF")
    assert not accepted()
    full["reason_codes"].pop()
    path.write_bytes(b"replacement")
    assert not accepted()


def test_paper_lines_clear_only_the_verified_asset_and_preserve_content_warnings(tmp_path):
    from app.config import Settings
    from app.models import ExtractedPhoto, PhotoStatus
    from app.pipeline.model_registry import sha256
    from app.pipeline.paper_lines import MODEL
    from app.pipeline.segmentation_filter import MATCHING_FORM_PRINT
    from app.pipeline.source_footprint import crop_asset_receipt
    from app.services.library import _supported_source_crop

    manifest = Path(__file__).resolve().parents[3] / "models" / "manifest.json"
    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost",
                        MODEL_MANIFEST_PATH=manifest, ENABLE_PRECISE_PHOTO_CROPS=True)
    path = tmp_path / "saved.jpg"
    path.write_bytes(Path("data/golden_fixtures/page_04.jpg").read_bytes())
    quad = [{"x": x, "y": y} for x, y in ((.1, .1), (.8, .1), (.8, .7), (.1, .7))]
    mode = {"status": "review_needed", "reason_codes": ["PRINT_EDGE_CONFIRMATION_REQUIRED"], "warp_quad": quad,
            "page_to_output": [[1, 0, -8], [0, 1, -6], [0, 0, 1]], "shape": {"width": 320, "height": 230}}
    lines = {"exposed_photograph": True, "stable_sides": 4, "model_sha256": sha256(manifest.with_name(MODEL))}
    source = "a" * 64
    correction = {"status": "completed", "untrimmed_path": str(path), "crop_modes": {"full_print": mode},
                  "orientation": {"decision": "advisory_preserve"}, "protected_regions": {"passed": True},
                  "quad_validation": {"local_scale_variation": 1.02}, "paper_line_refinement": lines,
                  "paper_line_receipt": crop_asset_receipt(mode, source, sha256(path))}
    photo = ExtractedPhoto(storage_path=str(path), geometry_valid=True, status=PhotoStatus.review_needed,
                           segmentation_confidence=.95, enhancement_applied={"correction": correction},
                           segmentation_mask={"source": "rf_detr_mask", "polygon": quad, "transformer_proposal_polygon": quad})

    def accepted(neighbors):
        return _supported_source_crop(photo, settings, page_hash=source, neighbor_quads=neighbors, transformer_verified=True)

    assert accepted([])
    assert not accepted([quad])
    mode["reason_codes"].append(MATCHING_FORM_PRINT)
    assert not accepted([])
    mode["reason_codes"].pop()
    lines["model_sha256"] = "0" * 64
    assert not accepted([])
    lines["model_sha256"] = sha256(manifest.with_name(MODEL))
    path.write_bytes(b"changed output")
    assert not accepted([])


def test_chromatic_source_receipt_checks_current_neighbors_warp_and_jpeg(tmp_path):
    from hashlib import sha256
    import cv2
    import numpy as np
    from app.config import Settings
    from app.models import ExtractedPhoto, PhotoStatus
    from app.pipeline.source_footprint import measure_source_footprint
    from app.services.library import _supported_source_crop

    page = np.full((251, 401, 3), (106, 157, 72), np.uint8)
    page[40:211, 60:341] = 235
    y, x = np.indices((151, 261))
    page[50:201, 70:331] = (110 + 70 * np.sin(x / 13 + y / 25))[:, :, None]
    path = str(tmp_path / "print.jpg")
    assert cv2.imwrite(path, page[40:211, 60:341])
    quad = [{"x": x/400, "y": y/250} for x, y in [(60, 40), (340, 40), (340, 210), (60, 210)]]
    mode = {"warp_quad": quad, "page_to_output": [[1, 0, -60], [0, 1, -40], [0, 0, 1]],
            "shape": {"width": 281, "height": 171}, "status": "review_needed", "reason_codes": ["PRINT_ASPECT_UNCERTAIN"]}
    page_sha = sha256(page.tobytes()).hexdigest()
    jpeg_sha = sha256(Path(path).read_bytes()).hexdigest()
    record = measure_source_footprint(page, mode, page_sha, jpeg_sha)
    assert record and record["chromatic_backing"]
    correction = {"status": "completed", "untrimmed_path": path, "crop_modes": {"full_print": mode}, "source_footprint": record,
                  "protected_regions": {"passed": True}, "orientation": {"decision": "advisory_preserve"},
                  "aspect_ratio_estimation": {"method": "projected_side_lengths"}, "quad_validation": {"local_scale_variation": 1.01}}
    mask = {"source": "chromatic_mount_boundary", "detector_source": "chromatic_mount", "polygon": quad}
    photo = ExtractedPhoto(storage_path=path, geometry_valid=True, status=PhotoStatus.review_needed,
                           segmentation_confidence=.7, enhancement_applied={"correction": correction}, segmentation_mask=mask)
    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost")

    def approved(*neighbors):
        return _supported_source_crop(photo, settings, page_hash=page_sha, neighbor_quads=list(neighbors))

    assert approved()
    assert not approved(quad) and not approved(None)
    mode["reason_codes"].append("POSSIBLE_CONTENT_CUTOFF")
    assert not approved()
    mode["reason_codes"].pop()
    mode["page_to_output"][0][2] += 4
    assert not approved()
    mode["page_to_output"][0][2] -= 4
    del correction["source_footprint"]
    assert not approved()
    correction["source_footprint"] = record
    assert cv2.imwrite(path, cv2.flip(page[40:211, 60:341], 1))
    assert not approved()


def test_chromatic_mount_requires_verified_raw_mask_optical_corners_and_the_same_export(tmp_path):
    from hashlib import sha256
    import cv2
    import numpy as np
    from app.config import Settings
    from app.models import ExtractedPhoto, PhotoStatus
    from app.pipeline.source_footprint import crop_asset_receipt
    from app.services.library import _supported_source_crop

    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost")
    path = tmp_path / "mounted.jpg"
    scene = cv2.resize(np.random.default_rng(17).integers(10, 245, (54, 92), dtype=np.uint8),
                       (195, 130), interpolation=cv2.INTER_CUBIC)
    assert cv2.imwrite(str(path), scene)
    source_hash, jpeg_hash = "c" * 64, sha256(path.read_bytes()).hexdigest()
    quad = [{"x": x, "y": y} for x, y in ((.05, .1), (.55, .1), (.55, .6), (.05, .6))]
    full = {"status": "review_needed", "reason_codes": ["PRINT_BOUNDARY_AMBIGUOUS"], "warp_quad": quad,
            "shape": {"width": 195, "height": 130}, "page_to_output": [[1, 0, -20], [0, 1, -26], [0, 0, 1]]}
    sides = {side: {"support": .90, "corner_support": .90, "ambiguous": False} for side in ("top", "right", "bottom", "left")}
    sides["left"]["corner_support"] = .52
    correction = {"status": "completed", "untrimmed_path": str(path), "crop_modes": {"full_print": full},
                  "quad_validation": {"local_scale_variation": 1.02}, "protected_regions": {"passed": True},
                  "boundary_refinement": sides, "transformer_crop_receipt": crop_asset_receipt(full, source_hash, jpeg_hash)}
    mask = {"source": "chromatic_mount_boundary", "detector_source": "chromatic_mount", "polygon": quad,
            "proposal_polygon": quad, "transformer_proposal_polygon": quad, "transformer_proposal_confidence": .95}
    photo = ExtractedPhoto(storage_path=str(path), geometry_valid=True, status=PhotoStatus.review_needed,
                           segmentation_confidence=.70, segmentation_mask=mask,
                           enhancement_applied={"correction": correction, "segmentation_review_reasons": ["chromatic_mount_boundary_needs_review"]})

    def eligible(*neighbors, verified=True):
        return _supported_source_crop(photo, settings, page_hash=source_hash, neighbor_quads=list(neighbors),
                                      transformer_verified=verified)

    assert eligible()
    assert not eligible(verified=False)
    shifted = [{**p, "x": p["x"] + .06} for p in quad]
    for field, altered in (("transformer_proposal_confidence", .89), ("transformer_proposal_confidence", None),
                           ("detector_source", "other"), ("proposal_polygon", shifted), ("transformer_proposal_polygon", shifted),
                           ("transformer_ownership_conflict", True)):
        photo.segmentation_mask = mask | {field: altered}
        assert not eligible()
    photo.segmentation_mask = mask
    # A nearby photo contains 5% of this crop. That material is enough to withhold a release via this route.
    neighbor = [{**p, "x": p["x"] + .475} for p in quad]
    assert not eligible(neighbor)
    assert eligible([{**p, "x": min(1, p["x"] + .55)} for p in quad])
    for field, altered in (("support", .79), ("corner_support", .65), ("ambiguous", True)):
        old = sides["top"][field]
        sides["top"][field] = altered
        assert not eligible()
        sides["top"][field] = old
    full["reason_codes"].append("PRINT_POSSIBLY_OCCLUDED")
    assert not eligible()
    full["reason_codes"].pop()
    correction["quad_validation"]["local_scale_variation"] = 1.2
    assert not eligible()
    correction["quad_validation"]["local_scale_variation"] = 1.02
    full["page_to_output"][0][2] += 3
    assert not eligible()
    full["page_to_output"][0][2] -= 3
    assert cv2.imwrite(str(path), cv2.flip(scene, 1))
    assert not eligible()


def test_missing_opposite_paper_rims_with_uncertain_image_geometry(tmp_path):
    import cv2
    import numpy as np
    from app.config import Settings
    from app.models import ExtractedPhoto, PhotoStatus
    from app.pipeline.perspective import _inner_crop_plan
    from app.services.library import _supported_source_crop

    settings = Settings(DATABASE_URL="sqlite+aiosqlite://", REDIS_URL="redis://localhost")
    y, x = np.mgrid[:250, :400]
    tones = 60 + .28 * y + (35 * np.sin(x / 12) + 14 * np.cos(x / 5 + y / 13)) * np.sin(np.pi * y / 249)
    scene = cv2.cvtColor(np.clip(tones, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    paper = cv2.copyMakeBorder(scene, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=(205, 215, 224))
    quad = [{"x": x, "y": y} for x, y in [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]]
    sides = {name: {"support": 1., "corner_support": 1.} for name in ("top", "right", "bottom", "left")}
    for name, crop, eligible in [
        ("whole", paper, True),
        ("opposite", paper[12:-12], False),
        ("rotated", cv2.rotate(paper[12:-12], cv2.ROTATE_90_CLOCKWISE), False),
        ("adjacent", paper[12:, 12:], True),
        ("single", paper[12:], True),
    ]:
        h, w = crop.shape[:2]
        _, trim, reasons = _inner_crop_plan(crop, np.eye(3), None, trim_border=True, page_width=w, page_height=h,
                                            page_regions=[], protect_regions=False, allow_wide_search=True)
        path = str(tmp_path / f"{name}.jpg")
        assert cv2.imwrite(path, crop)
        full = {"warp_quad": quad, "shape": {"width": w, "height": h}, "reason_codes": ["PRINT_CORNERS_UNCERTAIN"]}
        motif = {"status": "review_needed", "reason_codes": reasons}
        correction = {"status": "completed", "untrimmed_path": path, "crop_modes": {"full_print": full, "image_only": motif},
                      "boundary_refinement": sides, "protected_regions": {"passed": True}, "border_trim": trim}
        photo = ExtractedPhoto(storage_path=path, geometry_valid=True, status=PhotoStatus.review_needed,
                               segmentation_confidence=.99, enhancement_applied={"correction": correction},
                               segmentation_mask={"polygon": quad, "source": "yolo_seg_mask", "corroborated_print_polygon": quad})
        assert _supported_source_crop(photo, settings) is eligible, name
        if not eligible:
            assert reasons == ["IMAGE_BOUNDARY_UNCERTAIN"]
            motif["geometry_status"] = "ready"
            assert _supported_source_crop(photo, settings)
