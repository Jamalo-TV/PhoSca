from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

from PIL import Image, ImageDraw


async def test_training_choice_belongs_to_the_profile(client):
    profile = "/api/v1/profile"
    choice = profile + "/training"
    assert (await client.patch(choice, json={"enabled": True})).status_code == 401
    assert (await client.post(profile, json={"username": "Ada"})).json()["training_opt_in"] is None
    assert (await client.patch(choice, json={"enabled": "yes"})).status_code == 422
    assert (await client.patch(choice, json={"enabled": False})).json()["training_opt_in"] is False
    assert (await client.post(profile, json={"username": "Bea"})).json()["training_opt_in"] is None
    assert (await client.patch(choice, json={"enabled": True})).json()["training_opt_in"] is True
    assert (await client.post(profile, json={"username": "ada"})).json()["training_opt_in"] is False
    assert (await client.get(profile)).json()["training_opt_in"] is False
    assert "training_opt_in" not in (await client.post(profile, json={"username": "Local library"})).json()
    assert (await client.patch(choice, json={"enabled": True})).status_code == 403


async def test_only_currently_consented_whole_page_corrections_reach_training(client, tmp_path, monkeypatch):
    from app.config import get_settings
    from app.database import get_session_factory
    from app.models import ExtractedPhoto, Page, PageStatus, PhotoStatus
    from scripts.export_reviewed_dataset import _database_rows
    from scripts.export_reviewed_yolo_labels import export_album_labels

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "scripts"))
    from customer_training import add_confirmed_pages

    monkeypatch.setenv("ENABLE_PRECISE_PHOTO_CROPS", "false")
    get_settings.cache_clear()
    profile = "/api/v1/profile"
    await client.post(profile, json={"username": "Scanner owner"})
    image = Image.new("RGB", (160, 120), "#eeeeee")
    ImageDraw.Draw(image).rectangle((22, 25, 127, 96), fill="#52829d")
    content = BytesIO()
    image.save(content, format="PNG")
    album = (await client.post("/api/v1/library/quick-scans", files={
        "files": ("private-original.png", content.getvalue(), "image/png")
    })).json()["id"]
    url = "/api/v1/library/" + album
    page_id = (await client.get(url)).json()["pages"][0]["id"]
    async with get_session_factory()() as db:
        page = await db.get(Page, UUID(page_id))
        page.status = PageStatus.completed
        ids = []
        for x in (.01, .83):
            photo = ExtractedPhoto(page_id=page.id, album_id=page.album_id, storage_path=page.storage_path,
                                   bounding_box={"x1": x, "y1": .01, "x2": x + .11, "y2": .16},
                                   status=PhotoStatus.completed, geometry_valid=True)
            db.add(photo)
            await db.flush()
            ids.append(str(photo.id))
        await db.commit()

    async def collect(known=()):
        with TemporaryDirectory(dir=tmp_path) as folder:
            root = Path(folder)
            for part in ("images", "labels"):
                (root / part / "train").mkdir(parents=True)
            async with get_session_factory()() as session:
                counts = await add_confirmed_pages(session, root, set(known))
            labels = list((root / "labels/train").glob("*.txt"))
            if counts["pages"]:
                assert len(labels) == 1 and "private-original" not in labels[0].name
                with Image.open(next((root / "images/train").glob("*.jpg"))) as staged:
                    assert staged.size == (160, 120)
                    assert not staged.getexif()
            return counts["pages"], labels[0].read_text().splitlines() if labels else []

    async def confirm():
        view = (await client.get(url)).json()["pages"][0]
        response = await client.post(f"{url}/pages/{page_id}/check", json={"revision": view["revision"]})
        assert response.status_code == 200, response.text

    async def share(enabled):
        response = await client.patch(profile + "/training", json={"enabled": enabled})
        assert response.json()["training_opt_in"] is enabled

    def photo_url(photo_id):
        return "/api/v1/photos/" + photo_id

    assert (await client.delete(photo_url(ids[0]) + "?incorrect_outline=true")).status_code == 204
    await confirm()
    await share(True)
    assert await collect() == (0, [])
    await confirm()  # Confirming again cannot enroll an edit made before opt-in.
    assert await collect() == (0, [])

    missing_id = str(uuid4())
    box = {"x1": .13, "y1": .20, "x2": .80, "y2": .81}
    added = await client.put(f"/api/v1/pages/{page_id}/photos/{missing_id}", json={"bounding_box": box})
    assert added.status_code == 200, added.text
    assert (await client.get(url)).json()["pages"][0]["edits_to_confirm"]
    assert await collect() == (0, [])
    await confirm()
    await share(True)  # Retrying the same choice preserves the enrollment.
    count, labels = await collect()
    assert count == 1 and len(labels) == 2
    assert all(len(line.split()) == 9 for line in labels)
    assert await collect([sha256(content.getvalue()).hexdigest()]) == (0, [])

    db_url = get_settings().database_url
    assert not _database_rows(db_url, album)[0]
    assert not export_album_labels(album_id=album, database_url=db_url, output_dir=tmp_path/"legacy",
                                   require_review=False).pages_seen

    changed = await client.patch(photo_url(missing_id) + "/bounding-box", json={"bounding_box": {**box, "x1": .14}})
    assert changed.status_code == 200, changed.text
    assert await collect() == (0, [])
    await confirm()
    assert (await collect())[0] == 1
    await share(False)
    assert await collect() == (0, [])
    await share(True)
    await confirm()
    assert await collect() == (0, [])
    for photo_id in (ids[1], missing_id):
        assert (await client.delete(photo_url(photo_id) + "?incorrect_outline=true")).status_code == 204
    await confirm()
    assert await collect() == (1, [])
    # A real print removed from the gallery cannot become a background label.
    new_id = str(uuid4())
    assert (await client.put(f"/api/v1/pages/{page_id}/photos/{new_id}", json={"bounding_box": box})).status_code == 200
    assert (await client.delete(photo_url(new_id))).status_code == 204
    other_id = str(uuid4())
    assert (await client.put(f"/api/v1/pages/{page_id}/photos/{other_id}", json={"bounding_box": box})).status_code == 200
    await confirm()
    assert await collect() == (0, [])
    assert (await client.delete(f"{url}/pages/{page_id}")).status_code == 204
    assert await collect() == (0, [])
