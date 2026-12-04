import asyncio
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

from PIL import Image, ImageDraw
import pytest


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import auto_train
    return auto_train


@pytest.mark.parametrize("bundled", [True, False])
def test_seed_checkpoint_uses_packaged_or_custom_model_sidecars(trainer, tmp_path, monkeypatch, bundled):
    monkeypatch.chdir(tmp_path)
    registry = tmp_path / "models"
    model_dir = registry / "bundled" if bundled else tmp_path / "custom"
    model_dir.mkdir(parents=True)
    model = model_dir / ("yolov8-seg-album.onnx" if bundled else "custom.onnx")
    settings = SimpleNamespace(yolo_model_path=model, model_manifest_path=registry / "manifest.json")
    sidecars = registry if bundled else model_dir
    seed = sidecars / "yolo11n-seg.pt"
    seed.touch()
    assert trainer.seed_checkpoint(settings, "a" * 64, None) == seed
    run = tmp_path / "runs" / "best.pt"
    run.parent.mkdir()
    run.touch()
    (sidecars / model.with_suffix(".training.json").name).write_text(json.dumps({
        "onnx_sha256": "a" * 64, "best_checkpoint": str(run),
    }))
    assert trainer.seed_checkpoint(settings, "a" * 64, None) == run


def test_holdout_keeps_previous_pages_separate_and_prefers_whole_albums(trainer):
    def pages(albums):
        return [trainer.ConfirmedPage(UUID(int=i + 1), f"{i:064x}", album, "checked", "consent", "outline", Path("unused"))
                for i, album in enumerate(albums)]

    cohort = pages(["a"] * 8 + ["b"] * 8 + ["c"] * 4)
    held = trainer.holdout_pages(cohort, {})
    assert held == {p.digest for p in cohort if p.album == "c"}
    single = pages(["one album"] * 20)
    assert len(trainer.holdout_pages(single, {})) == 4
    seen = {p.digest: {"album": p.album, "holdout": p.digest in held} for p in cohort}
    later = pages(["re-uploaded elsewhere"] * 20 + ["one more album"] * 10)
    next_held = trainer.holdout_pages(later, seen)
    assert next_held & set(seen) == held
    assert trainer.holdout_pages(list(reversed(later)), seen) == next_held


def test_promotion_requires_better_detection_without_reference_regression(trainer):
    def score(old, new, better=2, worse=0):
        def errors(pair):
            return {"missed": pair[0], "extra": pair[1], "duplicates": 0, "serious": 0}
        return {"current": errors(old), "candidate": errors(new), "better_pages": better, "worse_pages": worse, "expected_photos": 6}
    reference = score((0, 0), (0, 0), 0)
    assert trainer.improves_detection(score((3, 1), (1, 1)), reference)
    assert trainer.improves_detection(score((1, 3), (1, 1)), reference)
    assert not trainer.improves_detection(score((3, 1), (3, 1)), reference)
    assert not trainer.improves_detection(score((3, 1), (0, 2)), reference)
    assert not trainer.improves_detection(score((3, 1), (1, 0), better=1), reference)
    assert not trainer.improves_detection(score((3, 1), (1, 0)), score((0, 0), (1, 0)))


def test_real_detector_switch_repeat_and_withdrawal(trainer, tmp_path, monkeypatch):
    onnx = pytest.importorskip("onnx")
    import numpy as np
    from app.config import configured_settings, get_settings
    from app.database import Base, dispose_engine, get_engine, get_session_factory
    from app.models import Album, ExtractedPhoto, Page, PageStatus, PhotoStatus, Tenant
    from app.services.library import describe_page
    from sqlalchemy import select

    label = "0 .25 .25 .75 .25 .75 .75 .25 .75\n"
    def picture(path, index):
        path.parent.mkdir(parents=True, exist_ok=True)
        im = Image.new("RGB", (96, 96), (180, 200, index))
        ImageDraw.Draw(im).rectangle((24, 24, 72, 72), fill=(20, 64, 75))
        im.save(path)
        return sha256(path.read_bytes()).hexdigest()

    def model(path, confidence):
        h = onnx.helper
        box = onnx.numpy_helper.from_array(np.array([[[.25, .25, .75, .75, confidence, 0]]], dtype=np.float32))
        graph = h.make_graph([h.make_node("Constant", [], ["boxes"], value=box)], "test-detector",
                             [h.make_tensor_value_info("image", onnx.TensorProto.FLOAT, [1, 3, 96, 96])],
                             [h.make_tensor_value_info("boxes", onnx.TensorProto.FLOAT, [1, 1, 6])])
        path.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 13)]), str(path))

    original = tmp_path / "models/scan.onnx"
    model(original, 0.)
    manifest = original.with_name("manifest.json")
    manifest.write_text(json.dumps({"models": {original.name: {"sha256": trainer.sha256(original), "license": "test",
                                                              "input": {"width": 96, "height": 96}}}}))
    root = tmp_path / "releases"
    root.mkdir()
    for k, v in {"DATABASE_URL": f"sqlite+aiosqlite:///{(tmp_path / 'db').as_posix()}", "REDIS_URL": "redis://localhost",
                 "YOLO_MODEL_PATH": original, "MODEL_MANIFEST_PATH": manifest, "AUTO_MODEL_DIR": root,
                 "ENABLE_PRECISE_PHOTO_CROPS": "false", "ENABLE_CLASSICAL_SEGMENTATION_FALLBACK": "false",
                 "ENABLE_PROTECTED_REGION_GUARD": "false"}.items():
        monkeypatch.setenv(k, str(v))
    get_settings.cache_clear()
    config = configured_settings()
    base, golden = tmp_path / "base", tmp_path / "golden"
    for i, split in enumerate(("train", "val")):
        picture(base / "images" / split / f"{split}.png", i)
        labels = base / "labels" / split
        labels.mkdir(parents=True)
        (labels / f"{split}.txt").write_text(label)
    picture(golden / "reference.png", 3)
    (golden / "labels").mkdir()
    (golden / "labels/reference.txt").write_text(label)
    yaml = base / "data.yaml"
    yaml.write_text("train: images/train\nval: images/val\nnc: 1\nnames: ['photo']\n")
    seed = tmp_path / "local.pt"
    seed.touch()
    options = SimpleNamespace(data=yaml, golden_dir=golden, project=tmp_path / "runs", min_pages=5, epochs=1, base_model=seed)

    async def seed_pages(offset, count):
        async with get_engine().begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with get_session_factory()() as session:
            tenant = await session.scalar(select(Tenant))
            if tenant is None:
                tenant = Tenant(name="phosca/local/test", training_opt_in=True, training_consent_id="a" * 32)
                session.add(tenant)
                await session.flush()
            album = Album(name="Fixture album", tenant_id=tenant.id)
            session.add(album)
            await session.flush()
            for i in range(offset, offset + count):
                source = tmp_path / "uploads" / f"{i}.png"
                digest = picture(source, i)
                page = Page(album_id=album.id, original_filename=source.name, storage_path=str(source), file_hash_sha256=digest,
                            training_edit_consent=tenant.training_consent_id, status=PageStatus.completed)
                session.add(page)
                await session.flush()
                photo = ExtractedPhoto(page_id=page.id, album_id=album.id, storage_path=str(source),
                                       bounding_box={"x1": .25, "y1": .25, "x2": .75, "y2": .75}, status=PhotoStatus.completed)
                session.add(photo)
                await session.flush()
                page.processing_metadata = {"customer_checked": describe_page(page, [photo], config)["revision"]}
            await session.commit()
        await dispose_engine()

    async def withdraw():
        async with get_session_factory()() as session:
            tenant = await session.scalar(select(Tenant))
            tenant.training_opt_in, tenant.training_consent_id = False, None
            await session.commit()
        await dispose_engine()

    async def reconfirm_same_outline():
        from datetime import datetime, timezone
        async with get_session_factory()() as session, session.begin():
            photo = await session.scalar(select(ExtractedPhoto).limit(1))
            page = await session.get(Page, photo.page_id)
            before = page.processing_metadata["customer_checked"]
            photo.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)
            await session.flush()
            revision = describe_page(page, [photo], config)["revision"]
            assert revision != before
            page.processing_metadata = {"customer_checked": revision}
        await dispose_engine()

    calls = []
    def train(args, dataset, counts, *, on_epoch):
        staged = list((dataset.parent / "images/train").glob("correction-*.jpg"))
        assert len(staged) == counts["pages"] and counts["held_out_pages"] >= 2
        assert not list((dataset.parent / "images/val").glob("correction-*"))
        calls.append(counts)
        on_epoch(1)
        status = json.loads((root / "trainer-status.json").read_bytes())
        assert status["phase"] == "training" and status["epoch"] == 1 and status["pending"] >= 5
        model(args.export, .98)
        if len(calls) == 3:
            asyncio.run(withdraw())
    monkeypatch.setattr(trainer, "train_and_export", train)

    def run():
        return trainer.run_batch(options, config, trainer.read_state(root))

    try:
        asyncio.run(seed_pages(10, 3))
        assert "Waiting" in run() and not calls
        old_scan = get_settings()
        asyncio.run(seed_pages(13, 2))
        assert run() == "promoted"
        release = get_settings().yolo_model_path
        assert release != original and release.is_file() and old_scan.yolo_model_path == original
        assert "Waiting" in run() and len(calls) == 1
        asyncio.run(reconfirm_same_outline())
        assert "(0/5 new pages)" in run() and len(calls) == 1
        asyncio.run(seed_pages(20, 5))
        assert run() == "kept_current" and get_settings().yolo_model_path == release
        assert "Waiting" in run() and len(calls) == 2
        asyncio.run(seed_pages(30, 5))
        assert run() == "discarded_changed_corrections" and len(trainer.read_state(root)["seen"]) == 10
        assert [r["decision"] for r in trainer.read_state(root)["recent_batches"]] == [
            "discarded_changed_corrections", "kept_current", "promoted",
        ]
        release.write_bytes(b"invalidated test release")
        assert get_settings().yolo_model_path == original
    finally:
        asyncio.run(dispose_engine())
        get_settings.cache_clear()
