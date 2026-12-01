from datetime import datetime, timedelta, timezone
import json
import os
import secrets
import time

from sqlalchemy import select

from app.core.auth import hash_api_key
from app.core.owner import OWNER_API, OWNER_COOKIE, SESSION_LABEL, provision
from app.database import get_session_factory
from app.models import ApiKey, ApiRole, Tenant


def test_source_export_has_unknown_revisions(tmp_path, monkeypatch):
    from app import build_version

    # Even an export unpacked inside another repository has no identifiable HEAD.
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(build_version, "__file__", str(tmp_path / "export/backend/app/build_version.py"))
    for name in ("GIT_COMMIT", "SOURCE_MODIFIED", "GITHUB_COMMIT", "GITHUB_BRANCH", "GITHUB_REPOSITORY"):
        monkeypatch.delenv(f"PHOSCA_{name}", raising=False)
    version = build_version.build_version("precise-crops-v30")
    assert version.pop("pipeline_version") == "precise-crops-v30"
    assert all(value is None for value in version.values())


def test_invalid_image_metadata_cannot_create_a_commit_link(monkeypatch):
    from app.build_version import build_version

    monkeypatch.setenv("PHOSCA_GIT_COMMIT", "unknown")
    monkeypatch.setenv("PHOSCA_SOURCE_MODIFIED", "false")
    monkeypatch.setenv("PHOSCA_GITHUB_COMMIT", "b" * 40)
    monkeypatch.setenv("PHOSCA_GITHUB_REPOSITORY", "example/../../untrusted")
    version = build_version("v30")
    assert version["git_commit"] is None and version["source_modified"] is None
    assert version["github_commit_url"] is None and version["github_commit"] is None


async def test_owner_only_session_and_revocation(client):
    status = OWNER_API + "/training"
    login = OWNER_API + "/session"
    assert (await client.get(status)).status_code == 401
    assert (await client.post("/api/v1/profile", json={"username": "admin"})).status_code == 200
    assert (await client.get(status)).status_code == 401
    async with get_session_factory()() as session, session.begin():
        tenant = Tenant(name="another installation tenant")
        session.add(tenant)
        await session.flush()
        session.add(ApiKey(tenant_id=tenant.id, label="owner", role=ApiRole.admin, key_hash=hash_api_key("tenant-key")))
    assert (await client.get(status, headers={"X-API-Key": "tenant-key"})).status_code == 401
    key = secrets.token_urlsafe(32)
    assert (await client.post(login, json={"key": key})).status_code == 401
    await provision(key)
    await provision(key)
    assert (await client.post(login, json={"key": "tenant-key"})).status_code == 401
    assert (await client.get(status, headers={"X-API-Key": key})).status_code == 401
    signed_in = await client.post(login, json={"key": key})
    assert signed_in.status_code == 204
    cookie = signed_in.headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie and f"Path={OWNER_API}" in cookie
    token = client.cookies[OWNER_COOKIE]
    assert key not in cookie and token != key
    view = await client.get(status)
    assert view.status_code == 200 and "no-store" in view.headers["cache-control"]
    assert (await client.get("/api/v1/profile", headers={"X-API-Key": token})).status_code == 403
    assert (await client.delete(login)).status_code == 204
    assert (await client.get(status, headers={"Cookie": f"{OWNER_COOKIE}={token}"})).status_code == 401
    assert (await client.post(login, json={"key": key})).status_code == 204
    async with get_session_factory()() as session, session.begin():
        active = await session.scalar(select(ApiKey).where(ApiKey.label == SESSION_LABEL))
        active.created_at = datetime.now(timezone.utc) - timedelta(hours=9)
    assert (await client.get(status)).status_code == 401


async def test_snapshot_offline_and_legacy_comparison(client, tmp_path, monkeypatch):
    from app.config import get_settings
    from app.services.trainer_monitor import TrainerMonitor
    monkeypatch.setenv("AUTO_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("PHOSCA_GIT_COMMIT", "a" * 40)
    monkeypatch.setenv("PHOSCA_SOURCE_MODIFIED", "true")
    monkeypatch.setenv("PHOSCA_GITHUB_REPOSITORY", "example/PhoSca")
    monkeypatch.setenv("PHOSCA_GITHUB_BRANCH", "main")
    monkeypatch.setenv("PHOSCA_GITHUB_COMMIT", "b" * 40)
    model = tmp_path.parent / (tmp_path.name + ".onnx")
    model.write_bytes(b"test model")
    monkeypatch.setenv("YOLO_MODEL_PATH", str(model))
    get_settings.cache_clear()
    key = secrets.token_urlsafe(32)
    await provision(key)
    assert (await client.post(OWNER_API + "/session", json={"key": key})).status_code == 204
    async def snapshot():
        return (await client.get(OWNER_API + "/training")).json()
    empty = await snapshot()
    assert empty["version"] == {
        "pipeline_version": get_settings().pipeline_version,
        "git_commit": "a" * 40,
        "source_modified": True,
        "github_branch": "main",
        "github_commit": "b" * 40,
        "github_commit_url": f"https://github.com/example/PhoSca/commit/{'b' * 40}",
    }
    assert empty["trainer"]["pending"] is None and not empty["trainer"]["online"] and not empty["batches"]
    monitor = TrainerMonitor(tmp_path, 25)
    monitor.update("training", pending=1, confirmed=2, epoch=3, epochs=30)
    heart = tmp_path / "trainer-heartbeat"
    heart.touch()
    metrics = {"missed": 2, "extra": 1, "duplicates": 0, "serious": 0}
    score = {"current": metrics, "candidate": {**metrics, "missed": 0}, "pages": 4,
             "expected_photos": 6, "better_pages": 2, "worse_pages": 0, "paths": ["private file"]}
    batch = {"run": "auto-historic", "decision": "promoted", "current": "c" * 64, "candidate": "d" * 64,
             "training": {"pages": 16, "held_out_pages": 4, "outlines": 32},
             "scores": {"customer": score, "reference": score}}
    (tmp_path / "state.json").write_text(json.dumps({"active": None, "seen": {"private identity": {}}, "last_batch": batch}))
    active = await snapshot()
    assert active["trainer"]["online"] and active["trainer"]["target"] == 25 and active["trainer"]["pending"] == 1
    assert active["trainer"]["confirmed"] == 2 and active["trainer"]["epoch"] == 3
    assert active["batches"][0]["scores"]["customer"]["candidate"]["missed"] == 0
    assert "private" not in json.dumps(active) and active["scanner"]["automatic"] is False
    os.utime(heart, (time.time() - 300,) * 2)
    assert not (await snapshot())["trainer"]["online"]
    (tmp_path / "trainer-status.json").write_text("broken")
    assert (await client.get(OWNER_API + "/training")).status_code == 503
