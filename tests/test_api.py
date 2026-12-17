"""Service contracts and real Gloo integration. No network dataset download."""

import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from resilientml.api.app import create_app
from resilientml.api.schemas import Settings
from resilientml.api.storage import directory
from resilientml.api.stream import Tail, page
from resilientml.config import dump, load
from resilientml.records import layout, read

API = "/api/v1"
JOBS = API + "/jobs"


@pytest.fixture
def settings(tmp_path):
    c = load("configs/cpu_demo.yaml", hardware=False)
    corpus = tmp_path / "input.txt"
    corpus.write_text("To be, or not to be, that is the question.\n" * 3000)
    c.dataset.path = str(corpus)
    c.training.max_steps = 160
    c.checkpointing.interval = 20
    c.scheduler.warmup = 10
    (tmp_path / "cpu_demo.yaml").write_text(dump(c))
    return Settings(home=tmp_path / "service", configs=tmp_path, runtime=100, requests=2000)


def wait(client, url, states, seconds=60):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        row = client.get(url).json()
        if row["state"] in states:
            return row
        assert row["state"] not in ("FAILED", "STOPPED", "COMPLETED"), row
        time.sleep(0.1)
    pytest.fail(str(row))


def test_contract(settings):
    with TestClient(create_app(settings)) as client:
        assert client.get("/docs").status_code == 200
        assert len(client.get("/openapi.json").json()["paths"]) == 14
        for path in ("health", "ready", "system/resources"):
            assert client.get(API + "/" + path).status_code == 200
        assert client.get(JOBS).json() == []
        for body in (
            {"world_size": 0},
            {"world_size": 3},
            {"world_size": True},
            {"profile": "../file"},
            {"args": "ls"},
            {"dataset": "https://example.org"},
            {"pid": 42},
            {"env": {}},
            {"device": "cuda", "profile": "quick"},
        ):
            r = client.post(JOBS, json=body)
            assert r.status_code in (403, 422) and "error" in r.json()
        assert client.get(JOBS + "/..%2Fsecret/metrics").status_code in (404, 422)
        assert client.get(JOBS + "/" + "a" * 32).status_code == 404
        assert client.get(JOBS + "?limit=201").status_code == 422
        for body in (
            {"type": "hang"},
            {"type": "checkpoint_corruption", "rank": 1},
            {"type": "straggler", "duration_seconds": 11},
            {"type": "worker_crash", "pid": 2},
        ):
            assert client.post(JOBS + "/" + "b" * 32 + "/faults", json=body).status_code == 422
        with pytest.raises(BlockingIOError), TestClient(create_app(settings)):
            pytest.fail("Second owner acquired lease")


def test_security(settings):
    settings.token = "test-only"
    settings.requests = 3
    with TestClient(create_app(settings)) as client:
        assert client.post(JOBS, json={}).status_code == 401
        client.headers["Authorization"] = "Bearer test-only"
        assert (
            client.post(JOBS, json={}, headers={"origin": "https://other.invalid"}).status_code
            == 403
        )
        assert client.post(JOBS, json={"unknown": 1}).status_code == 422
        assert client.get(JOBS).status_code == 429


def test_partial(settings):
    root = settings.home / "runs" / uuid4().hex
    layout(root)
    tail = Tail(root, 2)
    path = root / "metrics/rank_0.jsonl"
    path.write_bytes(b'{"timestamp":"1"}\n{"time')
    assert tail.advance() == 1
    with path.open("ab") as out:
        out.write(b'stamp":"2"}\n')
    assert Tail(root, 2).advance() == 2
    assert page(root, 2, 1, 1)[0]["payload"]["timestamp"] == "2"
    link = root.parent / uuid4().hex
    link.symlink_to(root)
    with pytest.raises(ValueError):
        directory(settings.home, link.name)


def test_limits_restart(settings):
    settings.disk_mb = 1
    with TestClient(create_app(settings)) as client:
        (settings.home / "full").write_bytes(b"a" * 1024**2)
        assert client.post(JOBS, json={}).status_code == 507
    settings.disk_mb = 100
    settings.runtime = 1
    with TestClient(create_app(settings)) as client:
        with ThreadPoolExecutor(2) as pool:
            responses = list(pool.map(lambda _: client.post(JOBS, json={}), range(2)))
        assert sorted(r.status_code for r in responses) == [202, 409]
        uid = next(r.json()["id"] for r in responses if r.status_code == 202)
        row = wait(client, JOBS + "/" + uid, {"FAILED"})
        assert row["reason"] == "Runtime exceeded" and row["exit_code"] is not None
    with sqlite3.connect(settings.home / "jobs.sqlite3") as db:
        db.execute("UPDATE jobs SET state='RUNNING',finished=NULL,exit_code=NULL")
    with TestClient(create_app(settings)) as client:
        row = client.get(JOBS + "/" + uid).json()
        assert row["state"] == "FAILED" and row["finished"]
        settings.retain = 1
        assert client.post(JOBS, json={}).status_code == 202
        assert client.get(JOBS + "/" + uid).status_code == 404
    with TestClient(create_app(settings)) as client:
        assert client.get(JOBS).json()[0]["state"] == "STOPPED"


def test_stop(settings):
    with TestClient(create_app(settings)) as client:
        uid = client.post(JOBS, json={}).json()["id"]
        url = JOBS + "/" + uid
        wait(client, url, {"RUNNING"})
        assert client.post(url + "/stop").status_code == 202
        assert client.post(url + "/stop").status_code == 409
        assert client.post(url + "/checkpoint").status_code == 409
        assert wait(client, url, {"STOPPED"})["exit_code"] == 130
        assert client.get(url + "/commands").json()[0]["status"] == "completed"
        for h in (settings.home / "runs" / uid / "heartbeats").glob("*.json"):
            assert not Path("/proc", str(read(h)["pid"])).exists()


def test_real_recovery(settings):
    settings.sockets = 1
    with TestClient(create_app(settings)) as client:
        result = client.post(JOBS, json={})
        assert result.status_code == 202
        job = result.json()
        assert job["state"] == "QUEUED" and job["config"]["world_size"] == 2
        uid = job["id"]
        url = JOBS + "/" + uid
        ws = "/ws/v1/jobs/" + uid
        assert client.post(url + "/checkpoint").status_code == 409
        with client.websocket_connect(ws) as socket:
            assert socket.receive_json()["type"] == "SNAPSHOT"
            with pytest.raises(WebSocketDisconnect), client.websocket_connect(ws):
                pytest.fail("Socket cap bypassed")
            wait(client, url, {"RUNNING"})
            assert (
                client.post(url + "/faults", json={"rank": 2, "type": "worker_crash"}).status_code
                == 422
            )
            chk = client.post(url + "/checkpoint")
            assert chk.status_code == 202 and chk.json()["status"] == "pending"
            while (msg := socket.receive_json())["type"] != "METRIC":
                assert msg["type"] != "TERMINAL"
            assert msg["payload"]["tokens_per_second"] > 0 and msg["payload"]["world_size"] == 2
            cursor = msg["sequence"]
        with client.websocket_connect(ws + f"?after={cursor}") as socket:
            assert socket.receive_json()["sequence"] == cursor
            assert socket.receive_json()["sequence"] == cursor + 1
            time.sleep(1.1)
            assert client.get(url + "/checkpoints").json()
            assert len(client.get(url + "/workers").json()) == 2
            spec = {"type": "worker_crash", "rank": 1, "command_id": uuid4().hex}
            cmd = client.post(url + "/faults", json=spec)
            assert cmd.status_code == 202, cmd.text
            assert client.post(url + "/faults", json=spec).json()["id"] == cmd.json()["id"]
            assert client.post(url + "/faults", json=dict(spec, rank=0)).status_code == 409
            assert client.post(url + "/faults", json={"type": "worker_crash"}).status_code in (
                409,
                429,
            )
            kinds = set()
            while True:
                msg = socket.receive_json()
                kinds.add(msg["type"])
                if msg["type"] == "TERMINAL":
                    break
            assert {
                "FAULT_INJECTED",
                "WORKER_FAILED",
                "CHECKPOINT_RESTORED",
                "RECOVERY_COMPLETED",
                "JOB_COMPLETED",
            } <= kinds
            assert msg["payload"]["summary"]["successful_recoveries"] == 1
        job = client.get(url).json()
        assert job["state"] == "COMPLETED" and job["exit_code"] == 0 and job["generation"] == 1
        assert {r["rank"] for r in client.get(url + "/metrics?limit=100").json()} == {0, 1}
        assert any(
            e["event_type"] == "RECOVERY_COMPLETED"
            for e in client.get(url + "/events?limit=200").json()
        )
        assert [r["status"] for r in client.get(url + "/commands").json()] == [
            "completed",
            "completed",
        ]
    with TestClient(create_app(settings)) as client:
        assert client.get(url + "/summary").json()["last_step"] == 160
        assert client.get(url).json() == job
        with client.websocket_connect(ws + f"?after={cursor}") as socket:
            assert socket.receive_json()["type"] == "SNAPSHOT"
            assert socket.receive_json()["sequence"] == cursor + 1


def test_restart_reaps_owned_process(settings):
    """Simulate a crash leaving a new-session descendant and an unfinished row."""
    import os
    import subprocess
    import sys

    from resilientml.records import utc

    uid, owner = uuid4().hex, uuid4().hex
    with TestClient(create_app(settings)):
        pass
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        env=dict(os.environ, RML_OWNER=owner),
        start_new_session=True,
    )
    try:
        with sqlite3.connect(settings.home / "jobs.sqlite3") as db:
            db.execute(
                "INSERT INTO jobs (id,config,state,created,owner,artifact_dir) VALUES (?,?,?,?,?,?)",
                (uid, '{"world_size":2}', "RUNNING", utc(), owner, "runs/" + uid),
            )
        with TestClient(create_app(settings)) as client:
            assert child.wait(timeout=3) == -9
            job = client.get(JOBS + "/" + uid).json()
            assert job["state"] == "FAILED" and job["reason"] == "Backend restarted"
            assert not client.get(API + "/system/resources").json()["busy"]
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_active_shutdown(settings):
    with TestClient(create_app(settings)) as client:
        uid = client.post(JOBS, json={}).json()["id"]
        url = JOBS + "/" + uid
        wait(client, url, {"RUNNING"})
        assert client.post(url + "/checkpoint", json={"path": "/tmp/a"}).status_code == 422
        assert (
            client.post(
                url + "/faults", json={"type": "straggler", "duration_seconds": 0.25}
            ).status_code
            == 202
        )
    with TestClient(create_app(settings)) as client:
        assert client.get(url).json()["state"] == "STOPPED"
        assert client.get(url + "/commands").json()[0]["spec"]["type"] == "stop"
