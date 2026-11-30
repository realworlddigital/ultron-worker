from __future__ import annotations

import base64
import hashlib
import itertools
import json
import threading
from pathlib import Path
from typing import Any

import pytest

from ultron_worker.backbone import Backbone, BackboneError, BackboneUnavailable
from ultron_worker.config import Config
from ultron_worker.ollama import OllamaUnavailable
from ultron_worker.runner import Runner

# The task.local_job lifecycle the runner is built against (contract/task.local_job.md).
LOCAL_JOB_TRANSITIONS = {
    "backlog": ["dispatched", "cancelled"],
    "dispatched": ["in_progress", "backlog", "cancelled"],
    "in_progress": ["done", "needs_david", "cancelled"],
    "needs_david": ["dispatched", "done", "cancelled"],
}
MEDIA_ORGS = ("guild_hall", "gcs", "gea", "personal")  # record.media_asset's org enum
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


class FakeBackbone(Backbone):
    """In-memory backbone behind the real client (so the client's scope checks run)."""

    def __init__(self, cfg: Config) -> None:
        super().__init__(cfg)
        self.tasks: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []
        self.notes: list[tuple[str, dict[str, Any]]] = []
        self.transitions: list[tuple[str, str]] = []
        self.statuses: list[dict[str, Any]] = []
        self.sent: list[tuple[str, str]] = []
        self.timeouts: list[float] = []
        self.down = False
        self.me_actor = cfg.actor
        self._seq = itertools.count(1)
        self.media: dict[str, dict[str, Any]] = {}  # "<kind>:<id>" -> last body
        self.media_calls: list[tuple[str, str]] = []
        self.paused: set[str] = set()
        # apollo-backbone's transition_actors for the runner key: claim and close only
        self.runner_moves: set[tuple[str, str]] | None = None
        self.syncs: dict[str, dict[str, Any]] = {}
        self.assets: dict[str, dict[str, Any]] = {}  # mas_ id -> record doc (data + version)
        self.assets_down = False  # only the media-asset routes are unreachable
        self.asset_down_after: int | None = None  # ...after this many more asset calls
        self.asset_reject: set[str] = set()  # content hashes the backbone answers 422 for
        # record.media_asset.embedding as apollo-backbone's schema has it (a closed object)
        self.embedding_fields = {"model_id", "dims", "vector"}

    def add(
        self,
        tid: str,
        *,
        kind: str = "vision_tag",
        status: str = "dispatched",
        type_: str = "task.local_job",
        domain: str | None = None,
        executor: str = "local-ultron",
        **job: Any,
    ) -> dict[str, Any]:
        task = {
            "id": tid,
            "type": type_,
            "domain": domain or self.domain,
            "status": status,
            "created_at": f"2026-11-18T00:00:{next(self._seq):02d}+00:00",
            "data": {
                "title": f"title {tid}",
                "executor": executor,
                "job": {"kind": kind, "model": "llava:13b", "budget_minutes": 600, **job},
            },
        }
        self.tasks[tid] = task
        return task

    def _send(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None,
        body: dict[str, Any] | None,
        *,
        timeout: float = 30.0,
    ) -> Any:
        self.sent.append((method, path))
        self.timeouts.append(timeout)
        if self.down:
            raise BackboneUnavailable("connection refused")
        if path == "/me":
            return {"actor": {"id": self.me_actor, "kind": "agent"}}
        if path == "/tasks":
            p = params or {}
            return {
                "items": [
                    t
                    for t in self.tasks.values()
                    if t["domain"] == p.get("domain") and t["status"] == p.get("status")
                ]
            }
        parts = path.strip("/").split("/")
        if parts[0] == "tasks":
            task = self.tasks.get(parts[1])
            if task is None:
                raise BackboneError(404, "no such task")
            if len(parts) == 2:
                return task
            if parts[2] == "transition":
                to = (body or {})["to"]
                if to not in LOCAL_JOB_TRANSITIONS.get(task["status"], []):
                    raise BackboneError(422, f"{task['status']} -> {to} not allowed")
                if self.runner_moves is not None and (task["status"], to) not in self.runner_moves:
                    raise BackboneError(403, f"{task['status']} -> {to} is not the runner's move")
                task["status"] = to
                self.transitions.append((task["id"], to))
                return task
            if parts[2] == "notes":
                self.notes.append((task["id"], dict(body or {})))
                return {"id": f"n{len(self.notes)}"}
        if path == "/events":
            self.events.append(dict(body or {}))
            return {"id": f"e{len(self.events)}"}
        if path.startswith("/system/status/"):
            self.statuses.append(dict(body or {}))
            return {"ok": True}
        if parts[0] == "records" or parts[:2] == ["media", "assets"]:
            return self._asset(method, parts, body or {})
        if parts[0] == "media":
            return self._media(method, parts[1:], params, body or {})
        raise AssertionError(f"unexpected {method} {path}")

    def _asset(self, method: str, parts: list[str], body: dict[str, Any]) -> Any:
        """GET /records/mas_... and PUT /media/assets as the backbone's MediaCatalog does them."""
        if self.asset_down_after is not None:
            self.assets_down = self.asset_down_after <= 0
            self.asset_down_after -= 1
        if self.assets_down:
            raise BackboneUnavailable("media assets: connection reset")
        if method == "GET":
            doc = self.assets.get(parts[1])
            if doc is None:
                raise BackboneError(404, f"no records/{parts[1]}")
            return json.loads(json.dumps(doc))
        emb = body.get("embedding")
        if emb is not None and (not isinstance(emb, dict) or set(emb) - self.embedding_fields
                                or not {"model_id", "dims", "vector"} <= set(emb)):  # fmt: skip
            raise BackboneError(422, "record.media_asset invalid: embedding: Additional "
                                "properties are not allowed")  # fmt: skip
        if "parent_asset_id" in body:
            return self._clip(body)
        content_hash = body["content_hash"]
        if content_hash in self.asset_reject or body.get("org") not in MEDIA_ORGS:
            raise BackboneError(422, f"record.media_asset invalid: org={body.get('org')!r}")
        assert not body["locations"][0]["path"].startswith("/")
        aid = "mas_" + hashlib.sha256(content_hash.encode()).hexdigest()[:24]
        data = json.loads(json.dumps(body))
        data.setdefault("embedding", None)
        cur = self.assets.get(aid)
        if cur is None:
            data["provenance"]["ingested_by"] = self.actor
            self.assets[aid] = {"id": aid, "type": "record.media_asset", "version": 1, "data": data}
            return {"doc": self.assets[aid], "event_id": "e", "replayed": False}
        data["provenance"]["ingested_by"] = cur["data"]["provenance"]["ingested_by"]
        data["provenance"]["ingested_at"] = cur["data"]["provenance"]["ingested_at"]
        if data == cur["data"]:
            return {"doc": cur, "event_id": None, "replayed": True}
        cur.update(data=data, version=cur["version"] + 1)
        return {"doc": cur, "event_id": "e", "replayed": False}

    def _clip(self, body: dict[str, Any]) -> Any:
        """PUT /media/assets for a clip, as the backbone's clip contract (tsk_db23b53be4aa4333808c)
        has it: server-derived id from parent + range, org/kind = the parent's, rights null, no
        content_hash or locations, range inside the parent's duration."""
        parent = self.assets.get(body["parent_asset_id"])
        if parent is None:
            raise BackboneError(422, f"no parent asset {body['parent_asset_id']}")
        pdata = parent["data"]
        start, end = body["range_start_sec"], body["range_end_sec"]
        duration = (pdata.get("technical") or {}).get("duration_sec")
        problems = [
            "parent is a clip" if pdata.get("parent_asset_id") else "",
            "org differs from the parent" if body.get("org") != pdata.get("org") else "",
            "kind differs from the parent" if body.get("kind") != pdata.get("kind") else "",
            "rights must be null" if body.get("rights") is not None else "",
            "no content_hash/locations/rights_review/technical on a clip"
            if {"content_hash", "locations", "rights_review", "technical"} & set(body)
            else "",
            "no duration to clip" if not isinstance(duration, int | float) else "",
            "bad range" if not (0 <= start < end and end <= (duration or 0)) else "",
        ]
        if any(problems) or body.get("parent_asset_id") in self.asset_reject:
            raise BackboneError(422, f"clip invalid: {[p for p in problems if p]}")
        key = f"clip:{body['parent_asset_id']}:{start:.3f}:{end:.3f}"
        aid = "mas_" + hashlib.sha256(key.encode()).hexdigest()[:24]
        data = json.loads(json.dumps(body))
        inherited = {
            k: (pdata.get("technical") or {}).get(k) for k in ("width", "height", "codec", "fps")
        }
        data["technical"] = {**inherited, "duration_sec": round(end - start, 3), "size_bytes": None}
        data.setdefault("embedding", None)
        cur = self.assets.get(aid)
        if cur is None:
            data["provenance"]["ingested_by"] = self.actor
            self.assets[aid] = {"id": aid, "type": "record.media_asset", "version": 1, "data": data}
            return {"doc": self.assets[aid], "event_id": "e", "replayed": False}
        data["provenance"]["ingested_by"] = cur["data"]["provenance"]["ingested_by"]
        data["provenance"]["ingested_at"] = cur["data"]["provenance"]["ingested_at"]
        if data == cur["data"]:
            return {"doc": cur, "event_id": None, "replayed": True}
        cur.update(data=data, version=cur["version"] + 1)
        return {"doc": cur, "event_id": "e", "replayed": False}

    def _media(self, method: str, parts: list[str], params: Any, body: dict[str, Any]) -> Any:
        kind = parts[0]
        if kind == "inbox" and method == "GET":
            feeders = [
                {"data": {"feeder_id": k.split(":", 1)[1], **v,
                          "status": "paused" if k.split(":", 1)[1] in self.paused else "connected"}}
                for k, v in self.media.items() if k.startswith("feeders:")
            ]  # fmt: skip
            return {"feeders": feeders, "status": None, "items": []}
        if kind == "sync" and method == "GET":
            status = (params or {})["status"]
            return {"items": [c for c in self.syncs.values() if c["status"] == status]}
        if kind == "sync":
            cmd = self.syncs[parts[1]]
            self.media_calls.append((parts[2], parts[1]))
            if parts[2] == "ack":
                cmd["status"] = "acked"
                cmd["data"]["acked_by"] = self.actor
            else:
                cmd["status"] = "done" if body["ok"] else "failed"
                cmd["data"].update(items=body["items"], error=body["error"])
            return cmd
        if kind == "feeders" and len(parts) == 3:
            if f"feeders:{parts[1]}" not in self.media:
                raise BackboneError(404, f"no media feeder {parts[1]!r}")
            key = f"pull:{parts[1]}"
        else:
            key = f"{kind}:{parts[1]}"
        if kind == "ingest":
            sums = {
                k: sum(s[k] for s in body["sources"])
                for k in ("photos_waiting", "videos_waiting", "bytes_waiting")
            }
            assert sums == body["totals"]
        self.media_calls.append((kind if len(parts) < 3 else "pull", parts[1]))
        self.media[key] = {**self.media.get(key, {}), **body}
        return {"ok": True}

    def sync_command(self, cid: str, feeder_id: str, action: str = "rescan") -> None:
        self.syncs[cid] = {
            "id": cid,
            "status": "pending",
            "data": {"feeder_id": feeder_id, "action": action, "requested_by": "david"},
        }

    def actions(self, tid: str | None = None) -> list[str]:
        return [
            e["action"]
            for e in self.events
            if tid is None or (e.get("target") or {}).get("id") == tid
        ]


class FakeOllama:
    """Stands in for the local Ollama: records calls, can go down or call a hook per call."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.down = False
        self.hook: Any = None
        self.lock = threading.Lock()

    def generate(
        self,
        model: str,
        prompt: str,
        *,
        images: list[Path] | None = None,
        json_format: bool = False,
        options: dict[str, Any] | None = None,
    ) -> str:
        with self.lock:
            if self.down:
                raise OllamaUnavailable("ollama not reachable at http://127.0.0.1:11434")
            self.calls.append(
                {"model": model, "images": [str(i) for i in images or []], "prompt": prompt}
            )
            n = len(self.calls)
        if self.hook:
            self.hook(n)
        if images:
            name = Path(images[0]).stem
            return json.dumps({"caption": f"a photo {name}", "tags": [name, "Red", "red", "cat"]})
        return f"answer {n}"

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        with self.lock:
            if self.down:
                raise OllamaUnavailable("down")
            self.calls.append({"model": model, "texts": texts})
        if model == "nomic-embed-text:v1.5":
            return [bag_of_words(t) for t in texts]
        return [[0.1, 0.2, float(len(t))] for t in texts]

    def model_digest(self, model: str) -> str:
        if self.down:
            raise OllamaUnavailable("down")
        return "0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f"


def bag_of_words(text: str, dims: int = 768) -> list[float]:
    """A deterministic stand-in embedding: hashed word counts (shared words -> similar)."""
    import hashlib
    import re

    vec = [0.0] * dims
    for word in re.findall(r"[a-z]{3,}", text.lower()):
        if word in ("search", "document", "query"):
            continue
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % dims] += 1.0
    vec[0] += 0.01
    return vec


@pytest.fixture(autouse=True)
def _no_budget_grace(monkeypatch) -> None:
    monkeypatch.setattr("ultron_worker.runner.BUDGET_GRACE", 0)


@pytest.fixture
def library(tmp_path: Path) -> Path:
    lib = tmp_path / "library"
    (lib / "sub").mkdir(parents=True)
    for name in ("a.png", "b.png", "c.png", "sub/d.png", "sub/e.png"):
        (lib / name).write_bytes(PNG)
    (lib / "notes.txt").write_text("not an image")
    return lib


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    return Config(
        backbone_url="https://backbone.example",
        key="test-key",
        state_dir=tmp_path / "state",
        allowed_roots=(tmp_path,),
        poll_seconds=1,
        heartbeat_seconds=1,
        progress_seconds=0,
        max_attempts=3,
        gui_enabled=False,
        host_name="ultron-test",
    )


@pytest.fixture
def make(cfg: Config):
    """make(bb=None, ollama=None) -> (runner, bb, ollama); a second call with the same bb and
    ollama is a runner restart over the same state dir."""
    made: list[Runner] = []

    def _make(
        bb: FakeBackbone | None = None,
        ollama: FakeOllama | None = None,
        config: Config | None = None,
        background: bool = False,
    ):
        c = config or cfg
        bb = bb or FakeBackbone(c)
        ollama = ollama or FakeOllama()
        runner = Runner(c, backbone=bb, ollama=ollama, background=background)
        made.append(runner)
        return runner, bb, ollama

    yield _make
    for r in made:
        r.stop.set()
        r.store.close()
