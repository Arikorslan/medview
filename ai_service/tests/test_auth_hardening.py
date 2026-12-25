"""Regression tests for finding S2 (round 4).

S2 had two halves:
  * the HTTP middleware and the WebSocket route compared the auth token with a
    plain ``!=`` (a timing oracle on the matching prefix),
  * ``MEDVIEW_AI_ALLOW_REMOTE`` plus an empty ``MEDVIEW_AI_TOKEN`` silently
    produced an unauthenticated service reachable from the network.

These tests pin the constant-time comparison, prove the comparison is actually
used by both transports, and prove the remote-without-token case is refused
unless it is opted into explicitly.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from ai_service.config import ServiceConfig, load_config
from ai_service.main import create_app
from ai_service.security import tokens_match

TOKEN = "correct-horse-battery-staple"


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    """Isolate the service from the real ~/.medview_ai directory."""
    target = tmp_path / "service-data"
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(target))
    monkeypatch.delenv("MEDVIEW_AI_ALLOW_REMOTE", raising=False)
    monkeypatch.delenv("MEDVIEW_AI_ALLOW_UNAUTHENTICATED_REMOTE", raising=False)
    monkeypatch.setenv("MEDVIEW_AI_HOST", "127.0.0.1")
    return target


# --------------------------------------------------------------------------
# the comparison primitive
# --------------------------------------------------------------------------


def test_tokens_match_accepts_exact_match_and_rejects_everything_else():
    assert tokens_match(TOKEN, TOKEN) is True
    assert tokens_match(TOKEN[:-1], TOKEN) is False          # prefix
    assert tokens_match(TOKEN[1:], TOKEN) is False           # suffix
    assert tokens_match("", TOKEN) is False                  # missing
    assert tokens_match(TOKEN.upper(), TOKEN) is False       # case matters


def test_tokens_match_treats_unconfigured_token_as_no_match():
    """An empty configured token must never authenticate anybody.

    ``hmac.compare_digest("", "")`` is True, so the "no token configured, auth
    disabled" decision has to be made by the caller; this helper must not
    accidentally bless an empty credential.
    """
    assert tokens_match("", "") is False
    assert tokens_match("anything", "") is False


def test_tokens_match_does_not_raise_on_non_ascii():
    """``hmac.compare_digest`` rejects non-ASCII str; the wrapper must not."""
    non_ascii = "tökén-ünicode-Ω"
    assert tokens_match(non_ascii, non_ascii) is True
    assert tokens_match(non_ascii + "x", non_ascii) is False
    assert tokens_match(None, non_ascii) is False  # defensive, not a crash


# --------------------------------------------------------------------------
# the HTTP transport uses it
# --------------------------------------------------------------------------


def _client(data_dir, token: str | None = TOKEN) -> TestClient:
    if token is None:
        import os

        os.environ.pop("MEDVIEW_AI_TOKEN", None)
    else:
        import os

        os.environ["MEDVIEW_AI_TOKEN"] = token
    return TestClient(create_app())


def test_http_requires_token_when_configured(data_dir, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_TOKEN", TOKEN)
    client = TestClient(create_app())

    assert client.get("/api/v1/system").status_code == 401
    assert client.get("/api/v1/system", headers={"X-MedView-AI-Token": "nope"}).status_code == 401
    # a correct prefix of the right length must still be rejected
    prefix_only = TOKEN[:-1] + "X"
    assert (
        client.get("/api/v1/system", headers={"X-MedView-AI-Token": prefix_only}).status_code
        == 401
    )
    assert (
        client.get("/api/v1/system", headers={"X-MedView-AI-Token": TOKEN}).status_code == 200
    )


def test_http_allows_health_without_token(data_dir, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_TOKEN", TOKEN)
    client = TestClient(create_app())
    assert client.get("/api/v1/health").status_code == 200


def test_http_open_when_no_token_configured(data_dir, monkeypatch):
    monkeypatch.delenv("MEDVIEW_AI_TOKEN", raising=False)
    client = TestClient(create_app())
    assert client.get("/api/v1/system").status_code == 200


# --------------------------------------------------------------------------
# the WebSocket transport uses it (it bypasses the HTTP middleware entirely)
# --------------------------------------------------------------------------


def test_websocket_rejects_bad_token(data_dir, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_TOKEN", TOKEN)
    client = TestClient(create_app())

    with pytest.raises(WebSocketDisconnect) as excinfo:
        with client.websocket_connect("/api/v1/ws/jobs/does-not-exist") as ws:
            ws.receive_json()
    assert excinfo.value.code == 4401


def test_websocket_rejects_bad_query_token(data_dir, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_TOKEN", TOKEN)
    client = TestClient(create_app())

    with pytest.raises(WebSocketDisconnect) as excinfo:
        with client.websocket_connect("/api/v1/ws/jobs/x?token=wrong") as ws:
            ws.receive_json()
    assert excinfo.value.code == 4401


def test_websocket_accepts_good_token_and_reports_unknown_job(data_dir, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_TOKEN", TOKEN)
    client = TestClient(create_app())

    with client.websocket_connect("/api/v1/ws/jobs/missing", headers={"X-MedView-AI-Token": TOKEN}) as ws:
        payload = ws.receive_json()
    assert payload["error"] == "Job not found"
    assert payload["job_id"] == "missing"


# --------------------------------------------------------------------------
# remote bind without a token is refused unless explicitly allowed
# --------------------------------------------------------------------------


def test_remote_host_without_token_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("MEDVIEW_AI_HOST", "0.0.0.0")
    monkeypatch.setenv("MEDVIEW_AI_ALLOW_REMOTE", "1")
    monkeypatch.delenv("MEDVIEW_AI_TOKEN", raising=False)

    with pytest.raises(ValueError) as excinfo:
        load_config()
    message = str(excinfo.value)
    assert "0.0.0.0" in message
    assert "MEDVIEW_AI_TOKEN" in message
    assert "MEDVIEW_AI_ALLOW_UNAUTHENTICATED_REMOTE" in message


def test_remote_host_with_token_is_fine(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("MEDVIEW_AI_HOST", "0.0.0.0")
    monkeypatch.setenv("MEDVIEW_AI_ALLOW_REMOTE", "1")
    monkeypatch.setenv("MEDVIEW_AI_TOKEN", TOKEN)

    cfg = load_config()
    assert cfg.host == "0.0.0.0"
    assert cfg.auth_token == TOKEN


def test_remote_host_unauthenticated_is_allowed_when_opted_in(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("MEDVIEW_AI_HOST", "0.0.0.0")
    monkeypatch.setenv("MEDVIEW_AI_ALLOW_REMOTE", "1")
    monkeypatch.setenv("MEDVIEW_AI_ALLOW_UNAUTHENTICATED_REMOTE", "1")
    monkeypatch.delenv("MEDVIEW_AI_TOKEN", raising=False)

    cfg = load_config()
    assert cfg.host == "0.0.0.0"
    assert cfg.allow_unauthenticated_remote is True


def test_localhost_without_token_is_still_fine(tmp_path, monkeypatch):
    """The default configuration must keep working for ordinary users."""
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.delenv("MEDVIEW_AI_HOST", raising=False)
    monkeypatch.delenv("MEDVIEW_AI_ALLOW_REMOTE", raising=False)
    monkeypatch.delenv("MEDVIEW_AI_TOKEN", raising=False)

    cfg = load_config()
    assert cfg.host == "127.0.0.1"


def test_loopback_spellings_are_recognised(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("MEDVIEW_AI_ALLOW_REMOTE", "1")
    monkeypatch.delenv("MEDVIEW_AI_TOKEN", raising=False)
    for host in ("localhost", "::1"):
        monkeypatch.setenv("MEDVIEW_AI_HOST", host)
        assert load_config().host == host


def test_remote_defaults_to_loopback_when_allow_remote_is_unset(tmp_path, monkeypatch):
    """Without the opt-in the host is rewritten to loopback, so no error."""
    monkeypatch.setenv("MEDVIEW_AI_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("MEDVIEW_AI_HOST", "0.0.0.0")
    monkeypatch.delenv("MEDVIEW_AI_ALLOW_REMOTE", raising=False)
    monkeypatch.delenv("MEDVIEW_AI_TOKEN", raising=False)

    cfg = load_config()
    assert cfg.host == "127.0.0.1"


def test_default_config_object_has_the_new_field():
    assert ServiceConfig().allow_unauthenticated_remote is False


# --------------------------------------------------------------------------
# structural pin: the timing-safe helper is what the transports actually call
# --------------------------------------------------------------------------


def test_transports_compare_tokens_with_the_constant_time_helper():
    """A timing oracle cannot be observed in a unit test, so pin the source.

    If somebody reverts ``tokens_match`` back to ``provided != token`` the
    behaviour tests above would still pass - only the timing side channel comes
    back. This check keeps the call sites honest.
    """
    import ast
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    sources = {
        "main.py": repo / "ai_service" / "main.py",
        "ws.py": repo / "ai_service" / "api" / "routes" / "ws.py",
    }
    for name, path in sources.items():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "tokens_match"
        ]
        assert calls, f"{name} no longer calls tokens_match()"

        bad_compares = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Compare)
            and any(isinstance(op, (ast.NotEq, ast.Eq)) for op in node.ops)
            and any(
                isinstance(side, ast.Name) and side.id in {"provided", "auth_token", "token"}
                for side in [node.left, *node.comparators]
            )
        ]
        assert not bad_compares, f"{name} still compares tokens with an equality operator"
