"""Tests for the experimental-bundle opt-in switch.

The per-bundle launcher contract used to be duplicated here, but it called
``_run_experimental_ct_bundle_cli``, which was consolidated into
``_run_supported_ct_bundle_cli`` in 90d46c0 without updating this file. The
contract itself is covered (over the same five model ids) by
``test_supported_ct_bundle_adapters.py``; keeping a second, broken copy only
looked like coverage.

What remains here is the logic unique to the experimental path: the opt-in
switch, which must be off unless explicitly enabled per process.
"""
from __future__ import annotations

import pytest

from ai_service.models.experimental_bundles import (
    experimental_bundle_testing_enabled,
    set_experimental_bundle_testing_enabled,
)

_ENV_KEY = "MEDVIEW_AI_ALLOW_UNVERIFIED_BUNDLE_INFERENCE"


@pytest.fixture(autouse=True)
def _reset_runtime_switch():
    """The runtime switch is process-global; never leak it between tests."""
    set_experimental_bundle_testing_enabled(False)
    yield
    set_experimental_bundle_testing_enabled(False)


def test_unverified_test_switch_is_explicit_and_off_by_default(monkeypatch):
    monkeypatch.delenv(_ENV_KEY, raising=False)
    assert experimental_bundle_testing_enabled() is False
    monkeypatch.setenv(_ENV_KEY, "1")
    assert experimental_bundle_testing_enabled() is True
    monkeypatch.setenv(_ENV_KEY, "true")
    assert experimental_bundle_testing_enabled() is True


def test_runtime_switch_toggles_and_is_off_until_set(monkeypatch):
    """The local UI toggle must only enable the path when explicitly switched on."""
    monkeypatch.delenv(_ENV_KEY, raising=False)
    # Off after the fixture reset: nothing enables inference implicitly.
    assert experimental_bundle_testing_enabled() is False

    assert set_experimental_bundle_testing_enabled(True) is True
    assert experimental_bundle_testing_enabled() is True

    assert set_experimental_bundle_testing_enabled(False) is False
    assert experimental_bundle_testing_enabled() is False


def test_runtime_switch_coerces_truthiness(monkeypatch):
    """A non-empty/odd value must not accidentally leave the switch on."""
    monkeypatch.delenv(_ENV_KEY, raising=False)
    set_experimental_bundle_testing_enabled(0)
    assert experimental_bundle_testing_enabled() is False
    set_experimental_bundle_testing_enabled("")  # type: ignore[arg-type]
    assert experimental_bundle_testing_enabled() is False


def test_environment_enable_does_not_require_runtime_switch(monkeypatch):
    """Either route may enable inference; the environment alone is sufficient."""
    monkeypatch.setenv(_ENV_KEY, "yes")
    assert experimental_bundle_testing_enabled() is True
    # ...and the runtime switch turning off must not override the environment.
    set_experimental_bundle_testing_enabled(False)
    assert experimental_bundle_testing_enabled() is True
