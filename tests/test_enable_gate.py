#!/usr/bin/env python3
"""
test_enable_gate.py — the patched backend must honour MANTHANQUANT_ENABLED.

Executes install_vllm_patch.IMPORT_BLOCK (the text injected into vLLM's
backend files) in a scratch namespace. A stub manthanquant.vllm_patch module
stands in for the real one so the test needs no torch or vLLM.

Run: python -m pytest tests/test_enable_gate.py
"""

import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import install_vllm_patch


def _exec_block(monkeypatch, tmp_path, enabled):
    monkeypatch.setenv("HOME", str(tmp_path))
    if enabled is None:
        monkeypatch.delenv("MANTHANQUANT_ENABLED", raising=False)
    else:
        monkeypatch.setenv("MANTHANQUANT_ENABLED", enabled)
    # Stub so the import succeeds whenever the gate lets it through.
    monkeypatch.setitem(sys.modules, "manthanquant.vllm_patch", types.ModuleType("manthanquant.vllm_patch"))
    ns = {"__name__": "fake_backend"}
    exec(install_vllm_patch.IMPORT_BLOCK, ns)
    return ns


def test_inactive_when_unset(monkeypatch, tmp_path):
    assert _exec_block(monkeypatch, tmp_path, None)["_MQ_ACTIVE"] is False


def test_inactive_when_zero(monkeypatch, tmp_path):
    assert _exec_block(monkeypatch, tmp_path, "0")["_MQ_ACTIVE"] is False


def test_active_when_one(monkeypatch, tmp_path):
    ns = _exec_block(monkeypatch, tmp_path, "1")
    assert ns["_MQ_ACTIVE"] is True
    assert (tmp_path / "logs" / "manthanquant_loaded.flag").exists()
