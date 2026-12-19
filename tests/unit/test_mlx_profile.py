"""Unit tests for scripts/_inproc.py runtime binding inspection and
scripts/mlx_profile.py synchronized module & speculative phase tracers."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_{name}", _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_inproc = _load_script("_inproc")
mlx_profile = _load_script("mlx_profile")


@pytest.mark.unit
def test_collect_runtime_bindings_gathers_stamps_and_patches_generically():
    class _FakeCache:
        def trim(self, n):
            return n

    _FakeCache.trim._heylook_patch = "fake_cache_trim_v1"

    class _FakeHC:
        def __init__(self, rows):
            self._heylook_hc_verify_rows = rows
            self._heylook_pending_draft = object()  # scratch attr must be ignored

        def forward(self, x):
            return x

    class _FakeLM:
        def __init__(self):
            self._heylook_qwen4_runtime = True
            self.hc0 = _FakeHC(4)
            self.hc1 = _FakeHC(4)
            self.hc2 = _FakeHC(2)

        def make_cache(self):
            return [SimpleNamespace(caches=(_FakeCache(),))]

    class _FakeModel:
        def __init__(self):
            self.language_model = _FakeLM()
            self._heylook_vision_bound = True

        def named_modules(self):
            return [
                ("", self),
                ("language_model", self.language_model),
                ("language_model.layers.0.hc", self.language_model.hc0),
                ("language_model.layers.1.hc", self.language_model.hc1),
                ("language_model.layers.2.hc", self.language_model.hc2),
            ]

    class _FakeDraft:
        config = SimpleNamespace(block_size=2)
        default_runtime_block_size = 4

        def draft_block(self):
            pass

    _FakeDraft.draft_block._heylook_patch = "fake_draft_patch_v1"

    provider = SimpleNamespace(
        model=_FakeModel(),
        _draft=(_FakeDraft(), "mtp"),
        _apc=None,
        config={},
    )
    b = _inproc.collect_runtime_bindings(provider)
    assert b["model_class"] == "_FakeModel"
    assert b["lm_class"] == "_FakeLM"
    assert b["draft_class"] == "_FakeDraft"
    assert b["draft_kind"] == "mtp"
    assert b["draft_block_size"] == 4
    assert b["root_stamps"]["lm._heylook_qwen4_runtime"] is True
    assert b["root_stamps"]["model._heylook_vision_bound"] is True
    assert "_heylook_pending_draft" not in b["module_stamps"]
    assert b["module_stamps"] == {
        "_heylook_hc_verify_rows": {"2": 1, "4": 2},
    }
    assert "_FakeCache.trim=fake_cache_trim_v1" in b["patches"]
    assert "_FakeDraft.draft_block=fake_draft_patch_v1" in b["patches"]

    lines = _inproc.format_runtime_bindings(b)
    joined = "\n".join(lines)
    assert "block_size=4" in joined
    assert "_heylook_hc_verify_rows={2x1, 4x2}" in joined

    # Minimal/empty provider must not raise.
    empty = _inproc.collect_runtime_bindings(SimpleNamespace())
    assert empty["model_class"] is None
    assert empty["patches"] == []


@pytest.mark.unit
def test_module_tracer_tracks_nested_self_vs_inclusive_time_and_restores_classes():
    now = [0.0]

    def clock():
        return now[0]

    class _ChildRouter:
        def __call__(self, x):
            now[0] += 0.004  # 4 ms
            return x + 1

    class _ParentMoE:
        def __init__(self, child):
            self.router = child

        def __call__(self, x):
            now[0] += 0.002  # 2 ms before child
            y = self.router(x)
            now[0] += 0.003  # 3 ms after child -> 5 ms self, 9 ms inclusive
            return y

    class _UntrackedRouter(_ChildRouter):
        pass

    class _Root:
        def __init__(self):
            self.moe = _ParentMoE(_ChildRouter())

        def named_modules(self):
            return [
                ("", self),
                ("layers.0.moe", self.moe),
                ("layers.0.moe.router", self.moe.router),
            ]

    root = _Root()
    orig_parent_call = _ParentMoE.__call__
    orig_child_call = _ChildRouter.__call__
    phase = ["prefill"]

    with mlx_profile.ModuleTracer(
        [root],
        ["moe", "router"],
        phase_fn=lambda: phase[0],
        sync_fn=lambda _obj: None,
        clock=clock,
    ) as tracer:
        assert root.moe(1) == 2
        phase[0] = "decode"
        assert root.moe(2) == 3
        assert root.moe(3) == 4
        # Unmatched instance of same class must bypass tracing.
        stray = _ChildRouter()
        assert stray(10) == 11

    # Class __call__ restored cleanly on exit.
    assert _ParentMoE.__call__ is orig_parent_call
    assert _ChildRouter.__call__ is orig_child_call

    rows = {(r["phase"], r["class_name"]): r for r in tracer.summary()}
    assert rows[("prefill", "_ParentMoE")]["calls"] == 1
    assert rows[("prefill", "_ParentMoE")]["self_ms"] == pytest.approx(5.0)
    assert rows[("prefill", "_ParentMoE")]["inclusive_ms"] == pytest.approx(9.0)
    assert rows[("prefill", "_ChildRouter")]["self_ms"] == pytest.approx(4.0)

    assert rows[("decode", "_ParentMoE")]["calls"] == 2
    assert rows[("decode", "_ParentMoE")]["self_ms"] == pytest.approx(10.0)
    assert rows[("decode", "_ParentMoE")]["inclusive_ms"] == pytest.approx(18.0)
    assert rows[("decode", "_ChildRouter")]["calls"] == 2
    assert rows[("decode", "_ChildRouter")]["self_ms"] == pytest.approx(8.0)

    # Also restores on exception.
    with pytest.raises(RuntimeError):
        with mlx_profile.ModuleTracer([root], ["router"], sync_fn=lambda _o: None):
            raise RuntimeError("boom")
    assert _ChildRouter.__call__ is orig_child_call


@pytest.mark.unit
def test_spec_phase_tracer_times_all_phases_and_restores_hooks():
    now = [0.0]

    def clock():
        return now[0]

    class _FakeVerify:
        def commit(self):
            now[0] += 0.002  # 2 ms

    class _FakeMtpMod:
        @staticmethod
        def _mtp_verify_target():
            now[0] += 0.010  # 10 ms
            return _FakeVerify()

    class _FakeDraft:
        def draft_block(self):
            now[0] += 0.005  # 5 ms
            return [1, 2, 3]

        def accept_verified_tokens(self):
            now[0] += 0.001  # 1 ms

    class _FakeSession:
        def __init__(self, draft):
            self.draft = draft
            self.hidden = None

        def _walk(self):
            now[0] += 0.003  # 3 ms

        def step(self, accepted: int, drafted: int):
            self.draft.draft_block()
            v = _FakeMtpMod._mtp_verify_target()
            self._walk()
            self.draft.accept_verified_tokens()
            v.commit()
            now[0] += 0.004  # 4 ms residual ("other") -> 25 ms total/round
            return SimpleNamespace(accepted_count=accepted, drafted_count=drafted)

    draft = _FakeDraft()
    sess = _FakeSession(draft)
    orig_step = _FakeSession.step
    orig_walk = _FakeSession._walk
    orig_draft = _FakeDraft.draft_block
    orig_accept = _FakeDraft.accept_verified_tokens
    orig_verify = _FakeMtpMod._mtp_verify_target

    with mlx_profile.SpecPhaseTracer(
        draft,
        sync_fn=lambda _o: None,
        clock=clock,
        session_cls=_FakeSession,
        mtp_module=_FakeMtpMod,
    ) as tracer:
        sess.step(accepted=2, drafted=3)
        sess.step(accepted=1, drafted=3)

    assert _FakeSession.step is orig_step
    assert _FakeSession._walk is orig_walk
    assert _FakeDraft.draft_block is orig_draft
    assert _FakeDraft.accept_verified_tokens is orig_accept
    assert _FakeMtpMod._mtp_verify_target is orig_verify

    summary = tracer.summary()
    assert summary["rounds"] == 2
    assert summary["drafted_total"] == 6
    assert summary["accepted_total"] == 3
    assert summary["draft_accept_rate"] == pytest.approx(0.5)
    assert summary["accept_hist"] == {"1": 1, "2": 1}
    assert summary["ms_per_round"] == pytest.approx(25.0)
    assert summary["phases"]["draft_block"]["ms_per_round"] == pytest.approx(5.0)
    assert summary["phases"]["verify_target"]["ms_per_round"] == pytest.approx(10.0)
    assert summary["phases"]["walk_sample"]["ms_per_round"] == pytest.approx(3.0)
    assert summary["phases"]["draft_accept"]["ms_per_round"] == pytest.approx(1.0)
    assert summary["phases"]["verify_commit"]["ms_per_round"] == pytest.approx(2.0)
    assert summary["phases"]["other"]["ms_per_round"] == pytest.approx(4.0)


@pytest.mark.unit
def test_spec_phase_tracer_defaults_to_native_speculative_session(monkeypatch):
    from heylook_llm.providers.common import speculative_session

    called = []

    class _Verify:
        def commit(self):
            called.append("commit")

    def _fake_verify(*_args, **_kwargs):
        called.append("verify")
        return _Verify()

    monkeypatch.setattr(speculative_session, "mtp_verify_target", _fake_verify)

    class _StubDraft:
        pass

    with mlx_profile.SpecPhaseTracer(_StubDraft(), sync_fn=lambda _o: None) as tracer:
        assert speculative_session.mtp_verify_target is not _fake_verify
        v = speculative_session.mtp_verify_target()
        v.commit()
    assert speculative_session.mtp_verify_target is _fake_verify
    assert called == ["verify", "commit"]
    assert tracer.totals_s["verify_target"] >= 0.0
    assert tracer.totals_s["verify_commit"] >= 0.0


@pytest.mark.unit
def test_collect_mx_arrays_handles_cyclic_containers_and_nn_modules():
    import mlx.core as mx
    import mlx.nn as nn

    class _ToyMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = mx.zeros((4,))

    cyclic: list = []
    cyclic.append(cyclic)
    arr = mx.ones((2,))
    got = mlx_profile.collect_mx_arrays((_ToyMod(), cyclic, {"a": arr}))
    assert len(got) == 1 and got[0] is arr


@pytest.mark.unit
def test_collect_runtime_bindings_reports_native_gdn_env_toggle(monkeypatch):
    monkeypatch.setenv("HEYLOOK_NATIVE_GDN", "off")
    provider = SimpleNamespace(model=SimpleNamespace(), _draft=None, _apc=None, config={})
    b_off = _inproc.collect_runtime_bindings(provider)
    assert b_off["root_stamps"]["runtime.native_gdn_enabled"] is False

    monkeypatch.setenv("HEYLOOK_NATIVE_GDN", "on")
    b_on = _inproc.collect_runtime_bindings(provider)
    assert b_on["root_stamps"]["runtime.native_gdn_enabled"] is True

    # Empty provider stays clean even when GDN modules are in sys.modules.
    empty = _inproc.collect_runtime_bindings(SimpleNamespace())
    assert empty["patches"] == []
    assert empty["root_stamps"] == {}

