"""`experiments/release/151_reproduce.py` 的离线单测（比对口径、步骤依赖表、L2 锁）。

撰写者：develop agent（公开仓库导出）　时间：2026-10-22 19:20
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("r151", REPO / "experiments/release/151_reproduce.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def test_json_diff_exact_and_nan():
    assert R.json_diff({"a": [1.0, float("nan")]}, {"a": [1.0, float("nan")]}) == []
    d = R.json_diff({"a": 0.1 + 0.2}, {"a": 0.3})
    assert d and d[0].startswith("/a")                      # 逐位：0.30000000000000004 ≠ 0.3
    assert R.json_diff({"a": 1}, {"a": 1.0})                  # int 与 float 不混同


def test_strip_volatile_any_depth():
    o = {"meta": {"generated_at": "x", "runtime_sec": 3, "seed": 1}, "x": [{"时间": "t", "v": 2}]}
    assert R.strip_volatile(o) == {"meta": {"seed": 1}, "x": [{"v": 2}]}


def test_norm_bytes_strips_dates(tmp_path):
    a, b = tmp_path / "a.svg", tmp_path / "b.svg"
    a.write_bytes(b"<x><dc:date>2026-10-01T00:00</dc:date></x>")
    b.write_bytes(b"<x><dc:date>2026-10-22T12:00</dc:date></x>")
    assert R.norm_bytes(a) == R.norm_bytes(b)
    p, q = tmp_path / "a.pdf", tmp_path / "b.pdf"
    p.write_bytes(b"1 0 obj /CreationDate (D:20261001+08'00') endobj\nxref\n0 2\n0000000010 f\ntrailer")
    q.write_bytes(b"1 0 obj /CreationDate (D:19700101Z) endobj\nxref\n0 2\n0000000004 f\ntrailer")
    assert R.norm_bytes(p) == R.norm_bytes(q)
    q.write_bytes(b"1 0 obj /CreationDate (D:19700101Z) endobJ\nxref\n0 2\n0000000004 f\ntrailer")
    assert R.norm_bytes(p) != R.norm_bytes(q)              # 对象内容的差异仍能查出


def test_steps_dag_is_closed_and_acyclic():
    names = [s[0] for s in R.STEPS]
    assert len(names) == len(set(names))
    pos = {n: i for i, n in enumerate(names)}
    for n, _, _, deps in R.STEPS:
        for d in deps:
            assert d in pos, f"{n} 依赖未知步骤 {d}"
    seen, state = set(), {}

    def visit(n):
        assert state.get(n) != 1, f"环：{n}"
        if state.get(n) == 2:
            return
        state[n] = 1
        for d in next(s for s in R.STEPS if s[0] == n)[3]:
            visit(d)
        state[n] = 2
    for n in names:
        visit(n)


def test_steps_cover_36_released_json():
    outs = {o for s in R.STEPS for o in s[2]}
    assert len(outs) == 35                     # 36 份发布件中 116（HealthBench 附录）不在 L2 重算范围
    assert "116_hb_audit.json" not in outs


def test_lock_is_exclusive_and_steals_dead(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "LOCK", tmp_path / "lock.d")
    assert R.acquire_lock()
    (tmp_path / "lock.d" / "pid").write_text("999999")      # 不存在的 pid → 陈旧锁
    assert R.acquire_lock()
    assert (tmp_path / "lock.d" / "pid").read_text() == str(os.getpid())
    (tmp_path / "lock.d" / "pid").write_text(str(os.getppid()))   # 活进程持锁 → 放弃
    assert not R.acquire_lock()


def test_drop_path():
    o = {"a": {"b": {"c": 1, "d": 2}}, "x": 1}
    R.drop_path(o, "/a/b/c")
    R.drop_path(o, "/nope/z")
    assert o == {"a": {"b": {"d": 2}}, "x": 1}


def test_drop_path_wildcard():
    o = {"c": {"94": {"n_chars": 1, "identical": True}, "100": {"n_chars": 2, "identical": True}}}
    R.drop_path(o, "/c/*/n_chars")
    assert o == {"c": {"94": {"identical": True}, "100": {"identical": True}}}


def test_apply_tol_only_on_matching_paths():
    import re
    a = {"glmm": {"x": 1.0, "t": [2.0]}, "gee": {"x": 1.0}}
    b = {"glmm": {"x": 1.0 + 1e-6, "t": [2.0 + 1e-6]}, "gee": {"x": 1.0 + 1e-6}}
    n = R.apply_tol(a, b, re.compile(r"/glmm(/|$)"), 1e-4)
    assert n == 2 and b["glmm"] == a["glmm"] and R.json_diff(a, b) == ["/gee/x: 1.0 ≠ 1.000001"]
    b2 = {"glmm": {"x": 1.1, "t": [2.0]}, "gee": {"x": 1.0}}
    assert R.apply_tol(a, b2, re.compile(r"/glmm(/|$)"), 1e-4) == 0 and R.json_diff(a, b2)

def _scratch(monkeypatch, tmp_path):
    for attr in ("WORK", "LOGS", "LOCK", "STATE"):
        monkeypatch.setattr(R, attr, tmp_path / attr)
    monkeypatch.setattr(R, "ROOT", tmp_path / "reference")
    monkeypatch.setattr(R, "make_work", lambda: None)
    monkeypatch.setattr(R, "STEPS", [])


def test_fresh_foreground_logdir(monkeypatch, tmp_path):
    _scratch(monkeypatch, tmp_path)
    assert R.cmd_run(jobs=1, workers=1) == 0
    assert R.LOGS.is_dir()


def test_untouched_reference_is_never_a_recalculation(monkeypatch, tmp_path):
    _scratch(monkeypatch, tmp_path)
    R.LOGS.mkdir()
    name = "a.json"
    for base in (R.ROOT, R.WORK):
        (base / "results/analysis").mkdir(parents=True)
        (base / "results/analysis" / name).write_text("{}")
    step = ("demo", ["fake.py"], [name], [])
    R.STEPS.append(step)
    assert R.cmd_check(None) == 1
    from types import SimpleNamespace
    monkeypatch.setattr(R.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    R.run_step(step, 1)
    assert R.step_state("demo") == "failed"
    assert R.cmd_check(None) == 1
    target = R.WORK / "results/analysis" / name
    target.unlink()

    def recompute(*args, **kwargs):
        target.write_text("{}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(R.subprocess, "run", recompute)
    R.run_step(step, 1)
    assert R.cmd_check(None) == 0
    target.write_text("{ }")
    assert R.cmd_check(None) == 1
    target.unlink()
    assert R.cmd_check(None) == 1
    assert R.cmd_check([]) == 1
    assert R.cmd_check(["unknown"]) == 1
