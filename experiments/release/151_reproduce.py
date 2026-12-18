#!/usr/bin/env python3
"""三档复现的统一入口（公开仓库 rubric-as-a-variable 内运行；离线，0 次模型调用）。

撰写者：develop agent（公开仓库导出）　时间：2026-10-22 19:05
工单：openspec/changes/public-release/export-private-preview.md

子命令（仓库根目录运行）
    prepare                 解压 results/judge/**/results.jsonl.gz → 同目录 results.jsonl（分析脚本读未压缩件）
    l1 [--check]            fig_paper.py --all + export_paper_tables.py → checks/l1/；--check 与 figures/、paper_tables/ 逐字节比对
                            （svg 去 <dc:date>、pdf 去 /CreationDate 后比对）
    l2 launch [--jobs N]    在 checks/l2/work/（仓库数据的独立副本）里按依赖顺序重跑各分析脚本的 compute 阶段；
                            进程归 tmux 会话持有（≥ 30 分钟）；断点续跑（已完成的步骤有 done 标记即跳过）、
                            mkdir 原子锁（存 pid，持锁进程活着就退出、已死则夺锁）、发射前清孤儿
    l2 run [--jobs N]       （launch 在 tmux 里调用的实际执行体；也可前台直接跑）
    l2 status               各步骤完成 / 失败 / 进行中
    l2 check [--only X]     work 副本里重算的 json 与 results/analysis/ 发布件比对：去掉易变键（generated_at、runtime_*、
                            时间戳）后逐位一致才算通过
退出码：0 = 通过 / 已发射；1 = 有差异或失败。
"""
from __future__ import annotations

import argparse
import errno
import gzip
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
CHECKS = ROOT / "checks"
L2 = CHECKS / "l2"
WORK = L2 / "work"
TMUX = "rav_l2"

# ------------------------------------------------------------------ L2 步骤：(名字, 命令参数, 产出 json, 依赖)
A = "experiments/analysis/"
STEPS = [
    ("46", [A + "46_mixed_effects.py", "--human", "results/human/rubric_sensitivity_g1g8_final.jsonl", "--tag", "_g1g8"],
     ["46_mixed_effects_g1g8.json"], []),
    ("87", [A + "87_circularity_bound.py"], ["87_circularity_bound_g1g8.json"], []),
    ("93", [A + "93_invariance.py"], ["93_invariance_v12.json"], []),
    ("94", [A + "94_fidelity.py"], ["94_fidelity_v12_w1234.json"], []),
    ("94p", [A + "94_fidelity.py", "--export-points"], ["94_fidelity_v12_w1234_points.json"], ["94"]),
    ("102", [A + "102_judge_instability.py", "--stage", "compute"], ["102_judge_instability.json"], ["93"]),
    ("103", [A + "103_rubric_audit.py", "--stage", "compute"], ["103_rubric_audit.json"], []),
    ("108", [A + "108_ranking_shift.py", "--stage", "compute"], [], []),
    ("108h", [A + "108_ranking_shift.py", "--stage", "holm-cov"], ["108_ranking_shift.json"], ["108"]),
    ("125", [A + "125_exclusion_rates.py"], ["125_exclusion_rates.json"], []),
    ("98", [A + "98_three_layer.py", "--stage", "compute"], ["98_three_layer_g1g8.json"], []),
    ("100", [A + "100_four_layer.py", "--stage", "compute"], ["100_four_layer_g1g8.json"], ["94", "98"]),
    ("101", [A + "101_human_instability.py", "--stage", "compute"], ["101_human_instability.json"], ["94", "98"]),
    ("124", [A + "124_review_price_pool.py"], ["124_review_price_pool.json"], ["46", "98"]),
    ("97", [A + "97_report_f11.py", "--stage", "report", "--out", "checks_l2_97_report.html"],
     ["97_f11_stats_g1g8.json"], ["46", "98", "124", "125"]),
    ("104", [A + "104_identifiability_sim.py", "--stage", "compute"], ["104_identifiability.json"], ["94", "100"]),
    ("118", [A + "118_m0_human.py", "--stage", "compute"], ["118_m0_human.json"], ["100", "101", "102"]),
    ("121", [A + "121_prompt_robustness.py", "--stage", "compute"], ["121_prompt_robustness.json"], ["94", "102"]),
    ("122", [A + "122_binarization_floor.py"], ["122_binarization_floor.json"], ["100"]),
    ("123", [A + "123_review_select_pools.py"], ["123_review_select_pools.json"], ["118"]),
    ("126", [A + "126_review_invariance_jitter.py"], ["126_review_invariance_jitter.json"], ["93", "101", "102"]),
    ("127", [A + "127_review_minor.py"], ["127_review_minor.json"], ["100", "104"]),
    ("132", [A + "132_floor_reference_compare.py", "--stage", "compute"], ["132_floor_reference_compare.json"],
     ["100", "122"]),
    ("133", [A + "133_prompt_inc_dejitter.py", "--stage", "compute"], ["133_prompt_inc_dejitter.json"], ["121", "126"]),
    ("134", [A + "134_coerror_null_sigma0.py"], ["134_coerror_null_sigma0.json"], ["100", "122"]),
    ("135", [A + "135_floor_decomp.py"], ["135_floor_decomp.json"], ["122", "132", "134"]),
    ("136", [A + "136_review_r2_misc.py", "--stage", "compute"],
     ["136_review_r2_misc.json", "136_n8/121_prompt_robustness__universe240.json",
      "136_n8/126_review_invariance_jitter__universe240.json", "136_n8/118_m0_human__universe240.json",
      "136_n8/123_review_select_pools__universe240.json"],
     ["101", "118", "121", "123", "126", "133", "134", "135"]),
    ("137", [A + "137_majority_calibrated_null.py", "--stage", "compute"], ["137_majority_calibrated_null.json"],
     ["98", "134", "135"]),
    ("138", ["@chunked", A + "138_majority_kcurve_null3.py"], ["138_majority_kcurve_null3.json"], ["137"]),
    ("141", ["@chunked", A + "141_shape_free_null_bounds.py"], ["141_shape_free_null_bounds.json"], ["138"]),
    ("140", [A + "140_rank_anchor_human.py", "--stage", "compute"], ["140_rank_anchor_human.json"], ["108h", "97"]),
    ("143", [A + "143_stability_a02_sensitivity.py", "--stage", "compute"], ["143_stability_a02_sensitivity.json"],
     ["94", "100", "101", "136"]),
]
#: 已知且有原因的差异（比对时剔除该子树并单列说明）：46 的 A4 策略消融把 noisefloor 臂全部 12 个模型目录合并，
#: 其中 3 个面板外 judge 的判定按用户决定不发布 → 公开仓库只能在 9 个面板 judge 上重算这一节
KNOWN_DIFF = {"46_mixed_effects_g1g8.json": {"/ablations/A4_strategy_temp_k":
                                             "A4 合并了 3 个面板外 judge 的 noisefloor 判定（未发布）"},
              "143_stability_a02_sensitivity.json": {"/default_check/*/n_chars":
                                                     "核对件的 json 文本字符数，含路径串；公开仓库的路径比私有工作区短一级目录"
                                                     "（同节 identical 字段仍逐位比对）"},
              # 141 的再降比例 1 − D9/D5 用比值分支定界（Dinkelbach），带墙钟上限（RATIO_LIMIT = 400 s）且未收敛（status "limit"）：
              # 停下时探索了多少结点取决于机器负载，严格界一侧因此随运行而变。可行例子（primal 与 lo / hi 的可行一侧）、
              # status 仍逐位比对；论文表 E1g 只用 primal（"比值分支定界未收敛，只报可行例子"）
              "141_shape_free_null_bounds.json": {"/bounds/*/drop|sup/hi": "比值分支定界未收敛、受墙钟上限截停的严格上界（论文不用）",
                                                  "/bounds/*/drop|inf/lo": "比值分支定界未收敛、受墙钟上限截停的严格下界（论文不用）"}}
#: 已知的数值非确定性（容差内视为一致，单列计数）：46 的 GLMM 用 statsmodels BinomialBayesMixedGLM.fit_vb，
#: 变分优化不逐位可复现（46 脚本头注释已记录：同一代码两次运行在 glmm / null_model 块相对差 < 1e-4）；GLM / GEE / bootstrap 仍逐位比对
#: 同属 fit_vb 非确定性的优化器状态标志：不计入不一致，但逐条打印"警告"（回报里须写明）
KNOWN_FLAG = {"46_mixed_effects_g1g8.json": re.compile(r"/glmm/vb_success$")}
KNOWN_TOL = {"46_mixed_effects_g1g8.json": (re.compile(r"/(glmm|null_model)(/|$)|_glmm(\[\d+\])?$"), 1e-4)}
#: 比对时去掉的易变键（任意深度）
VOLATILE = {"generated_at", "runtime_sec", "runtime_assemble_sec", "runtime_s", "seconds", "sec", "时间", "generated", "revised_r4", "carried_from"}


# ================================================================== prepare
def judge_gz(base: Path = ROOT) -> List[Path]:
    return sorted(p for p in (base / "results/judge").rglob("results.jsonl.gz") if not p.name.startswith("._"))


def cmd_prepare(base: Path = ROOT) -> int:
    """解压判定件（已解压且更新的跳过）。"""
    n = 0
    for gz in judge_gz(base):
        out = gz.with_suffix("")
        if out.exists() and out.stat().st_mtime >= gz.stat().st_mtime:
            continue
        tmp = out.with_name(out.name + ".tmp")
        with gzip.open(gz, "rb") as fi, open(tmp, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        os.replace(tmp, out)
        n += 1
    print(f"[prepare] 解压 {n} 个，共 {len(judge_gz(base))} 个判定件")
    return 0


# ================================================================== 比对
_SVG_DATE = re.compile(rb"<dc:date>[^<]*</dc:date>")
_PDF_DATE = re.compile(rb"/CreationDate \(D:[^)]*\)")
_PDF_XREF = re.compile(rb"\nxref\n.*\Z", re.S)


def norm_bytes(p: Path) -> bytes:
    """比对前去时间戳：svg 的 <dc:date>；pdf 的 /CreationDate 与其后的 xref 表 / trailer（日期串长度随时区变，
    xref 里的字节偏移跟着变；对象内容本身仍逐字节比对）。"""
    b = p.read_bytes()
    if p.suffix == ".svg":
        return _SVG_DATE.sub(b"<dc:date></dc:date>", b)
    if p.suffix == ".pdf":
        return _PDF_XREF.sub(b"", _PDF_DATE.sub(b"/CreationDate ()", b))
    return b


def strip_volatile(o):
    if isinstance(o, dict):
        return {k: strip_volatile(v) for k, v in o.items() if k not in VOLATILE}
    if isinstance(o, list):
        return [strip_volatile(x) for x in o]
    return o


def json_diff(a, b, path: str = "", out: Optional[list] = None, limit: int = 20) -> list:
    """逐位比较（float 也要求完全相等；NaN 与 NaN 视为相等）。返回前 limit 处差异路径。"""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: 只在{'新' if k in b else '旧'}侧")
            else:
                json_diff(a[k], b[k], f"{path}/{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: 长度 {len(a)} ≠ {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            json_diff(x, y, f"{path}[{i}]", out, limit)
    elif isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        pass
    elif type(a) is not type(b) or a != b:
        out.append(f"{path}: {str(a)[:60]} ≠ {str(b)[:60]}")
    return out


def drop_path(o, path: str) -> None:
    """删掉 o 里 /a/b/c 指向的子树（`*` 匹配任意键；不存在则什么也不做）。"""
    *head, last = [x for x in path.split("/") if x]
    nodes = [o]
    for k in head:
        nxt = []
        for n in nodes:
            if isinstance(n, dict):
                nxt += list(n.values()) if k == "*" else ([n[k]] if k in n else [])
        nodes = nxt
    for n in nodes:
        if isinstance(n, dict):
            n.pop(last, None)


def apply_tol(a, b, rx, rel: float, path: str = "") -> int:
    """路径匹配 rx 且两侧都是数、相对差 ≤ rel 的叶子：把 b 置为 a（视为一致），返回被容差吸收的叶子数。"""
    n = 0
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in b:
                if isinstance(a[k], (int, float)) and isinstance(b[k], (int, float)) and not isinstance(a[k], bool) \
                        and a[k] != b[k] and rx.search(f"{path}/{k}") \
                        and abs(a[k] - b[k]) <= rel * max(abs(a[k]), abs(b[k])):
                    b[k] = a[k]
                    n += 1
                else:
                    n += apply_tol(a[k], b[k], rx, rel, f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        for i, (x, y) in enumerate(zip(a, b)):
            if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool) \
                    and x != y and rx.search(f"{path}[{i}]") and abs(x - y) <= rel * max(abs(x), abs(y)):
                b[i] = x
                n += 1
            else:
                n += apply_tol(x, y, rx, rel, f"{path}[{i}]")
    return n


def load_json_any(p: Path):
    return json.loads(p.read_text(encoding="utf-8"), parse_constant=lambda c: float(c))


# ================================================================== L1
def cmd_l1(check: bool) -> int:
    out = CHECKS / "l1"
    shutil.rmtree(out, ignore_errors=True)
    env = dict(os.environ)
    for args in ([ROOT / "experiments/figures/fig_paper.py", "--all", "--out", out / "figures"],
                 [ROOT / "experiments/figures/export_paper_tables.py", "--out", out / "paper_tables"]):
        r = subprocess.run([PY, *map(str, args)], cwd=ROOT, env=env)
        if r.returncode:
            return r.returncode
    if not check:
        return 0
    bad, n = [], 0
    for sub in ("figures", "paper_tables"):
        names = {p.name for d in (ROOT / sub, out / sub) for p in d.iterdir()
                 if p.is_file() and not p.name.startswith(".") and p.name != "README.md"}   # README 为手写说明
        for nm in sorted(names):
            ref, new = ROOT / sub / nm, out / sub / nm
            n += 1
            if not (ref.exists() and new.exists()) or norm_bytes(new) != norm_bytes(ref):
                bad.append(f"{sub}/{nm}")
    print(f"[l1] {n} 个文件比对，不一致 {len(bad)}：{bad}")
    return 1 if bad else 0


# ================================================================== L2：工作副本、锁、清孤儿
STATE = L2 / "state"
LOGS = L2 / "logs"
LOCK = L2 / "lock.d"
COPY_SKIP = {"checks", ".git", ".venv", "__pycache__", ".pytest_cache"}


def make_work() -> None:
    """仓库 → checks/l2/work/ 的独立副本（已存在则只补缺失文件；判定件须先 prepare）。
    用 copyfile（不保留 mtime）：步骤完成以"产出 mtime 晚于步骤开始"判定，副本里的发布件不会被误当成新产出。"""
    for src in ROOT.rglob("*"):
        rel = src.relative_to(ROOT)
        if rel.parts and (rel.parts[0] in COPY_SKIP or any(p in COPY_SKIP or p.startswith("._") for p in rel.parts)):
            continue
        if src.is_dir() or src.suffix == ".gz":
            continue
        dst = WORK / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError as e:
        return e.errno == errno.EPERM
    return True


def acquire_lock() -> bool:
    """mkdir 原子锁：成功即持锁；已存在时读 pid —— 活着就放弃，已死则夺锁。"""
    for _ in range(2):
        try:
            LOCK.mkdir(parents=True)
            (LOCK / "pid").write_text(str(os.getpid()))
            return True
        except FileExistsError:
            try:
                pid = int((LOCK / "pid").read_text().strip())
            except (OSError, ValueError):
                pid = -1
            if pid > 0 and pid != os.getpid() and pid_alive(pid):
                print(f"[l2] 已有活进程 pid={pid} 持锁，退出")
                return False
            shutil.rmtree(LOCK, ignore_errors=True)       # 陈旧锁 → 夺锁
    return False


def kill_orphans() -> List[int]:
    """清孤儿：本仓库 work 副本下的分析进程与残留的 l2 run 进程（按命令行里的绝对路径匹配，不误杀别的仓库）。"""
    me = os.getpid()
    out = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True).stdout
    pats = [str(WORK / "experiments"), f"{Path(__file__).resolve()} l2 run"]
    killed = []
    for line in out.splitlines():
        pid_s, _, cmd = line.strip().partition(" ")
        if pid_s.isdigit() and int(pid_s) != me and any(p in cmd for p in pats):
            try:
                os.kill(int(pid_s), signal.SIGTERM)
                killed.append(int(pid_s))
            except OSError:
                pass
    return killed


def cmd_launch(jobs: int, workers: int) -> int:
    """发射：清孤儿 + 清陈旧锁 → tmux 会话持有 `l2 run`（harness 只负责发射与轮询日志）。"""
    subprocess.run(["tmux", "kill-session", "-t", TMUX], capture_output=True)
    k = kill_orphans()
    if LOCK.exists():
        try:
            pid = int((LOCK / "pid").read_text().strip())
        except (OSError, ValueError):
            pid = -1
        if not (pid > 0 and pid_alive(pid)):
            shutil.rmtree(LOCK, ignore_errors=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    cmd = (f"cd {ROOT} && {PY} {Path(__file__).resolve()} l2 run --jobs {jobs} --workers {workers} "
           f">> {LOGS / 'run.log'} 2>&1")
    subprocess.run(["tmux", "new-session", "-d", "-s", TMUX, cmd], check=True)
    print(f"[l2] 清孤儿 {len(k)} 个；tmux 会话 {TMUX} 已发射；日志 {LOGS / 'run.log'}；轮询：151_reproduce.py l2 status")
    return 0


# ================================================================== L2：执行
def _tmux_name(script: Path) -> str:
    m = re.search(r'^TMUX = "([^"]+)"', script.read_text(encoding="utf-8"), re.M)
    return m.group(1) if m else ""


def run_chunked(script: Path, log, workers: int) -> int:
    """分块脚本（138 / 141）：launch（自带清孤儿、清锁、tmux 起 worker）→ 轮询 status → 全部块完成后 assemble。"""
    env = {**os.environ}
    r = subprocess.run([PY, str(script), "--stage", "launch", "--workers", str(workers)], cwd=WORK, env=env,
                       stdout=log, stderr=subprocess.STDOUT)
    if r.returncode:
        return r.returncode
    name = _tmux_name(script)
    while True:
        time.sleep(30)
        st = subprocess.run([PY, str(script), "--stage", "status"], cwd=WORK, capture_output=True, text=True).stdout
        m = re.search(r"完成 (\d+) / (\d+)", st)
        if m and m.group(1) == m.group(2):
            break
        alive = subprocess.run(["tmux", "has-session", "-t", name], capture_output=True).returncode == 0
        if not alive:
            log.write(f"[chunked] worker 会话 {name} 已退出但未完成：{st.strip()}\n".encode())
            return 3
    return subprocess.run([PY, str(script), "--stage", "assemble"], cwd=WORK, stdout=log,
                          stderr=subprocess.STDOUT).returncode


def step_state(name: str) -> str:
    for s in ("done", "failed", "running"):
        if (STATE / f"{name}.{s}").exists():
            return s
    return "todo"


def _set_state(name: str, s: str, info: dict) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    for x in ("done", "failed", "running"):
        (STATE / f"{name}.{x}").unlink(missing_ok=True)
    (STATE / f"{name}.{s}").write_text(json.dumps(info, ensure_ascii=False))


def run_step(step: tuple, workers: int) -> None:
    """单步（在子进程里跑）：产出全部晚于开始时间才算完成（脚本可能读自己上一次的产出，故不预先删除）。"""
    name, args, outs, _ = step
    # make_work also copies the reference files. Record their metadata before each step.
    targets = {o: WORK / "results/analysis" / o for o in outs}
    previous = {o: p.stat().st_mtime_ns if p.exists() else None for o, p in targets.items()}
    t0 = time.time()
    _set_state(name, "running", {"pid": os.getpid(), "start": t0})
    with open(LOGS / f"{name}.log", "ab") as log:
        log.write(f"\n===== {time.strftime('%F %T')} {' '.join(args)}\n".encode())
        log.flush()
        if args[0] == "@chunked":
            rc = run_chunked(WORK / args[1], log, workers)
        else:
            rest = [str(WORK / x) if x.endswith(".html") else x for x in args[1:]]   # 报告输出落在 work 副本内
            rc = subprocess.run([PY, str(WORK / args[0]), *rest], cwd=WORK, stdout=log,
                                stderr=subprocess.STDOUT).returncode
    fresh = [o for o, path in targets.items() if path.is_file()
             and path.stat().st_mtime_ns != previous[o] and path.stat().st_mtime >= t0 - 1]
    digests = {o: hashlib.sha256(targets[o].read_bytes()).hexdigest() for o in fresh}
    ok = rc == 0 and len(fresh) == len(outs)
    _set_state(name, "done" if ok else "failed", {"rc": rc, "sec": round(time.time() - t0, 1),
                                                 "fresh": fresh, "sha256": digests,
                                                 "missing": sorted(set(outs) - set(fresh))})


def cmd_run(jobs: int, workers: int) -> int:
    if not acquire_lock():
        return 0
    try:
        LOGS.mkdir(parents=True, exist_ok=True)  # foreground run also needs step logs
        make_work()
        print(f"[l2 {time.strftime('%T')}] work 副本就绪：{WORK}", flush=True)
        for s in STEPS:                                   # 上次中断留下的 running → 重跑
            if step_state(s[0]) == "running":
                _set_state(s[0], "failed", {"rc": "interrupted"})
            if step_state(s[0]) == "failed":
                (STATE / f"{s[0]}.failed").unlink()
        procs: Dict[str, subprocess.Popen] = {}
        while True:
            for n, p in list(procs.items()):
                if p.poll() is not None:
                    if p.returncode or step_state(n) not in ("done", "failed"):
                        _set_state(n, "failed", {"rc": p.returncode, "error": "incomplete child"})
                    del procs[n]
                    print(f"[l2 {time.strftime('%T')}] {n} → {step_state(n)}", flush=True)
            st = {s[0]: step_state(s[0]) for s in STEPS}
            ready = [s for s in STEPS if st[s[0]] == "todo" and s[0] not in procs
                     and all(st[d] == "done" for d in s[3])]
            blocked = [s for s in STEPS if st[s[0]] == "todo" and any(st[d] == "failed" for d in s[3])]
            for s in blocked:
                _set_state(s[0], "failed", {"rc": "upstream_failed"})
            while ready and len(procs) < jobs:
                s = ready.pop(0)
                procs[s[0]] = subprocess.Popen([PY, str(Path(__file__).resolve()), "l2", "_step", s[0],
                                                "--workers", str(workers)], cwd=ROOT)
                print(f"[l2 {time.strftime('%T')}] 发射 {s[0]}", flush=True)
            if not procs and not ready:
                break
            time.sleep(5)
        st = {s[0]: step_state(s[0]) for s in STEPS}
        print(f"[l2 {time.strftime('%T')}] 结束：done {sum(v == 'done' for v in st.values())} / {len(STEPS)}；"
              f"failed {[k for k, v in st.items() if v == 'failed']}", flush=True)
        return 0 if all(v == "done" for v in st.values()) else 1
    finally:
        shutil.rmtree(LOCK, ignore_errors=True)


def cmd_status() -> int:
    for name, args, outs, deps in STEPS:
        s = step_state(name)
        info = (STATE / f"{name}.{s}").read_text() if s != "todo" else ""
        print(f"{name:>5}  {s:8} {info[:160]}")
    return 0


def cmd_check(only: Optional[List[str]]) -> int:
    names = {step[0] for step in STEPS}
    if only is not None and (not only or not set(only) <= names):
        print("[l2 check] --only 需要至少一个已登记的步骤编号")
        return 1
    if only and not any(outs for name, _, outs, _ in STEPS if name in only):
        print("[l2 check] 所选步骤没有独立检查目标。108 的最终文件请选 108h")
        return 1
    # 新建工作区会复制发布的 JSON。开始数值比较前，先确认真实重算已完成。
    invalid = []
    for name, _, outs, _ in STEPS:
        if only and name not in only:
            continue
        try:
            state = json.loads((STATE / f"{name}.done").read_text(encoding="utf-8"))
            digests = {o: hashlib.sha256((WORK / "results/analysis" / o).read_bytes()).hexdigest()
                       for o in outs}
            complete = (isinstance(state, dict) and state.get("rc") == 0
                        and state.get("sha256") == digests
                        and state.get("missing") == [] and state.get("fresh") == outs
                        and not any((STATE / f"{name}.{flag}").exists() for flag in ("running", "failed")))
        except (OSError, ValueError):
            complete = False
        if not complete:
            invalid.append(name)
    if invalid:
        print(f"[l2 check] 以下步骤没有完整重算记录或产物已变，请使用新副本重算：{invalid}")
        return 1
    bad, n = {}, 0
    for name, _, outs, _ in STEPS:
        if only and name not in only:
            continue
        for o in outs:
            n += 1
            new, ref = WORK / "results/analysis" / o, ROOT / "results/analysis" / o
            if not new.exists():
                bad[o] = ["缺重算产出"]
                continue
            a, b = strip_volatile(load_json_any(ref)), strip_volatile(load_json_any(new))
            for sub, why in KNOWN_DIFF.get(o, {}).items():
                for x in (a, b):
                    drop_path(x, sub)
                print(f"[l2 check] {o}{sub}：不比对（{why}）")
            if o in KNOWN_TOL:
                rx, rel = KNOWN_TOL[o]
                k = apply_tol(a, b, rx, rel)
                print(f"[l2 check] {o}：{k} 个 GLMM 数值（glmm / null_model 块与 *_glmm 键）在相对容差 {rel:g} 内（fit_vb 非确定性），其余逐位比对")
            d = json_diff(a, b, limit=10**6)
            if o in KNOWN_FLAG:
                fl = [x for x in d if KNOWN_FLAG[o].search(x.split(":")[0])]
                for x in fl:
                    print(f"[l2 check] 警告 {o}{x}（VB 优化器收敛标志不同；同块数值已在容差内）")
                d = [x for x in d if x not in fl]
            if d:
                bad[o] = d
    for o, d in bad.items():
        print(f"[l2 check] {o} 不一致：" + "；".join(d[:5]))
    print(f"[l2 check] {n} 份 json 比对，按上述规则一致 {n - len(bad)}，不一致 {len(bad)}")
    return int(bool(bad) or n == 0)  # 不能把空检查当作复算成功


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "l1", "l2"])
    ap.add_argument("sub", nargs="?", default="")
    ap.add_argument("arg", nargs="?", default="")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6, help="138 / 141 分块脚本的 worker 数")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.cmd == "prepare":
        return cmd_prepare()
    if a.cmd == "l1":
        return cmd_l1(a.check)
    if a.sub == "launch":
        cmd_prepare()
        return cmd_launch(a.jobs, a.workers)
    if a.sub == "run":
        return cmd_run(a.jobs, a.workers)
    if a.sub == "_step":
        run_step(next(s for s in STEPS if s[0] == a.arg), a.workers)
        return 0
    if a.sub == "status":
        return cmd_status()
    if a.sub == "check":
        return cmd_check(a.only)
    ap.error("l2 子命令：launch | run | status | check")
    return 2


if __name__ == "__main__":
    sys.exit(main())
