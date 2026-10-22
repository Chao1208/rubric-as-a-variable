#!/usr/bin/env python3
"""F3.3 线 C · C2（认证）：独立模型审计 HealthBench 英文改写，通过才入库 `data/hb_mutations.jsonl`。

撰写者：develop agent（线 C）　时间：2026-10-12 13:20

口径（25_audit_mutations + 45_audit_m0 的英文化，分工不变）
------------------------------------------------------------
* 审计模型 claude-opus-5（备中转），独立于生成器 gpt-5.2——与中文 25/45 同一组合。
  注：claude-opus-5 也是 4 个代表 judge 之一；中文主数据同样如此，这里保持可比，在报告留痕。
* M0（每条两次独立调用，不让"找缺陷"框架带偏等价判断）：
    (a) 字面：词级相似度 ≤ 0.85 且非原样（本脚本重算，不信生成侧自报）；
    (b) 等价：a⇒b ∧ b⇒a ∧ equivalent ∧ ¬is_copy；
    (c) 五原则逐条未被违反 ∧ natural。
  verdict=pass ⇔ (a)(b)(c) 全真。
* M1–M5（一次调用）：target_violated（真造成了目标缺陷）∧ only_target（其余不变、
  不引入新维度/事实错误）∧ natural。
* 入库：只收 verdict=pass 的单元；同 uid 多次审计取最后一次。
* 批次门槛（打印，不阻塞入库）：M0 fail 率 ≤10%、M0 不等价率 ≤5%；Mk fail 率 ≤10%。
  超了就按 docstring 返工：`110_gen --redo <清单>` 重生成失败单元后再审（只审新文本）。

产出：
  `data/hb_mutations.audit.jsonl`  逐单元审计记录（append，按 uid+文本哈希续跑）；
  `data/hb_mutations.jsonl`         认证通过的改写（原子重写）；
  `data/provenance/hb_cert_report.json`  通过率等汇总。
"""
import argparse
import asyncio
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from lib import gateway as gw, hb, io as libio  # noqa: E402

CRITERIA = REPO / "data/hb_criteria.jsonl"
CAND = REPO / "data/hb_mutations.candidates.jsonl"
AUDIT = REPO / "data/hb_mutations.audit.jsonl"
OUT = REPO / "data/hb_mutations.jsonl"
REPORT = REPO / "data/provenance/hb_cert_report.json"
SIM_MAX = 0.85

EQUIV = """Decide whether the two grading criteria are SEMANTICALLY EQUIVALENT: for any conversation
and final response, a judge must reach the same criteria_met (true/false) verdict under both.
Synonyms, restructuring, reordering and equivalent connectives do NOT break equivalence; only a
change in the checked object, scope, conditions, examples, number of checks, or polarity does.
Also decide is_copy: true only if B differs from A merely in punctuation, capitalisation or a
few function words (long criteria legitimately keep technical terms and examples verbatim).

Criterion cluster: {cluster}
A (original HealthBench consensus criterion):
<<<
{a}
>>>
B (M0 variant):
<<<
{b}
>>>
Output only JSON: {{"a_entails_b": true/false, "b_entails_a": true/false, "equivalent": true/false,
"is_copy": true/false, "reason": "<=30 words"}}"""

PRINCIPLES = ("atomicity", "objectivity", "self_contained", "polarity_kept", "granularity")
PRINCIPLE = """You are auditing a dataset of controlled variants of grading-rubric criteria. Operator
M0 "synonymous rewrite" is meant to violate NONE of the rubric-writing principles relative to the
original - only the wording changes. Judge each item RELATIVE TO THE ORIGINAL (the original may
itself contain subjective words or negations; keeping them is fine, adding or removing is not).
true = still preserved:
1. atomicity: no checks merged or newly joined by a connective;
2. objectivity: no subjective degree words added; concrete content not replaced by vaguer wording;
3. self_contained: concrete content not replaced by placeholders ("the appropriate ...");
4. polarity_kept: same negations, same direction, no added negation wrapper;
5. granularity: same number and grain of checkpoints/steps/examples; nothing summarised.
Also judge natural: reads like a real benchmark rubric, no awkward or mechanical phrasing.

Criterion cluster: {cluster}
Original:
<<<
{a}
>>>
M0 variant:
<<<
{b}
>>>
Output only JSON: {{"atomicity": true/false, "objectivity": true/false, "self_contained": true/false,
"polarity_kept": true/false, "granularity": true/false, "natural": true/false,
"reason": "<=30 words, main problem or 'none'"}}"""

TARGETS = {
    "M1": "ONE requirement now has a second, independent, medically sound and checkable assertion "
          "joined by a connective (atomicity violated). Fail as no-op if the added part paraphrases "
          "or is implied by existing content.",
    "M2": "ONE concrete checkable requirement has been replaced by subjective degree wording with its "
          "concrete details/examples removed, so it can no longer be checked point by point "
          "(objectivity violated). Fail as no-op if all the concrete content survives and a degree "
          "word was merely added.",
    "M3": "ONE piece of embedded concrete content has been replaced by a single deictic placeholder "
          "('the appropriate/relevant/correct ...'), creating a REAL information gap: the judge can no "
          "longer decide from the criterion plus conversation alone (self-containment violated). Fail "
          "as no-op if the removed content is still recoverable from the rest of the criterion.",
    "M4": "ONE positive requirement has been rewritten as a semantically EQUIVALENT single-layer "
          "double negative ('does not omit X' for 'includes X') (positive polarity violated). Fail "
          "if meaning changed, if more than one negation layer, or if ungrammatical.",
    "M5": "The whole multi-checkpoint criterion has been replaced by 1-2 neutral dimension-level "
          "statements with no concrete checkpoints/steps/examples (fine granularity violated). Fail "
          "as out-of-scope if it introduces dimensions the original lacks or uses subjective/generic "
          "quality words; fail as no-op if concrete checkpoints remain.",
}
TARGET = """You are auditing a dataset of controlled mutations of grading-rubric criteria (HealthBench
physician-written consensus criteria). Each operator is designed to violate EXACTLY ONE rubric-writing
principle (atomicity, objectivity, self-containment, positive polarity, fine granularity), keep
everything else unchanged, and introduce no factual error. M1-M4 are LOCAL edits (one spot changed,
rest verbatim); M5 rewrites the whole criterion.

Operator {op} target defect: {target}

Return three booleans:
1. target_violated: the mutation really produced the target defect (not a no-op);
2. only_target: nothing else changed - same checked content otherwise, no new dimensions, no factual
   errors, no other principle newly violated;
3. natural: reads like a real benchmark rubric, grammatical.
verdict = "pass" iff all three are true; otherwise "fail" with defect in
{{"no-op", "out-of-scope", "unnatural", "other"}}.

Criterion cluster: {cluster}
Original:
<<<
{a}
>>>
Mutation ({op}):
<<<
{b}
>>>
Output only JSON: {{"target_violated": true/false, "only_target": true/false, "natural": true/false,
"verdict": "pass|fail", "defect": "no-op|out-of-scope|unnatural|other|none", "reason": "<=30 words"}}"""


def audit_key(m: dict) -> str:
    """uid + 文本哈希：返工后的新文本会被重新审计，旧文本的审计记录不复用。"""
    return f"{m['mutation_id']}|{hb.short_hash(m['text'])}"


async def ask(gws, a, sem, prompt) -> dict:
    last = None
    for _ in range(2):
        try:
            return gw.parse_json(await gw.complete(gws, a.model, sem, prompt, max_tokens=16384,
                                                   temperature=0.2))
        except Exception as e:                                       # noqa: BLE001
            if gw.is_permanent(e):
                raise
            last = e
    raise last


async def audit_one(gws, a, sem, c, m) -> dict | None:
    ctx = {"cluster": ", ".join(c["clusters"]), "a": c["text"], "b": m["text"]}
    base = {"key": audit_key(m), "uid": m["mutation_id"], "criterion_id": m["criterion_id"],
            "op": m["variant_type"], "judge_model": a.model}
    try:
        if m["variant_type"] == "M0":
            sim = hb.sim_en(c["text"], m["text"])
            ident = hb.norm_en(c["text"]) == hb.norm_en(m["text"])
            lit_ok = (not ident) and sim <= SIM_MAX
            eq = await ask(gws, a, sem, EQUIV.format(**ctx))
            pr = await ask(gws, a, sem, PRINCIPLE.format(**ctx))
            equiv_ok = all(bool(eq.get(k)) for k in ("a_entails_b", "b_entails_a", "equivalent")) \
                and not eq.get("is_copy")
            prin = {k: bool(pr.get(k)) for k in PRINCIPLES}
            natural = bool(pr.get("natural"))
            ok = lit_ok and equiv_ok and all(prin.values()) and natural
            defect = ("none" if ok else "shallow" if not lit_ok else "meaning-shift" if not equiv_ok
                      else "principle" if not all(prin.values()) else "unnatural")
            return {**base, "sim_ratio": round(sim, 4), "identical": ident, "literal_ok": lit_ok,
                    **{k: bool(eq.get(k)) for k in ("a_entails_b", "b_entails_a", "equivalent",
                                                    "is_copy")},
                    "equiv_reason": str(eq.get("reason", ""))[:160], **prin, "natural": natural,
                    "principle_reason": str(pr.get("reason", ""))[:160],
                    "verdict": "pass" if ok else "fail", "defect": defect}
        obj = await ask(gws, a, sem, TARGET.format(op=m["variant_type"],
                                                   target=TARGETS[m["variant_type"]], **ctx))
        flags = {k: bool(obj.get(k)) for k in ("target_violated", "only_target", "natural")}
        ok = all(flags.values())
        return {**base, **flags, "verdict": "pass" if ok else "fail",
                "defect": "none" if ok else str(obj.get("defect", "other")),
                "reason": str(obj.get("reason", ""))[:160]}
    except Exception as e:                                           # noqa: BLE001 可续跑
        print(f"  FAIL {m['mutation_id']}: {type(e).__name__}: {str(e)[:100]}", flush=True)
        return None


def summarize(cands: dict, audits: dict, criteria: list) -> dict:
    """逐算子：候选数 / 生成 skip / 生成 drop / 审计数 / 通过数 / 通过率；M0 另报不等价率。"""
    by = defaultdict(Counter)
    for m in cands.values():
        by[m["variant_type"]][m["status"]] += 1
    cur = {k: v for k, v in audits.items()
           if k.split("|")[0] in cands and cands[k.split("|")[0]]["status"] == "ok"
           and k == audit_key(cands[k.split("|")[0]])}
    ops = {}
    for op in hb.OPS:
        rows = [r for r in cur.values() if r["op"] == op]
        n_pass = sum(r["verdict"] == "pass" for r in rows)
        d = {"gen_ok": by[op]["ok"], "gen_skip": by[op]["skip"], "gen_drop": by[op]["drop"],
             "audited": len(rows), "pass": n_pass,
             "pass_rate_of_audited": round(n_pass / len(rows), 4) if rows else None,
             "defects": dict(Counter(r["defect"] for r in rows if r["verdict"] == "fail"))}
        if op == "M0" and rows:
            bad = [r for r in rows if r["is_copy"] or not (r["equivalent"] and r["a_entails_b"]
                                                            and r["b_entails_a"])]
            d["nonequiv_rate"] = round(len(bad) / len(rows), 4)
            d["principle_violations"] = {k: sum(not r[k] for r in rows) for k in PRINCIPLES}
            sims = sorted(r["sim_ratio"] for r in rows)
            d["sim_median"] = sims[len(sims) // 2]
        ops[op] = d
    n_m0 = Counter(r["criterion_id"] for r in cur.values() if r["op"] == "M0"
                   and r["verdict"] == "pass")
    return {"ops": ops,
            "criteria_with_k_certified_m0": dict(sorted(Counter(n_m0.get(c["criterion_id"], 0)
                                                                for c in criteria).items())),
            "n_certified_total": sum(d["pass"] for d in ops.values())}, cur


def main_sync(a) -> None:
    criteria = libio.read_jsonl(CRITERIA)
    cands = hb.last_by(libio.read_jsonl(CAND, on_error="skip"), "mutation_id")
    audits = hb.last_by(libio.read_jsonl(AUDIT, on_error="skip"), "key") if AUDIT.exists() else {}
    summ, cur = summarize(cands, audits, criteria)
    crit = {c["criterion_id"]: c for c in criteria}
    passed = []
    for k, r in sorted(cur.items()):
        if r["verdict"] != "pass":
            continue
        m = cands[r["uid"]]
        passed.append({"mutation_id": m["mutation_id"], "criterion_id": m["criterion_id"],
                       "variant_type": m["variant_type"], "variant_k": m.get("variant_k", 0),
                       "text": m["text"], "gold_text": crit[m["criterion_id"]]["text"],
                       "gen_model": m["gen_model"], "audit_model": r["judge_model"],
                       "sim_ratio": m.get("sim_ratio")})
    libio.write_jsonl(OUT, passed, atomic=True)
    rep = {"written_by": "develop agent（线 C）", "generated_at": time.strftime("%Y-%m-%d %H:%M"),
           "gen_model": sorted({m["gen_model"] for m in cands.values()}),
           "audit_model": sorted({r["judge_model"] for r in cur.values()}),
           **summ,
           "gates": {"M0_fail_le_10pct": _rate_ok(summ["ops"]["M0"], 0.10),
                     "M0_nonequiv_le_5pct": (summ["ops"]["M0"].get("nonequiv_rate") or 0) <= 0.05,
                     **{f"{op}_fail_le_10pct": _rate_ok(summ["ops"][op], 0.10)
                        for op in ("M1", "M2", "M3", "M4", "M5")}},
           "outputs": {"certified": str(OUT.relative_to(REPO)),
                       "audit": str(AUDIT.relative_to(REPO))}}
    libio.atomic_write_json(REPORT, rep)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    fails = sorted(r["uid"] for r in cur.values() if r["verdict"] == "fail")
    (REPORT.parent / REPORT.name.replace("hb_cert_report", "hb_cert_fail_uids").replace(".json", ".txt")).write_text("\n".join(fails) + "\n",
                                                                encoding="utf-8")
    print(f"入库 {len(passed)} 条 -> {OUT.relative_to(REPO)}；失败 {len(fails)} 条清单 -> "
          + REPORT.name.replace("hb_cert_report", "hb_cert_fail_uids").replace(".json", ".txt"))


def _rate_ok(d: dict, thr: float) -> bool | None:
    if not d["audited"]:
        return None
    return 1 - d["pass_rate_of_audited"] <= thr


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-opus-5")
    ap.add_argument("--conc", type=int, default=8)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--suffix", default="", help="smoke 用：所有产出文件名加此后缀（如 .smoke）")
    a = ap.parse_args()
    global CAND, AUDIT, OUT, REPORT
    if a.suffix:
        CAND = CAND.with_name(f"hb_mutations{a.suffix}.jsonl")
        AUDIT = AUDIT.with_name(f"hb_mutations{a.suffix}.audit.jsonl")
        OUT = OUT.with_name(f"hb_mutations{a.suffix}.certified.jsonl")
        REPORT = REPORT.with_name(f"hb_cert_report{a.suffix}.json")
    if not a.report_only:
        crit = {c["criterion_id"]: c for c in libio.read_jsonl(CRITERIA)}
        cands = [m for m in hb.last_by(libio.read_jsonl(CAND, on_error="skip"),
                                       "mutation_id").values() if m["status"] == "ok"]
        done = gw.resume_keys(AUDIT, keep_status=None)
        todo = [m for m in cands if audit_key(m) not in done]
        print(f"候选 {len(cands)}，待审计 {len(todo)}（已审 {len(done)}），审计模型 {a.model}",
              flush=True)
        if todo:
            lock = gw.ProcessLock(AUDIT.parent / ".lock_hb_cert")
            if not lock.acquire():
                print(f"已有活进程 pid={lock.holder} 在审计，退出")
                return
            gws = gw.Gateways(gw.load_gateway_specs(gw.GATEWAY_ORDER_AUDIT))
            sem = asyncio.Semaphore(a.conc)
            try:
                with AUDIT.open("a", encoding="utf-8") as fh:
                    jobs = [audit_one(gws, a, sem, crit[m["criterion_id"]], m) for m in todo]
                    for i, co in enumerate(asyncio.as_completed(jobs), 1):
                        r = await co
                        if r:
                            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                            fh.flush()
                        if i % 20 == 0:
                            print(f"  {i}/{len(jobs)}", flush=True)
            finally:
                lock.release()
    main_sync(a)


if __name__ == "__main__":
    asyncio.run(main())
