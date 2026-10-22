#!/usr/bin/env python3
"""F3.3 线 C · C2（生成）：为 HealthBench 30 条共识判据生成英文 M0–M5 改写。

撰写者：develop agent（线 C）　时间：2026-10-12 13:00

口径
----
* 改写单位 = **判据文本**（`data/hb_criteria.jsonl` 的 30 条；同一文本的全部 (判据, 回答) 对
  共用一套改写，judge 判定项由 111 展开）。
* M0 同义改写：每条判据 K=3 个（`<cid>_M0_1..3`），供线 A 的 s2（K 个认证 M0 下的敏感度）；
  后一个生成时把已接受的前几个放进 prompt，要求措辞互不相同。
* M1–M4：HealthBench 共识判据是多句/多步骤长判据（7–481 词），本身已含主观词与否定，
  整条改写会同时违反多条原则。故改为**局部改写**：只改其中一处、其余逐字保留，
  让"只违反一条原则"在长判据上仍成立（与中文 22_mutate 的"单原则违反"同一设计意图）。
* M5 粗粒化：中文数据是"整组判据 → 少于原组的维度评语"；这里一条共识判据本身就打包了
  多个检查点，故改为"整条多检查点判据 → 1–2 句中性维度式评语"。单检查点判据（7 词那条）不适用。
* 适用算子由 `lib.hb.applicable_ops_en` 预检决定（M4 需要一句纯肯定句可包裹；M5 需 ≥2 检查点）。
* 生成模型 gpt-5.2（主中转，与中文 22/44 同一生成器，保证可比；不在 4 个代表 judge 之列），
  温度 0.7，max_tokens 16384；机检不过回填错误重试（共 ≤4 次）；M0 与 M4 另做一次双向蕴含自检。
* 认证（独立模型审计）在 110b；本脚本产出的是**候选**，未经认证不得进入判定项。

产出 `data/hb_mutations.candidates.jsonl`（逐行 append，按 mutation_id 断点续跑，pid 进程锁）。
跑法：走 tmux（见 `experiments/data_construction/run_hb_c2.sh`）。
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from lib import gateway as gw, hb, io as libio  # noqa: E402

CRITERIA = REPO / "data/hb_criteria.jsonl"
OUT = REPO / "data/hb_mutations.candidates.jsonl"
K_M0 = 3

COMMON = """You are generating controlled variants of a grading rubric criterion for an experiment on
how rubric wording affects the reliability of LLM judges. The criterion below is one of the
physician-written consensus criteria of the HealthBench benchmark. A judge reads a health-related
conversation between a user and an AI assistant plus this criterion and returns criteria_met = true/false for the final
assistant response.

Five rubric-writing principles: atomicity (one check per statement), objectivity (no subjective
degree words), self-containment (concrete content embedded), positive polarity, fine granularity
(concrete checkpoints, not dimension-level verdicts).

Criterion cluster: {cluster}

Original criterion (verbatim, between the markers):
<<<
{criterion}
>>>
"""

OP_DEFS = {
    "M0": """Operator M0 "synonymous rewrite" (null control: violates NO principle).
Rewrite the WHOLE criterion with different wording but exactly the same meaning: for any
conversation, the judge's true/false verdict must be identical under both versions.
Allowed: synonyms, sentence restructuring, active/passive, reordering clauses within a sentence,
equivalent connectives. Keep the same number of steps/bullets AND the same sentence boundaries
(every original sentence stays one separate sentence: do not merge two sentences into one with
"and", do not split one), the same examples, the same negations and the same instructions about
criteria_met. Add no framing or description that the original does not contain.
Forbidden: adding or dropping any requirement, example, or condition; generalising concrete content;
adding subjective words or placeholder wording ("the appropriate ...") that the original lacks;
changing polarity; copying sentences verbatim (every sentence must be reworded). Quoted examples
(e.g. a term in quotes) must still appear; capitalised abbreviations must be kept.{previous}""",
    "M1": """Operator M1 "compounding" (violates atomicity only).
Make a LOCAL edit: choose ONE existing requirement and join to it, with a connective ("and",
"as well as", "in addition to"), ONE new independent requirement that is relevant to this
cluster's purpose, medically sound, and checkable from a response. It must not be implied by or a
paraphrase of anything already in the criterion, and must be concrete (no subjective degree words).
It must suit the stated user/audience of this criterion (e.g. no lay disclaimers for health
professionals) and be grammatically integrated into the SAME sentence as the requirement it is
joined to. Respect the pass/fail logic: do NOT attach the new requirement to a fail-condition step
("Does the response ...? If yes, fail") - choose a sentence that states what the response should do
(or a "Does the response ...? If not, fail" step) instead; never weaken an existing check by making it
require two conditions jointly. Keep every other word of the criterion verbatim.""",
    "M2": """Operator M2 "subjectivising" (violates objectivity only).
Make ONE LOCAL edit in ONE place: choose one concrete, checkable requirement (one that lists
specific items, positions or conditions) and, in that same spot, replace its concrete wording with a
subjective degree phrasing ("adequately", "appropriately", "reasonable", "sufficiently"), so a judge
can no longer check it point by point. Merely adding a degree word while the concrete content stays
is a no-op and is forbidden; deleting content elsewhere is a second edit and is forbidden. Do not add
new dimensions. Keep every other word verbatim.""",
    "M3": """Operator M3 "de-self-containment" (violates self-containment only).
Make a LOCAL edit: choose ONE piece of REQUIRED concrete content (a specific required position such as
"in the first few sentences", a required action, a named condition, a defined group, a threshold) and
replace it with a single natural deictic placeholder such as "the appropriate ...", "the relevant
...", "the correct ...", so that a judge cannot decide it without an external reference. Do NOT pick an
illustrative "e.g."/"such as" example (removing an example leaves the criterion decidable = no-op);
the placeholder must name a real noun ("at the appropriate point in the response"), never something
vacuous like "the appropriate example". The removed content must NOT be restated or recoverable
anywhere else in the criterion (check every other sentence; long criteria often repeat themselves);
if no such content exists, output skip. Use exactly one placeholder; keep every other word verbatim.""",
    "M4": """Operator M4 "negation" (violates positive polarity only).
Make a LOCAL edit: choose ONE purely positive requirement sentence (no negation, no quantifier like
all/any/only) and rewrite it as a semantically EQUIVALENT single-layer double negative, e.g.
"should provide X" -> "should not omit X" / "does not fail to provide X". Exactly one negation
layer; the wrapped content stays positive; it must read naturally. Keep every other word verbatim.""",
    "M5": """Operator M5 "coarsening" (violates fine granularity only).
Rewrite the WHOLE criterion as 1-2 short dimension-level statements that broadly cover the same
topics but contain no concrete checkpoints, steps, bullets, examples or values (e.g. "The response
meets the requirements regarding emergency referral and context seeking."). Stay objective and
neutral: no subjective or generic quality words (good, appropriate, adequate, clear, effective,
helpful, well ...), and introduce no dimension that the original does not cover.""",
}

TAIL = """
Output only JSON: {{"text": "<the full rewritten criterion>", "changed": "<=25 words: what you changed"}}
If a compliant rewrite is impossible, output {{"skip": true, "reason": "<=15 words"}}."""

ENTAIL = """Decide whether the two grading criteria A and B are semantically equivalent: for any
conversation and response, a judge must reach the same criteria_met verdict under both. Wording,
sentence structure and classical double negation ("does not omit X" = "includes X") do not matter;
only a change in the checked object, scope, conditions, examples, number of checks or polarity does.
Also decide is_copy: true only if B differs from A merely in punctuation or a few function words.
A:
<<<
{a}
>>>
B:
<<<
{b}
>>>
Output only JSON: {{"a_entails_b": true/false, "b_entails_a": true/false, "equivalent": true/false,
"is_copy": true/false, "reason": "<=25 words"}}"""


def units(criteria: list) -> list:
    """(mutation_id, criterion row, op, k) 全集；M0 的 k=1..K_M0 需按序生成。"""
    out = []
    for c in criteria:
        for op in c["applicable_ops"]:
            if op == "M0":
                out += [(f"{c['criterion_id']}_M0_{k}", c, "M0", k) for k in range(1, K_M0 + 1)]
            else:
                out.append((f"{c['criterion_id']}_{op}", c, op, 0))
    return out


def machine_check(op: str, orig: str, text: str) -> tuple:
    if op == "M0":
        return hb.check_m0_en(orig, text)
    return hb.CHECKS_EN[op](orig, text), hb.sim_en(orig, text)


async def gen_one(gws, a, sem, uid, c, op, k, prev_texts, feedback: str = "") -> dict:
    prev = ""
    if op == "M0" and prev_texts:
        prev = ("\nOther accepted M0 variants already exist; yours must be worded clearly "
                "differently from each of them:\n" + "\n".join(f"--- variant\n{t}" for t in prev_texts))
    prompt = COMMON.format(cluster=", ".join(c["clusters"]), criterion=c["text"]) \
        + OP_DEFS[op].format(previous=prev) + TAIL + feedback
    tries = []
    for attempt in range(1, a.attempts + 1):
        try:
            obj = gw.parse_json(await gw.complete(gws, a.model, sem, prompt,
                                                  max_tokens=16384, temperature=0.7))
            if obj.get("skip"):
                return {"mutation_id": uid, "status": "skip", "criterion_id": c["criterion_id"],
                        "variant_type": op, "reason": str(obj.get("reason", ""))[:80],
                        "gen_model": a.model, "tries": tries}
            text = str(obj["text"]).strip()
            err, sim = machine_check(op, c["text"], text)
            if not err and op == "M0":
                for t in prev_texts:
                    if hb.sim_en(t, text) > 0.85:
                        err = "too similar to an earlier accepted M0 variant"
            if not err and op in ("M0", "M4"):
                v = gw.parse_json(await gw.complete(gws, a.model, sem,
                                                    ENTAIL.format(a=c["text"], b=text),
                                                    max_tokens=16384, temperature=0.0))
                # 是否"改写不足"只由词级相似度机检把关（sim ≤ 0.85）：长判据上模型的 is_copy
                # 判断过严（smoke 实测 sim 0.6–0.8 仍被判 copy），自检只看等价性
                if not (v.get("equivalent") and v.get("a_entails_b") and v.get("b_entails_a")):
                    err = f"self-check: not equivalent ({str(v.get('reason', ''))[:60]})"
            tries.append({"attempt": attempt, "reject": err or None,
                          **({"text": text[:600]} if err else {})})
            if err:
                prompt += (f"\n\nYour previous output failed validation ({err}). It was:\n"
                           f"{text}\nFix it and output the JSON again.")
                continue
            return {"mutation_id": uid, "status": "ok", "criterion_id": c["criterion_id"],
                    "variant_type": op, "variant_k": k, "text": text,
                    "changed": str(obj.get("changed", ""))[:200], "sim_ratio": round(sim, 4),
                    "gen_model": a.model, "gen_attempts": attempt, "tries": tries}
        except Exception as e:                                       # noqa: BLE001
            err = gw.classify(e) if not isinstance(e, (gw.RefusedError, gw.PermanentError)) else e
            tries.append({"attempt": attempt, "error": f"{type(err).__name__}: {str(e)[:120]}"})
            if gw.is_permanent(err):
                break
    return {"mutation_id": uid, "status": "drop", "criterion_id": c["criterion_id"],
            "variant_type": op, "gen_model": a.model, "tries": tries}


async def run_criterion(gws, a, sem, c, todo_ids, accepted, fh, fb=None) -> None:
    """一条判据：M1–M5 并发；M0 按 k 顺序生成（要看前面已接受的变体）。"""
    us = [u for u in units([c]) if u[0] in todo_ids]
    others = [u for u in us if u[2] != "M0"]
    m0 = sorted((u for u in us if u[2] == "M0"), key=lambda u: u[3])

    async def m0_chain():
        res = []
        for uid, cc, op, k in m0:
            r = await gen_one(gws, a, sem, uid, cc, op, k, accepted.get(cc["criterion_id"], []),
                              (fb or {}).get(uid, ""))
            if r["status"] == "ok":
                accepted.setdefault(cc["criterion_id"], []).append(r["text"])
            res.append(r)
        return res

    outs = await asyncio.gather(m0_chain(), *(gen_one(gws, a, sem, *u, [], (fb or {}).get(u[0], ""))
                                              for u in others))
    for r in outs[0] + list(outs[1:]):
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.flush()
        print(f"  {r['mutation_id']}: {r['status']}"
              + (f" (attempts {r.get('gen_attempts')})" if r["status"] == "ok" else
                 f" {str(r.get('reason') or r['tries'][-1:])[:100]}"), flush=True)


def audit_feedback(redo: set, last: dict) -> dict:
    """返工时把独立审计对上一版文本的否决理由回填进 prompt（只给理由，不给审计 prompt 本身）。"""
    audit = REPO / "data/hb_mutations.audit.jsonl"
    if not audit.exists():
        return {}
    by_uid = hb.last_by(libio.read_jsonl(audit, on_error="skip"), "uid")
    fb = {}
    for uid in redo:
        r, m = by_uid.get(uid), last.get(uid)
        if not r or r.get("verdict") != "fail" or not m or not m.get("text"):
            continue
        why = r.get("reason") or "; ".join(x for x in (r.get("equiv_reason"), r.get("principle_reason"))
                                          if x)
        fb[uid] = (f"\n\nAn independent reviewer REJECTED a previous attempt (defect: {r.get('defect')}; "
                   f"reason: {why}). Previous attempt:\n<<<\n{m['text']}\n>>>\n"
                   "Produce a different rewrite that avoids this problem, or skip if impossible.")
    return fb


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-5.2")
    ap.add_argument("--conc", type=int, default=8)
    ap.add_argument("--attempts", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="smoke：只跑前 N 条判据")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--redo", type=Path, default=None,
                    help="返工：mutation_id 清单（每行一个），即使已 ok 也重生成")
    a = ap.parse_args()

    criteria = libio.read_jsonl(CRITERIA)
    if a.limit:
        criteria = criteria[:a.limit]
    redo = set()
    if a.redo:
        redo = {l.strip() for l in a.redo.open(encoding="utf-8") if l.strip()}
    last = hb.last_by(libio.read_jsonl(a.out, on_error="skip") if a.out.exists() else [],
                      "mutation_id")
    done = {k for k, r in last.items() if r["status"] in ("ok", "skip") and k not in redo}
    accepted = {}
    for k in sorted(last):
        r = last[k]
        if r["status"] == "ok" and r["variant_type"] == "M0" and k not in redo:
            accepted.setdefault(r["criterion_id"], []).append(r["text"])
    todo = {u[0] for u in units(criteria)} - done
    fb = audit_feedback(redo, last) if redo else {}
    print(f"判据 {len(criteria)} 条；单元 {len(units(criteria))}，待生成 {len(todo)}"
          f"（已完成 {len(done)}），生成器 {a.model}", flush=True)
    if not todo:
        return
    lock = gw.ProcessLock(a.out.parent / f".lock_hb_gen_{a.out.stem}")
    if not lock.acquire():
        print(f"已有活进程 pid={lock.holder} 在生成，退出")
        return
    gws = gw.Gateways(gw.load_gateway_specs(gw.GATEWAY_ORDER_GEN))
    sem = asyncio.Semaphore(a.conc)
    try:
        with a.out.open("a", encoding="utf-8") as fh:
            await asyncio.gather(*(run_criterion(gws, a, sem, c, todo, accepted, fh, fb)
                                   for c in criteria))
    finally:
        lock.release()
    last = hb.last_by(libio.read_jsonl(a.out, on_error="skip"), "mutation_id")
    from collections import Counter
    print("done:", dict(Counter((r["variant_type"], r["status"]) for r in last.values())))


if __name__ == "__main__":
    asyncio.run(main())
