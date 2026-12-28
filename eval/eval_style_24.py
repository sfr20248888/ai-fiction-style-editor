"""24 段评估集：记录当前基线（修改前后对比用）。"""
import json
import os
import sys
import time
from pathlib import Path

BASE_DIR = Path(os.getenv("APP_DIR", "/app"))
sys.path.insert(0, str(BASE_DIR))

try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")
except Exception:
    pass

from agent.runtime import AgentRuntime
from agent.state import RunConfig
from engine import PolishingEngine

TEXT_PATH = Path(os.getenv("EVAL_TEXT", "/tmp/eval_text.txt"))
OUT_PATH = Path(os.getenv("EVAL_OUT", "/tmp/eval_baseline.json"))
STYLE = os.getenv("EVAL_STYLE", "示例风格")
STYLE_REVIEW = str(os.getenv("EVAL_STYLE_REVIEW", "0")).strip().lower() in ("1", "true", "yes", "on")
LINES = [1, 3, 5, 17, 19, 27, 35, 39, 41, 49, 51, 55, 61, 65, 77, 81, 89, 93, 95, 111, 131, 135, 137, 139]

raw_lines = TEXT_PATH.read_text(encoding="utf-8").splitlines()
paras = []  # (line_no, text, prev_text)
prev = ""
for idx, raw in enumerate(raw_lines, start=1):
    text = raw.strip()
    if not text:
        continue
    paras.append((idx, text, prev))
    prev = text
by_line = {item[0]: item for item in paras}

engine = PolishingEngine(os.getenv("DEEPSEEK_API_KEY"))
results = []
started_all = time.perf_counter()
for line_no in LINES:
    _, source, prev_text = by_line[line_no]
    constraints = {"chapter_context": prev_text} if prev_text else {}
    config = RunConfig(
        style=STYLE,
        polish_mode="normal",
        memory_id=None,
        quality_gate="medium",
        temperature=0.7,
        top_k=3,
        auto_approve=True,
        max_repairs=2,
        style_review=STYLE_REVIEW,
        constraints=constraints,
    ).normalize()
    runtime = AgentRuntime(engine, config, persist=False, verbose=False)
    started = time.perf_counter()
    state = runtime.run(source)
    elapsed = round(time.perf_counter() - started, 2)
    orig_chars = len("".join(source.split()))
    draft_chars = len("".join(state.draft.split()))
    ratio = round(draft_chars / orig_chars, 3) if orig_chars else 0.0
    validation = state.validation or {}
    failures = [item.get("code") for item in (validation.get("failures") or []) if isinstance(item, dict)]
    review = (state.critique or {}).get("style_review") or {}
    usage = state.usage or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    results.append({
        "line": line_no,
        "orig": source,
        "draft": state.draft,
        "status": state.status,
        "passed": bool(validation.get("passed")),
        "repairs": state.repairs,
        "steps": state.steps,
        "llm_calls": int(usage.get("llm_calls") or 0),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": int(usage.get("total_tokens") or (prompt_tokens + completion_tokens)),
        "elapsed": elapsed,
        "cost": round(float(usage.get("cost_usd") or 0), 6),
        "length_ratio": ratio,
        "failures": failures,
        "evidence_ids": [item.chunk_id for item in state.evidence],
        "style_review": review,
    })
    print(f"L{line_no}: passed={results[-1]['passed']} repairs={state.repairs} ratio={ratio} cost={results[-1]['cost']} elapsed={elapsed} review={review.get('weakest')}", flush=True)

passed_count = sum(1 for item in results if item["passed"])
repairs_total = sum(item["repairs"] for item in results)
avg_ratio = round(sum(item["length_ratio"] for item in results) / len(results), 3) if results else 0.0
total_cost = round(sum(item["cost"] for item in results), 5)
total_prompt_tokens = sum(item["prompt_tokens"] for item in results)
total_completion_tokens = sum(item["completion_tokens"] for item in results)
total_tokens = sum(item["total_tokens"] for item in results)
total_llm_calls = sum(item["llm_calls"] for item in results)
all_ids = [cid for item in results for cid in item["evidence_ids"]]
summary = {
    "style": STYLE,
    "style_review": STYLE_REVIEW,
    "count": len(results),
    "passed": passed_count,
    "repairs_total": repairs_total,
    "avg_length_ratio": avg_ratio,
    "total_cost": total_cost,
    "total_prompt_tokens": total_prompt_tokens,
    "total_completion_tokens": total_completion_tokens,
    "total_tokens": total_tokens,
    "total_llm_calls": total_llm_calls,
    "avg_prompt_tokens_per_call": round(total_prompt_tokens / max(total_llm_calls, 1), 1),
    "elapsed_all": round(time.perf_counter() - started_all, 1),
    "unique_evidence_ids": len(set(all_ids)),
    "total_evidence_refs": len(all_ids),
    "results": results,
}
OUT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False, indent=2))
