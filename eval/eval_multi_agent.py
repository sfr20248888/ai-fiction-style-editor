"""多 Agent 编排小范围对比：单控制器 vs 多 Agent（风格审稿 + 连贯性审稿 + 总管 + 定向修订）。

环境变量：
- EVAL_TEXT：评估原文文件（默认 /tmp/eval_text.txt）
- EVAL_LINES：要跑的行号，逗号分隔（默认 8 段）
- EVAL_STYLE：目标风格（默认 示例风格）
- MULTI_OUT：JSON 输出路径
- HTML_OUT：对照页面输出路径
"""

import html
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
OUT_PATH = Path(os.getenv("MULTI_OUT", "/tmp/eval_multi_agent_compare.json"))
HTML_PATH = Path(os.getenv("HTML_OUT", "/tmp/eval_multi_agent_compare.html"))
STYLE = os.getenv("EVAL_STYLE", "示例风格")
LINES = [int(item) for item in os.getenv("EVAL_LINES", "3,19,27,49,65,77,95,137").split(",") if item.strip()]

raw_lines = TEXT_PATH.read_text(encoding="utf-8").splitlines()
paras = []
prev = ""
for idx, raw in enumerate(raw_lines, start=1):
    text = raw.strip()
    if not text:
        continue
    paras.append((idx, text, prev))
    prev = text
by_line = {item[0]: item for item in paras}


def _run_one(engine, source, constraints, multi_agent: bool):
    config = RunConfig(
        style=STYLE,
        polish_mode="normal",
        memory_id=None,
        quality_gate="medium",
        temperature=0.7,
        top_k=3,
        auto_approve=True,
        max_repairs=2,
        style_review=False,
        multi_agent=multi_agent,
        max_steps=10,
        constraints=constraints,
    ).normalize()
    runtime = AgentRuntime(engine, config, persist=False, verbose=False)
    started = time.perf_counter()
    state = runtime.run(source)
    elapsed = round(time.perf_counter() - started, 2)
    validation = state.validation or {}
    failures = [item.get("code") for item in (validation.get("failures") or []) if isinstance(item, dict)]
    usage = state.usage or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    orig_chars = len("".join(source.split()))
    draft_chars = len("".join((state.draft or "").split()))
    ratio = round(draft_chars / orig_chars, 3) if orig_chars else 0.0
    critique = state.critique or {}
    repair_failures = [
        event.get("payload", {}).get("failures") or []
        for event in runtime.events
        if event.get("type") == "validation.failed"
    ]
    return {
        "draft": state.draft,
        "status": state.status,
        "passed": bool(validation.get("passed")),
        "repairs": state.repairs,
        "steps": state.steps,
        "llm_calls": int(usage.get("llm_calls") or 0),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": int(usage.get("total_tokens") or (prompt_tokens + completion_tokens)),
        "cache_hit_tokens": int(usage.get("cache_hit_tokens") or 0),
        "cache_miss_tokens": int(usage.get("cache_miss_tokens") or 0),
        "cost": round(float(usage.get("cost_usd") or 0), 6),
        "elapsed": elapsed,
        "length_ratio": ratio,
        "failures": failures,
        "repair_failures": repair_failures,
        "evidence_ids": [item.chunk_id for item in state.evidence],
        "style_critic": critique.get("style_critic") or {},
        "continuity_critic": critique.get("continuity_critic") or {},
        "multi_agent": critique.get("multi_agent") or {},
    }


def _esc(text):
    return html.escape(str(text or ""))


def _render_html(data):
    summary = data["summary"]
    rows = []
    for item in data["results"]:
        single = item["single"]
        multi = item["multi"]
        style_critic = multi.get("style_critic") or {}
        continuity = multi.get("continuity_critic") or {}
        multi_meta = multi.get("multi_agent") or {}
        supervisor = multi_meta.get("supervisor") or {}
        scores = style_critic.get("scores") or {}
        score_text = " / ".join(f"{k}:{v}" for k, v in scores.items()) or "（无打分）"
        style_issues = style_critic.get("issues") or []
        cont_issues = continuity.get("issues") or []
        revision_issues = multi_meta.get("revision_issues") or []
        issue_html = ""
        for issue in style_issues:
            issue_html += f"<li><b>风格·{_esc(issue.get('type'))}</b>（{_esc(issue.get('severity'))}）：{_esc(issue.get('message'))} → {_esc(issue.get('suggestion'))}</li>"
        for issue in cont_issues:
            issue_html += f"<li><b>连贯·{_esc(issue.get('type'))}</b>（{_esc(issue.get('severity'))}）：{_esc(issue.get('message'))} → {_esc(issue.get('suggestion'))}</li>"
        if not issue_html:
            issue_html = "<li>两份审稿均未发现问题</li>"
        revision_html = ""
        if multi_meta.get("multi_revision_used"):
            revision_html = f"<div class='note'>总管判定：<b>已触发定向修订</b>（原因：{_esc(supervisor.get('reason'))}；修订问题 {len(revision_issues)} 条）</div>"
        else:
            revision_html = f"<div class='note'>总管判定：<b>未触发修订</b>（原因：{_esc(supervisor.get('reason') or '未运行')}）</div>"
        rows.append(f"""
        <section class="card">
          <h3>第 {item['line']} 行 <span class="tag">原文 {item['orig_chars']} 字</span></h3>
          <div class="grid">
            <div class="col"><div class="label">原文</div><div class="text">{_esc(item['orig'])}</div></div>
            <div class="col"><div class="label">单控制器（当前默认）</div><div class="text">{_esc(single['draft'])}</div>
              <div class="meta">通过：{single['passed']} · 修复 {single['repairs']} · 篇幅 {single['length_ratio']} · Token {single['total_tokens']} · {single['elapsed']}s · 失败 {single['failures']}</div></div>
            <div class="col multi"><div class="label">多 Agent（风格审稿 + 连贯性审稿 + 总管 + 定向修订）</div><div class="text">{_esc(multi['draft'])}</div>
              <div class="meta">通过：{multi['passed']} · 修复 {multi['repairs']} · 篇幅 {multi['length_ratio']} · Token {multi['total_tokens']} · {multi['elapsed']}s · 失败 {multi['failures']}</div></div>
          </div>
          {revision_html}
          <details open>
            <summary>多 Agent 审稿详情（风格分：{_esc(score_text)}；最弱：{_esc('、'.join(style_critic.get('weakest') or []) or '无')}；连贯通过：{continuity.get('passed')}）</summary>
            <ul>{issue_html}</ul>
          </details>
        </section>""")
    summary_rows = f"""
      <tr><td>段落数</td><td>{summary['count']}</td><td>{summary['count']}</td></tr>
      <tr><td>通过</td><td>{summary['single_passed']}/{summary['count']}</td><td>{summary['multi_passed']}/{summary['count']}</td></tr>
      <tr><td>总 Token</td><td>{summary['single_tokens']}</td><td>{summary['multi_tokens']}（{summary['token_ratio']} 倍）</td></tr>
      <tr><td>总成本（美元）</td><td>{summary['single_cost']}</td><td>{summary['multi_cost']}（{summary['cost_ratio']} 倍）</td></tr>
      <tr><td>平均耗时（秒/段）</td><td>{summary['single_avg_elapsed']}</td><td>{summary['multi_avg_elapsed']}</td></tr>
      <tr><td>平均篇幅</td><td>{summary['single_avg_ratio']}</td><td>{summary['multi_avg_ratio']}</td></tr>
      <tr><td>改写结果不同段数</td><td colspan="2">{summary['diff_count']}/{summary['count']}</td></tr>
      <tr><td>多 Agent 触发修订段数</td><td colspan="2">{summary['multi_revision_count']}/{summary['count']}</td></tr>
    """
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>多 Agent 对比（{_esc(STYLE)}）</title>
<style>
body{{font-family:"Microsoft YaHei",system-ui,sans-serif;background:#f5f1e8;color:#24332c;margin:0;padding:24px;line-height:1.75}}
h1{{margin:0 0 8px;font-size:24px}} h2{{font-size:18px;margin-top:28px}}
.lead{{color:#5b6b62;margin-bottom:16px}}
table{{border-collapse:collapse;background:#fff;width:100%;max-width:1000px;border-radius:10px;overflow:hidden}}
th,td{{border:1px solid #e3ddd0;padding:8px 12px;text-align:left}} th{{background:#eef3ee}}
.card{{background:#fff;border:1px solid #e3ddd0;border-radius:12px;padding:16px;margin:16px 0;max-width:1280px}}
.card h3{{margin:0 0 10px;font-size:17px}} .tag{{font-size:12px;color:#5b6b62;font-weight:400;margin-left:8px}}
.grid{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}} @media(max-width:900px){{.grid{{grid-template-columns:1fr}}}}
.col{{background:#faf8f2;border:1px solid #eee7d8;border-radius:8px;padding:10px}} .col.multi{{background:#f2f8f2;border-color:#cfe2d2}}
.label{{font-size:12px;color:#5b6b62;margin-bottom:6px;font-weight:600}} .text{{white-space:pre-wrap;font-size:14px}}
.meta{{margin-top:8px;font-size:12px;color:#6a7a70}} .note{{margin:10px 0;font-size:13px;color:#3c5a47;background:#f2f8f2;border-left:3px solid #6b9c7a;padding:6px 10px}}
details{{margin-top:8px;font-size:13px;color:#3f4f46}} ul{{margin:6px 0 0 18px;padding:0}} li{{margin:3px 0}}
</style></head><body>
<h1>多 Agent 编排小范围对比（{_esc(STYLE)}）</h1>
<div class="lead">同一批段落、同一模型、同一文风卡；单控制器 = 当前默认流程；多 Agent = 润色执行 + 风格审稿 + 连贯性审稿 + 总管 + 定向修订（最多 1 轮）。请查看每段不同改写结果后确认是否保留/默认开启。</div>
<h2>汇总</h2>
<table><thead><tr><th>指标</th><th>单控制器</th><th>多 Agent</th></tr></thead><tbody>{summary_rows}</tbody></table>
<h2>逐段对照</h2>{''.join(rows)}
</body></html>"""


engine = PolishingEngine(os.getenv("DEEPSEEK_API_KEY"))
results = []
started_all = time.perf_counter()
for line_no in LINES:
    _, source, prev_text = by_line[line_no]
    constraints = {"chapter_context": prev_text} if prev_text else {}
    single = _run_one(engine, source, constraints, multi_agent=False)
    multi = _run_one(engine, source, constraints, multi_agent=True)
    orig_chars = len("".join(source.split()))
    diff = single["draft"].strip() != multi["draft"].strip()
    results.append({
        "line": line_no,
        "orig": source,
        "orig_chars": orig_chars,
        "single": single,
        "multi": multi,
        "draft_diff": diff,
    })
    print(
        f"L{line_no}: single pass={single['passed']} tok={single['total_tokens']} {single['elapsed']}s | "
        f"multi pass={multi['passed']} tok={multi['total_tokens']} {multi['elapsed']}s "
        f"revise={bool((multi.get('multi_agent') or {}).get('multi_revision_used'))} diff={diff}",
        flush=True,
    )

count = len(results)
single_tokens = sum(item["single"]["total_tokens"] for item in results)
multi_tokens = sum(item["multi"]["total_tokens"] for item in results)
single_cost = round(sum(item["single"]["cost"] for item in results), 5)
multi_cost = round(sum(item["multi"]["cost"] for item in results), 5)
summary = {
    "style": STYLE,
    "count": count,
    "single_passed": sum(1 for item in results if item["single"]["passed"]),
    "multi_passed": sum(1 for item in results if item["multi"]["passed"]),
    "single_tokens": single_tokens,
    "multi_tokens": multi_tokens,
    "token_ratio": round(multi_tokens / single_tokens, 2) if single_tokens else 0,
    "single_cache_hit_tokens": sum(item["single"].get("cache_hit_tokens", 0) for item in results),
    "multi_cache_hit_tokens": sum(item["multi"].get("cache_hit_tokens", 0) for item in results),
    "multi_repairs_total": sum(item["multi"]["repairs"] for item in results),
    "multi_llm_calls_total": sum(item["multi"]["llm_calls"] for item in results),
    "single_cost": single_cost,
    "multi_cost": multi_cost,
    "cost_ratio": round(multi_cost / single_cost, 2) if single_cost else 0,
    "single_avg_elapsed": round(sum(item["single"]["elapsed"] for item in results) / count, 2) if count else 0,
    "multi_avg_elapsed": round(sum(item["multi"]["elapsed"] for item in results) / count, 2) if count else 0,
    "single_avg_ratio": round(sum(item["single"]["length_ratio"] for item in results) / count, 3) if count else 0,
    "multi_avg_ratio": round(sum(item["multi"]["length_ratio"] for item in results) / count, 3) if count else 0,
    "diff_count": sum(1 for item in results if item["draft_diff"]),
    "multi_revision_count": sum(1 for item in results if (item["multi"].get("multi_agent") or {}).get("multi_revision_used")),
    "elapsed_all": round(time.perf_counter() - started_all, 1),
}
data = {"summary": summary, "results": results}
OUT_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
HTML_PATH.write_text(_render_html(data), encoding="utf-8")
print("SUMMARY:", json.dumps(summary, ensure_ascii=False))
print("JSON:", OUT_PATH)
print("HTML:", HTML_PATH)
