"""Run GT-referenced LLM judge eval on blog-author reasoning.

Compares model <reason_why> against Opus teacher ground-truth reasoning on the
same full blog. Judge uses Claude Opus via GitHub Copilot.

See data/blog_author_id_reason_judge/README.md for full usage.

Usage:
    export GH_TOKEN=$(gh auth token)

    .venv/bin/python scripts/run_reason_judge_eval.py --demo-one --out /tmp/demo.json

    .venv/bin/python scripts/run_reason_judge_eval.py \\
        --model /path/to/checkpoint --prompt-style sft \\
        --out outputs/reason_judge/ood_eval.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_SET = REPO_ROOT / "data/blog_author_id_reason_judge/eval_set.jsonl"
DEFAULT_RUBRIC = REPO_ROOT / "data/blog_author_id_reason_judge/rubric.json"
DEFAULT_JUDGE_MODEL = "claude-opus-4.8"

LABELS = ("CLAUDE", "CHATGPT", "GEMINI")
ANS_RE = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)
REASON_RE = re.compile(r"<reason_why>(.*?)</reason_why>", re.S | re.I)

SFT_SYSTEM_PROMPT = """You are an expert style analyst. Given a blog post, identify which AI provider wrote it.

Possible providers: CLAUDE, CHATGPT, GEMINI.

Return exactly:
<reason_why>
Briefly cite concrete surface-style evidence from the blog.
</reason_why>
<answer>CLAUDE|CHATGPT|GEMINI</answer>"""

SYSTEM_PROMPT_3WAY = """You are an expert forensic analyst of AI-generated text.

## TASK
You will be given a piece of text. It was written by exactly one of these three AI providers. Identify which one:
- CLAUDE — Anthropic's Claude
- CHATGPT — OpenAI's ChatGPT
- GEMINI — Google's Gemini

Examine the text from any angle you find useful. Judge only HOW the text is written, never WHAT it is about.

## OUTPUT FORMAT
Respond using exactly these two tags, nothing outside them:

<reason_why>
2-4 sentences. State only the most decisive evidence for your conclusion. Be specific and grounded in the text.
</reason_why>

<answer>
Exactly one of: CLAUDE / CHATGPT / GEMINI
Confidence: HIGH / MEDIUM / LOW
</answer>"""

JUDGE_SYSTEM = """You are a strict reference-based evaluator for AI writing-style rationales.

You compare a model's reasoning to a teacher ground-truth reference on the SAME blog.
Output ONLY valid JSON. No markdown fences, no commentary outside JSON.
Do NOT call tools. Do NOT write prose outside the JSON object.

Rules:
- Score how well the model captures the teacher's style evidence and discriminating tells.
- Paraphrase is fine; verbatim match is NOT required.
- Penalize topic summaries, generic praise, contradictions of teacher-grounded claims, and invented meta.
- Judge reasoning quality relative to the teacher reference, not your own classification."""

JUDGE_USER_TEMPLATE = """## Task
Compare the model-generated reasoning to the teacher ground-truth reference for the same blog.

## Full blog
{full_blog}

## Teacher ground-truth (reference)
<reason_why>
{gt_reason_why}
</reason_why>
<answer>{gt_answer}</answer>

## Model-generated (to evaluate)
{completion}

## Rubric — compare model vs teacher reference
{criteria_block}

## Scoring guide
{scoring_guide}

Return ONLY this JSON object (use the criterion names exactly; every score MUST be a number 0.0-1.0, never prose):
{{"scores": {scores_template}, "total": 0.0, "notes": "brief comparison of model vs teacher"}}

Compute "total" as the weighted sum using the criterion weights."""


def parse_pred(text: str) -> str:
    m = ANS_RE.search(text)
    seg = m.group(1) if m else text
    seg_u = seg.upper()
    found = [label for label in LABELS if re.search(r"\b" + label + r"\b", seg_u)]
    if len(found) == 1:
        return found[0]
    for label in LABELS:
        if re.search(r"\b" + label + r"\b", text.upper()):
            return label
    return "NONE"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_rubric(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_reason(text: str) -> str:
    m = REASON_RE.search(text)
    return m.group(1).strip() if m else ""


def format_checks(completion: str) -> dict:
    reason = extract_reason(completion)
    answer_m = ANSWER_RE.search(completion)
    sentences = [s.strip() for s in re.split(r"[.!?]+", reason) if s.strip()]
    return {
        "has_reason_block": bool(reason),
        "has_answer_block": bool(answer_m),
        "starts_with_reason_tag": completion.lstrip().lower().startswith("<reason_why>"),
        "reason_sentence_count": len(sentences),
        "reason_word_count": len(re.findall(r"[A-Za-z]+", reason)),
    }


def student_completion_from_gt(row: dict) -> str:
    return f"<reason_why>\n{row['gt_reason_why']}\n</reason_why>\n<answer>{row['gt_answer']}</answer>"


def weak_student_completion(row: dict) -> str:
    return (
        f"<reason_why>\nThis blog discusses {row['info']['topic']} in a clear and professional way. "
        "The writing is well organized and explains the subject accurately.\n</reason_why>\n"
        f"<answer>{row['gold_label']}</answer>"
    )


def build_judge_prompt(row: dict, completion: str, rubric: dict) -> str:
    criteria_lines = []
    for name, spec in rubric["criteria"].items():
        criteria_lines.append(f"- {name} (weight {spec['weight']}): {spec['description']}")
    guide_lines = [f"  {k}: {v}" for k, v in rubric["scoring_guide"].items()]
    scores_template = ", ".join(f'"{k}": 0.0' for k in rubric["criteria"])
    user = JUDGE_USER_TEMPLATE.format(
        full_blog=row["question"],
        gt_reason_why=row["gt_reason_why"],
        gt_answer=row["gt_answer"],
        completion=completion,
        criteria_block="\n".join(criteria_lines),
        scoring_guide="\n".join(guide_lines),
        scores_template=scores_template,
    )
    return f"{JUDGE_SYSTEM}\n\n{user}"


def parse_judge_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"Judge returned no JSON object: {text[:200]!r}")
    payload = json.loads(text[start : end + 1])
    if "scores" not in payload:
        raise ValueError(f"Judge JSON missing 'scores': {payload}")

    scores: dict[str, float] = {}
    for key, value in payload["scores"].items():
        if isinstance(value, (int, float)):
            scores[key] = float(value)
            continue
        if isinstance(value, str):
            try:
                scores[key] = float(value)
            except ValueError:
                # Opus sometimes puts prose in a score field; treat as missing.
                continue
    if not scores:
        raise ValueError(f"Judge JSON has no numeric scores: {payload}")
    payload["scores"] = scores
    return payload


def weighted_total(scores: dict[str, float], rubric: dict) -> float:
    total = 0.0
    for name, spec in rubric["criteria"].items():
        total += float(scores.get(name, 0.0)) * float(spec["weight"])
    return round(total, 4)


def copilot_token() -> str | None:
    return os.environ.get("COPILOT_GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")


async def deny_tools(_input: dict[str, Any]) -> dict[str, Any]:
    return {
        "permissionDecision": "deny",
        "additionalContext": "This job is text-only. Do not call tools; answer from the prompt.",
    }


async def call_copilot(prompt: str, model: str, timeout_s: int) -> str:
    from copilot import CopilotClient
    from copilot.session_events import AssistantMessageData, SessionIdleData

    github_token = copilot_token()
    client_kwargs: dict[str, Any] = {"working_directory": str(Path.cwd())}
    if github_token:
        client_kwargs.update(github_token=github_token, use_logged_in_user=False)

    async with CopilotClient(**client_kwargs) as client:
        async with await client.create_session(
            on_permission_request=deny_tools,
            model=model,
            streaming=False,
            infinite_sessions={"enabled": False},
        ) as session:
            done = asyncio.Event()
            messages: list[str] = []

            def on_event(event: Any) -> None:
                match event.data:
                    case AssistantMessageData() as data:
                        if data.content:
                            messages.append(data.content)
                    case SessionIdleData():
                        done.set()

            session.on(on_event)
            await session.send(prompt)
            await asyncio.wait_for(done.wait(), timeout=timeout_s)

    if not messages:
        raise RuntimeError("Copilot session returned no assistant message")
    return messages[-1]


async def judge_completion_async(
    row: dict,
    completion: str,
    rubric: dict,
    *,
    model: str,
    timeout_s: int,
    max_retries: int = 2,
) -> dict:
    prompt = build_judge_prompt(row, completion, rubric)
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            raw = await call_copilot(prompt, model=model, timeout_s=timeout_s)
            parsed = parse_judge_json(raw)
            scores = {k: float(v) for k, v in parsed["scores"].items()}
            total = parsed.get("total")
            if total is None:
                total = weighted_total(scores, rubric)
            return {
                "scores": scores,
                "total": round(float(total), 4),
                "notes": parsed.get("notes", ""),
                "raw_response": raw,
            }
        except Exception as exc:
            last_err = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Judge failed after retries: {last_err}") from last_err


def generate_completions(
    eval_rows: list[dict],
    model: str,
    *,
    system_prompt: str,
    tp: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> list[str]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    prompts = []
    for row in eval_rows:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": row["question"]},
        ]
        prompts.append(
            tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )

    llm = LLM(
        model=model,
        tensor_parallel_size=tp,
        max_model_len=16384,
        gpu_memory_utilization=0.9,
        trust_remote_code=True,
        enforce_eager=False,
    )
    sp = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=0,
    )
    outs = llm.generate(prompts, sp)
    return [o.outputs[0].text for o in outs]


def summarize_results(rows: list[dict], rubric: dict) -> dict:
    n = len(rows)
    label_correct = sum(1 for r in rows if r.get("label_correct")) / max(n, 1)
    judge_totals = [r["judge"]["total"] for r in rows if r.get("judge")]
    by_criterion: dict[str, list[float]] = {k: [] for k in rubric["criteria"]}
    for row in rows:
        if not row.get("judge"):
            continue
        for k, v in row["judge"]["scores"].items():
            by_criterion.setdefault(k, []).append(float(v))

    criterion_means = {
        k: round(statistics.mean(v), 4) if v else float("nan") for k, v in by_criterion.items()
    }
    by_label: dict[str, list[float]] = {label: [] for label in LABELS}
    for row in rows:
        if row.get("judge"):
            by_label[row["gold_label"]].append(row["judge"]["total"])

    return {
        "n": n,
        "label_accuracy": round(label_correct, 4),
        "reason_vs_teacher_mean": round(statistics.mean(judge_totals), 4) if judge_totals else float("nan"),
        "reason_vs_teacher_median": round(statistics.median(judge_totals), 4) if judge_totals else float("nan"),
        "criterion_means": criterion_means,
        "reason_vs_teacher_by_label": {
            label: round(statistics.mean(scores), 4) if scores else float("nan")
            for label, scores in by_label.items()
        },
    }


async def run_demo_one_async(args: argparse.Namespace, rubric: dict, eval_rows: list[dict]) -> None:
    row = eval_rows[0]
    print("=" * 72)
    print(f"Demo sample: {row['id']}")
    print(f"Gold label: {row['gold_label']} | topic: {row['info']['topic']}")
    print(f"Blog length: {len(row['question'])} chars")
    print(f"Judge model: {args.judge_model} (via Copilot)")
    print("\n--- Teacher GT reasoning ---")
    print(row["gt_reason_why"][:800], ("..." if len(row["gt_reason_why"]) > 800 else ""))

    weak = weak_student_completion(row)
    gt_copy = student_completion_from_gt(row)

    for name, completion in [("gt_copy", gt_copy), ("weak_student", weak)]:
        print(f"\n--- Judging: {name} ---")
        judged = await judge_completion_async(
            row,
            completion,
            rubric,
            model=args.judge_model,
            timeout_s=args.judge_timeout_s,
        )
        pred = parse_pred(completion)
        print(f"parsed_label={pred} label_correct={pred == row['gold_label']}")
        print(json.dumps({k: v for k, v in judged.items() if k != "raw_response"}, indent=2))


async def judge_all_async(
    results: list[dict],
    rubric: dict,
    *,
    model: str,
    timeout_s: int,
) -> None:
    for row in results:
        row["judge"] = await judge_completion_async(
            row,
            row["completion"],
            rubric,
            model=model,
            timeout_s=timeout_s,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_SET)
    ap.add_argument("--rubric", type=Path, default=DEFAULT_RUBRIC)
    ap.add_argument("--model", default="", help="Model/checkpoint for vLLM generation")
    ap.add_argument("--completions", type=Path, default=None, help="Skip generation; load completions JSONL")
    ap.add_argument("--out", type=Path, required=True, help="Summary JSON output path")
    ap.add_argument("--details-out", type=Path, default=None, help="Per-example JSONL (default: <out>.jsonl)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--prompt-style", choices=["sft", "3way"], default="sft")
    ap.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", DEFAULT_JUDGE_MODEL))
    ap.add_argument("--judge-timeout-s", type=int, default=600)
    ap.add_argument("--skip-judge", action="store_true", help="Generate/save completions only")
    ap.add_argument("--dry-run-judge", action="store_true", help="Print one judge prompt and exit")
    ap.add_argument("--demo-one", action="store_true", help="Run judge sanity check on 1 sample")
    args = ap.parse_args()

    rubric = load_rubric(args.rubric)
    if not args.eval_set.exists():
        raise SystemExit(
            f"Eval set not found at {args.eval_set}. Run:\n"
            f"  uv run python scripts/build_reason_judge_eval_set.py --per-label 2"
        )

    eval_rows = load_jsonl(args.eval_set)
    if args.limit:
        eval_rows = eval_rows[: args.limit]

    if args.dry_run_judge:
        sample = eval_rows[0]
        print(build_judge_prompt(sample, weak_student_completion(sample), rubric))
        return

    if args.demo_one or not args.skip_judge:
        if not copilot_token():
            raise SystemExit(
                "Set COPILOT_GITHUB_TOKEN, GH_TOKEN, or GITHUB_TOKEN for Copilot judge scoring"
            )

    if args.demo_one:
        asyncio.run(run_demo_one_async(args, rubric, eval_rows))
        return

    system_prompt = SFT_SYSTEM_PROMPT if args.prompt_style == "sft" else SYSTEM_PROMPT_3WAY

    if args.completions:
        comp_rows = load_jsonl(args.completions)
        by_id = {r["id"]: r["completion"] for r in comp_rows}
        completions = [by_id[row["id"]] for row in eval_rows]
    else:
        if not args.model:
            ap.error("Provide --model for generation or --completions to judge existing outputs")
        completions = generate_completions(
            eval_rows,
            args.model,
            system_prompt=system_prompt,
            tp=args.tp,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
        )

    results: list[dict] = []
    for row, completion in zip(eval_rows, completions):
        pred = parse_pred(completion)
        results.append(
            {
                **row,
                "completion": completion,
                "parsed_label": pred,
                "label_correct": pred == row["gold_label"],
                "reason_text": extract_reason(completion),
                "format_checks": format_checks(completion),
            }
        )

    details_path = args.details_out or args.out.with_suffix(".jsonl")
    if args.skip_judge:
        write_jsonl(details_path, results)
        summary = summarize_results(results, rubric)
        summary["details"] = str(details_path)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print(f"wrote {details_path}")
        return

    asyncio.run(
        judge_all_async(
            results,
            rubric,
            model=args.judge_model,
            timeout_s=args.judge_timeout_s,
        )
    )

    write_jsonl(details_path, results)
    summary = summarize_results(results, rubric)
    summary["model"] = args.model or str(args.completions)
    summary["judge_model"] = args.judge_model
    summary["judge_backend"] = "copilot"
    summary["eval_set"] = str(args.eval_set)
    summary["details"] = str(details_path)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out}")
    print(f"wrote {details_path}")


if __name__ == "__main__":
    main()
