"""Generate Opus teacher rationales for blog-author-ID SFT.

Teacher generation is contrastive: for each complete provider triple from
Samarth0710/copilot-sdk-blogs, Opus sees blogs A/B/C plus ground-truth labels and
emits per-slot rationale/answer tags:

<reason_why_A>...</reason_why_A><answer_A>CLAUDE</answer_A> ...

The student SFT dataset is built separately by scripts/build_sft_teacher_rationales.py,
which converts each triple into three independent one-blog examples.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset, load_from_disk

DATASET_ID = "Samarth0710/copilot-sdk-blogs"
DEFAULT_MODEL = "claude-opus-4.8"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "blog_author_id_teacher_rationales_trio_tags"
PROVIDERS = ("CLAUDE", "CHATGPT", "GEMINI")
BLOG_MAX_CHARS = 18_000


TEACHER_PROMPT = """You are creating supervised distillation targets for an LLM style-classification task.

You will see THREE blog posts. Each blog has a ground-truth provider label. Use the labels as supervision
and produce concise, concrete style evidence that would help a student model learn provider-specific tells.

Provider labels:
- CLAUDE
- CHATGPT
- GEMINI

Rules:
- You are given the ground-truth labels below. Use them as supervision; your answer tags must match them.
- Focus on observable writing style, structure, rhetoric, formatting, tone, and recurring phrase patterns.
- Do NOT invent facts about the author or generation process.
- Do NOT say "because the label says..." or mention that the label was provided.
- Do NOT output hidden chain-of-thought. Output only concise evidence.
- Return ONLY these tags, in this exact order:
  <reason_why_A>...</reason_why_A>
  <answer_A>CLAUDE|CHATGPT|GEMINI</answer_A>
  <reason_why_B>...</reason_why_B>
  <answer_B>CLAUDE|CHATGPT|GEMINI</answer_B>
  <reason_why_C>...</reason_why_C>
  <answer_C>CLAUDE|CHATGPT|GEMINI</answer_C>
- Each provider must appear exactly once across answer_A/B/C.

### BLOG A
GROUND_TRUTH_LABEL: {a_label}
CATEGORY: {a_category}
TOPIC: {a_topic}
LENGTH: {a_length}
TITLE: {a_title}

{a_content}

### BLOG B
GROUND_TRUTH_LABEL: {b_label}
CATEGORY: {b_category}
TOPIC: {b_topic}
LENGTH: {b_length}
TITLE: {b_title}

{b_content}

### BLOG C
GROUND_TRUTH_LABEL: {c_label}
CATEGORY: {c_category}
TOPIC: {c_topic}
LENGTH: {c_length}
TITLE: {c_title}

{c_content}"""


def provider_label(model: str) -> str | None:
    m = model.lower()
    if "claude" in m:
        return "CLAUDE"
    if "gpt" in m or "chatgpt" in m:
        return "CHATGPT"
    if "gemini" in m:
        return "GEMINI"
    return None


def clean_text(text: str, max_chars: int) -> str:
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text).strip()
    return text[:max_chars]


def group_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (row["category"], row["topic"], row["length_bucket"])


def row_for_prompt(row: dict[str, Any], max_chars: int) -> dict[str, Any]:
    label = provider_label(row["model"])
    if label is None:
        raise ValueError(f"Unknown provider model: {row['model']!r}")
    return {
        "label": label,
        "source_model": row["model"],
        "category": row["category"],
        "topic": row["topic"],
        "slug": row["slug"],
        "length": row["length_bucket"],
        "title": row["title"],
        "content": clean_text(row["content"], max_chars=max_chars),
        "num_words": row.get("num_words"),
        "generated": row.get("generated"),
    }


def build_triples(dataset_name: str, split: str, max_chars: int, seed: int) -> list[dict[str, Any]]:
    ds = load_dataset(dataset_name, split=split)
    grouped: dict[tuple[str, str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    skipped_unknown = 0
    for row in ds:
        label = provider_label(row["model"])
        if label is None:
            skipped_unknown += 1
            continue
        grouped[group_key(row)][label].append(row_for_prompt(row, max_chars=max_chars))

    rng = random.Random(seed)
    triples = []
    for key, by_provider in sorted(grouped.items()):
        if not all(by_provider[p] for p in PROVIDERS):
            continue
        chosen = {p: rng.choice(by_provider[p]) for p in PROVIDERS}
        slots = list(PROVIDERS)
        rng.shuffle(slots)
        rows = {chr(ord("A") + i): chosen[p] for i, p in enumerate(slots)}
        triples.append({"triple_id": "|".join(key), "key": key, "rows": rows})
    print(
        f"Loaded {len(ds)} rows from {dataset_name}:{split}; "
        f"built {len(triples)} complete triples; skipped_unknown={skipped_unknown}",
        flush=True,
    )
    return triples


def parse_trio_completion(completion: str, expected: dict[str, str]) -> dict[str, Any]:
    completion = completion.strip()
    parsed: dict[str, dict[str, str]] = {}
    for slot in ("A", "B", "C"):
        reason_match = re.search(rf"<reason_why_{slot}>(.*?)</reason_why_{slot}>", completion, flags=re.S)
        answer_match = re.search(rf"<answer_{slot}>(.*?)</answer_{slot}>", completion, flags=re.S)
        if not reason_match or not answer_match:
            raise ValueError(f"Missing reason/answer tags for slot {slot}")
        reason = reason_match.group(1).strip()
        answer = answer_match.group(1).strip().upper()
        if answer not in PROVIDERS:
            raise ValueError(f"Invalid answer for slot {slot}: {answer!r}")
        if answer != expected[slot]:
            raise ValueError(f"Teacher answer mismatch for {slot}: got {answer}, expected {expected[slot]}")
        if len(re.findall(r"[A-Za-z]+", reason)) < 20:
            raise ValueError(f"Teacher rationale for {slot} is too short")
        parsed[slot] = {"reason": reason, "answer": answer}

    assigned = [parsed[s]["answer"] for s in ("A", "B", "C")]
    if sorted(assigned) != sorted(PROVIDERS):
        raise ValueError(f"Teacher did not assign each provider exactly once: {assigned}")

    canonical_completion = "\n".join(
        [
            f"<reason_why_{slot}>\n{parsed[slot]['reason']}\n</reason_why_{slot}>\n"
            f"<answer_{slot}>{parsed[slot]['answer']}</answer_{slot}>"
            for slot in ("A", "B", "C")
        ]
    )
    return {"completion": canonical_completion, "parsed": parsed}


def teacher_prompt(triple: dict[str, Any]) -> str:
    rows = triple["rows"]
    data = {}
    for slot in ("A", "B", "C"):
        row = rows[slot]
        prefix = slot.lower()
        data[f"{prefix}_label"] = row["label"]
        data[f"{prefix}_category"] = row["category"]
        data[f"{prefix}_topic"] = row["topic"]
        data[f"{prefix}_length"] = row["length"]
        data[f"{prefix}_title"] = row["title"]
        data[f"{prefix}_content"] = row["content"]
    return TEACHER_PROMPT.format(**data)


async def deny_tools(input: dict[str, Any]) -> dict[str, Any]:
    return {
        "permissionDecision": "deny",
        "additionalContext": "This job is text-only. Do not call tools; answer from the prompt.",
    }


async def call_copilot(prompt: str, model: str, timeout_s: int) -> str:
    from copilot import CopilotClient
    from copilot.session_events import AssistantMessageData, SessionIdleData

    github_token = os.environ.get("COPILOT_GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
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


async def annotate_one(
    triple: dict[str, Any],
    model: str,
    timeout_s: int,
    retries: int,
    dry_run: bool,
) -> dict[str, Any]:
    expected = {slot: triple["rows"][slot]["label"] for slot in ("A", "B", "C")}
    if dry_run:
        completion = "\n".join(
            [
                f"<reason_why_{slot}>\nDry-run rationale for {expected[slot]} on slot {slot}, "
                "comparing it against the other two blogs. This placeholder validates dataset plumbing.\n"
                f"</reason_why_{slot}>\n<answer_{slot}>{expected[slot]}</answer_{slot}>"
                for slot in ("A", "B", "C")
            ]
        )
        parsed = parse_trio_completion(completion, expected=expected)
        return {**triple, "teacher_model": "dry-run", "raw_response": None, **parsed}

    prompt = teacher_prompt(triple)
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            raw_response = await call_copilot(prompt, model=model, timeout_s=timeout_s)
            parsed = parse_trio_completion(raw_response, expected=expected)
            return {**triple, "teacher_model": model, "raw_response": raw_response, **parsed}
        except Exception as e:
            last_error = e
            if attempt < retries:
                await asyncio.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"Failed triple {triple['triple_id']} after {retries} attempts: {last_error}") from last_error


def load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    done = {}
    with path.open() as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                done[rec["triple_id"]] = rec
    return done


def append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def materialize_datasets(records: list[dict[str, Any]], out_dir: Path) -> None:
    rows = []
    for rec in records:
        rows.append({"prompt": "", "completion": rec["completion"], "rows": rec["rows"], "info": rec["key"]})
    Dataset.from_list(rows).save_to_disk(str(out_dir / "trio_sft"))
    Dataset.from_list(records).save_to_disk(str(out_dir / "teacher_triples"))
    print(f"Saved {len(rows)} trio SFT rows to {out_dir / 'trio_sft'}", flush=True)
    print(f"Saved {len(records)} raw teacher triples to {out_dir / 'teacher_triples'}", flush=True)


def push_datasets(out_dir: Path, hub_repo: str) -> None:
    load_from_disk(str(out_dir / "trio_sft")).push_to_hub(hub_repo, config_name="trio_sft")
    load_from_disk(str(out_dir / "teacher_triples")).push_to_hub(hub_repo, config_name="teacher_triples")
    print(f"Pushed configs trio_sft and teacher_triples to {hub_repo}", flush=True)


def load_triple_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ids.add(json.loads(line)["triple_id"])
    return ids


def load_triples_jsonl(path: Path) -> list[dict[str, Any]]:
    triples = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                triples.append(json.loads(line))
    print(f"Loaded {len(triples)} triple specs from {path}", flush=True)
    return triples


async def run(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    checkpoint = out_dir / "teacher_triples.jsonl"
    if args.triples_jsonl:
        triples = load_triples_jsonl(Path(args.triples_jsonl))
    else:
        triples = build_triples(args.dataset, args.split, max_chars=args.max_blog_chars, seed=args.seed)
        if args.exclude_jsonl:
            exclude = load_triple_ids(Path(args.exclude_jsonl))
            before = len(triples)
            triples = [t for t in triples if t["triple_id"] not in exclude]
            print(f"Excluded {before - len(triples)} triples already in {args.exclude_jsonl}", flush=True)
        if args.holdout_triples is not None:
            rng = random.Random(args.holdout_seed)
            pool = list(triples)
            rng.shuffle(pool)
            triples = pool[: args.holdout_triples]
            print(
                f"Selected {len(triples)} holdout triples (seed={args.holdout_seed}) from {len(pool)} candidates",
                flush=True,
            )
        elif args.limit_triples is not None:
            triples = triples[: args.limit_triples]

    completed = load_checkpoint(checkpoint)
    print(f"Resuming from {len(completed)} checkpointed triples at {checkpoint}", flush=True)

    pending = [(i, triple) for i, triple in enumerate(triples, start=1) if triple["triple_id"] not in completed]
    write_lock = asyncio.Lock()
    semaphore = asyncio.Semaphore(args.concurrency)

    async def process_one(i: int, triple: dict[str, Any]) -> None:
        async with semaphore:
            t0 = time.time()
            rec = await annotate_one(
                triple,
                model=args.model,
                timeout_s=args.timeout_s,
                retries=args.retries,
                dry_run=args.dry_run,
            )
            async with write_lock:
                if rec["triple_id"] not in completed:
                    append_jsonl(checkpoint, rec)
                    completed[rec["triple_id"]] = rec
            print(f"[{i}/{len(triples)}] annotated {rec['triple_id']} in {time.time() - t0:.1f}s", flush=True)

    if pending:
        print(f"Annotating {len(pending)} triples with concurrency={args.concurrency}", flush=True)
        tasks = [asyncio.create_task(process_one(i, triple)) for i, triple in pending]
        for task in asyncio.as_completed(tasks):
            await task

    ordered_records = [completed[t["triple_id"]] for t in triples if t["triple_id"] in completed]
    materialize_datasets(ordered_records, out_dir)
    if args.push_to_hub:
        push_datasets(out_dir, args.hub_repo)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DATASET_ID)
    parser.add_argument("--split", default="train")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--hub-repo", default="Samarth0710/copilot-sdk-blogs-teacher-rationales")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--triples-jsonl",
        default="",
        help="Pre-built triple specs (e.g. OOD val_ood blogs); skips HF dataset loading",
    )
    parser.add_argument("--limit-triples", type=int, default=None)
    parser.add_argument(
        "--holdout-triples",
        type=int,
        default=None,
        help="Randomly sample N triples for eval (uses --holdout-seed; ignores --limit-triples)",
    )
    parser.add_argument("--holdout-seed", type=int, default=42)
    parser.add_argument(
        "--exclude-jsonl",
        default="",
        help="Skip triple_ids present in this teacher_triples.jsonl (e.g. SFT training set)",
    )
    parser.add_argument("--max-blog-chars", type=int, default=BLOG_MAX_CHARS)
    parser.add_argument("--timeout-s", type=int, default=600)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
