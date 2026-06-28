"""Generate fresh eval corpus: 100 topics × 3 provider blogs (300 total) + Opus teacher GT.

Mirrors the SFT teacher pipeline but on wholly new topics/blogs not in copilot-sdk-blogs:
  1. Plan 100 novel topics (diverse categories like the training set)
  2. Write 3 blogs per topic — one each from CLAUDE / CHATGPT / GEMINI models
  3. Contrastive Opus teacher rationales on each triple (same prompt as SFT)
  4. Explode → 300-row eval_set.jsonl for the reasoning judge

Usage:
    export GH_TOKEN=$(gh auth token)
    uv run python data/generate_ood_eval_set.py --topics 100
    uv run python data/generate_ood_eval_set.py --phase blogs --topics 100
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
SFT_TEACHER = REPO_ROOT / "data/blog_author_id_teacher_rationales_trio_tags/teacher_triples.jsonl"
OUT_DIR = REPO_ROOT / "data/blog_author_id_reason_judge"
DEFAULT_TOPICS = OUT_DIR / "ood_topics.jsonl"
DEFAULT_BLOGS = OUT_DIR / "ood_blogs.jsonl"
DEFAULT_TEACHER = OUT_DIR / "teacher_triples.jsonl"
DEFAULT_OUT = OUT_DIR / "eval_set.jsonl"
DATASET_ID = "Samarth0710/copilot-sdk-blogs"
PROVIDERS = ("CLAUDE", "CHATGPT", "GEMINI")
PROVIDER_MODEL = {
    "CLAUDE": "claude-opus-4.8",
    "CHATGPT": "gpt-5.5",
    "GEMINI": "gemini-3.1-pro-preview",
}
BLOG_MAX_CHARS = 18_000

TRAINING_CATEGORIES = (
    "stem",
    "philosophy",
    "history",
    "politics",
    "deep-learning-ai",
    "psychology-and-behavior",
    "economics-systems",
    "medicine-public-health",
    "literature-cultural-theory",
    "law-and-jurisprudence",
    "art-architecture-design",
    "education-and-pedagogy",
    "cognitive-science-neuroscience",
    "linguistics-and-language",
    "religion-and-theology",
)

TOPIC_PLAN_PROMPT = """Generate {count} NOVEL long-form blog topic titles for an eval holdout set.

Use categories like a humanities/science essay corpus. Valid category slugs:
{category_list}

Rules:
- Each title must be a specific, essay-worthy topic (not generic).
- Do NOT repeat or closely paraphrase any title from EXISTING TOPICS below.
- Mix categories and length buckets (short ~2800 words, long ~5500 words).
- Return ONLY a JSON array:
  [{{"category": "stem", "topic": "Title Here", "length": "short"|"long"}}, ...]

EXISTING TOPICS (do not repeat):
{existing_sample}"""

BLOG_WRITER_PROMPT = """Write a long-form blog post in markdown.

Category: {category}
Topic: {topic}
Target length: about {word_target} words ({length} form)

Requirements:
- Start with a single markdown H1 title line: # Your Title
- Use multiple H2 sections with substantive prose (not bullet-only outlines)
- Write in your natural voice
- Do NOT mention AI, models, or authorship
- Do NOT include YAML frontmatter or code fences wrapping the whole post
- Output ONLY the markdown blog body"""


def _load_teacher_gen():
    path = Path(__file__).resolve().parent / "generate_blog_teacher_rationales.py"
    spec = importlib.util.spec_from_file_location("teacher_gen", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clean_text(text: str, max_chars: int = BLOG_MAX_CHARS) -> str:
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text).strip()
    return text[:max_chars]


def extract_title(content: str) -> str:
    for line in content.splitlines():
        line = line.strip()
        if line.startswith("# "):
            return line[2:].strip()
    return ""


def slugify(topic: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")


def content_hash(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()


def triple_id(spec: dict) -> str:
    return f"{spec['category']}|{spec['topic']}|{spec['length']}"


def blog_row_id(spec: dict, label: str) -> str:
    return f"{triple_id(spec)}|{label}"


def load_sft_content_hashes(path: Path) -> set[str]:
    hashes: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                for slot in "ABC":
                    hashes.add(content_hash(rec["rows"][slot]["content"]))
    return hashes


def load_existing_topic_titles() -> set[str]:
    ds = load_dataset(DATASET_ID, split="train")
    return {re.sub(r"\s+", " ", r["topic"].lower().strip()) for r in ds}


def parse_json_array(text: str) -> list[dict]:
    match = re.search(r"\[.*\]", text.strip(), flags=re.S)
    if not match:
        raise ValueError("No JSON array in topic plan response")
    items = json.loads(match.group(0))
    if not isinstance(items, list):
        raise ValueError("Topic plan is not a JSON array")
    return items


def word_target(length: str) -> int:
    return 2800 if length == "short" else 5500


def validate_blog(content: str, min_words: int = 1200) -> str:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```[a-z]*\n", "", content)
        content = re.sub(r"\n```$", "", content).strip()
    if len(content.split()) < min_words:
        raise ValueError(f"Blog too short: {len(content.split())} words")
    if not content.startswith("#"):
        raise ValueError("Blog missing markdown H1 title")
    return clean_text(content)


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def blog_to_row(spec: dict, label: str, content: str, source_model: str) -> dict[str, Any]:
    return {
        "label": label,
        "source_model": source_model,
        "category": spec["category"],
        "topic": spec["topic"],
        "slug": spec["slug"],
        "length": spec["length"],
        "title": extract_title(content),
        "content": content,
    }


def blog_checkpoint_to_row(rec: dict) -> dict[str, Any]:
    if "row" in rec:
        return rec["row"]
    return {
        "label": rec["gold_label"],
        "source_model": rec["source_model"],
        "category": rec["category"],
        "topic": rec["topic"],
        "slug": rec["slug"],
        "length": rec["length"],
        "title": rec["title"],
        "content": rec["question"],
    }


def complete_topic_specs(topic_rows: list[dict], blogs_done: dict[str, dict]) -> list[dict]:
    complete = []
    for spec in topic_rows:
        if all(blog_row_id(spec, label) in blogs_done for label in PROVIDERS):
            complete.append(spec)
    return complete


def assemble_triple(spec: dict, blogs_by_label: dict[str, dict], seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    slots = list(PROVIDERS)
    rng.shuffle(slots)
    rows = {chr(ord("A") + i): blog_checkpoint_to_row(blogs_by_label[p]) for i, p in enumerate(slots)}
    tid = triple_id(spec)
    return {"triple_id": tid, "key": [spec["category"], spec["topic"], spec["length"]], "rows": rows}


def explode_teacher_records(records: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for rec in records:
        for slot in "ABC":
            blog = rec["rows"][slot]
            parsed = rec["parsed"][slot]
            label = blog["label"]
            rows.append(
                {
                    "id": f"{rec['triple_id']}|{slot}",
                    "triple_id": rec["triple_id"],
                    "slot": slot,
                    "gold_label": label,
                    "question": blog["content"],
                    "gt_reason_why": parsed["reason"],
                    "gt_answer": label,
                    "info": {
                        "category": blog["category"],
                        "topic": blog["topic"],
                        "source_model": blog["source_model"],
                        "length": blog["length"],
                        "slug": blog.get("slug"),
                        "title": blog.get("title"),
                        "teacher_model": rec.get("teacher_model"),
                        "ood_generated": True,
                    },
                }
            )
    return rows


async def plan_topics(*, teacher_gen, count: int, model: str, timeout_s: int, dry_run: bool) -> list[dict]:
    existing = sorted(load_existing_topic_titles())
    rng = random.Random(0)
    sample = rng.sample(existing, min(100, len(existing)))
    prompt = TOPIC_PLAN_PROMPT.format(
        count=count + 30,
        category_list=", ".join(TRAINING_CATEGORIES),
        existing_sample="\n".join(f"- {t}" for t in sample),
    )
    if dry_run:
        planned = [
            {
                "category": TRAINING_CATEGORIES[i % len(TRAINING_CATEGORIES)],
                "topic": f"Eval Holdout Topic {i}: New Perspectives on Institutional Change",
                "length": "short" if i % 2 else "long",
            }
            for i in range(count)
        ]
    else:
        raw = await teacher_gen.call_copilot(prompt, model=model, timeout_s=timeout_s)
        items = parse_json_array(raw)
        seen: set[str] = set()
        planned = []
        valid_cats = set(TRAINING_CATEGORIES)
        for item in items:
            category = item["category"].strip()
            topic = item["topic"].strip()
            length = item.get("length", "short").strip()
            if category not in valid_cats:
                continue
            if length not in ("short", "long"):
                length = "short"
            norm = re.sub(r"\s+", " ", topic.lower().strip())
            if norm in existing or norm in seen:
                continue
            seen.add(norm)
            planned.append({"category": category, "topic": topic, "length": length})
        if len(planned) < count:
            raise ValueError(f"Topic plan returned {len(planned)} novel topics, need {count}")

    return [{**t, "slug": slugify(t["topic"])} for t in planned[:count]]


async def write_blog(
    spec: dict,
    label: str,
    *,
    teacher_gen,
    timeout_s: int,
    retries: int,
    dry_run: bool,
) -> dict:
    model = PROVIDER_MODEL[label]
    if dry_run:
        body = (
            f"# {spec['topic']}\n\n"
            f"A {label} voice on {spec['topic']} in {spec['category']}. "
            + " ".join(["Analytical prose with section depth."] * 250)
        )
        content = validate_blog(body, min_words=200)
        return {"id": blog_row_id(spec, label), "row": blog_to_row(spec, label, content, model)}

    prompt = BLOG_WRITER_PROMPT.format(
        category=spec["category"],
        topic=spec["topic"],
        length=spec["length"],
        word_target=word_target(spec["length"]),
    )
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            raw = await teacher_gen.call_copilot(prompt, model=model, timeout_s=timeout_s)
            content = validate_blog(raw)
            return {"id": blog_row_id(spec, label), "row": blog_to_row(spec, label, content, model)}
        except Exception as e:
            last_error = e
            if attempt < retries:
                await asyncio.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"Failed blog {blog_row_id(spec, label)} after {retries} attempts: {last_error}") from last_error


async def run(args: argparse.Namespace) -> None:
    teacher_gen = _load_teacher_gen()
    sft_hashes = load_sft_content_hashes(Path(args.sft_teacher))
    phase = args.phase
    n_topics = args.topics

    topics_path = Path(args.topics_file)
    if phase in ("all", "topics"):
        if topics_path.exists() and not args.regenerate_topics:
            topic_rows = load_jsonl(topics_path)
            print(f"Loaded {len(topic_rows)} topics from {topics_path}", flush=True)
        else:
            print(f"Planning {n_topics} novel topics...", flush=True)
            topic_rows = await plan_topics(
                teacher_gen=teacher_gen,
                count=n_topics,
                model=args.model,
                timeout_s=args.timeout_s,
                dry_run=args.dry_run,
            )
            with topics_path.open("w", encoding="utf-8") as f:
                for row in topic_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"Wrote {len(topic_rows)} topics → {topics_path}", flush=True)
        if phase == "topics":
            return
    else:
        topic_rows = load_jsonl(topics_path)
    if len(topic_rows) < n_topics:
        raise ValueError(f"Need {n_topics} topics, found {len(topic_rows)}")

    topic_rows = topic_rows[:n_topics]
    blogs_path = Path(args.blogs)
    blogs_done = {r["id"]: r for r in load_jsonl(blogs_path)}

    if args.complete_triples_only:
        complete = complete_topic_specs(topic_rows, blogs_done)
        print(f"complete triples: {len(complete)}/{len(topic_rows)}", flush=True)
        topic_rows = complete
        if not topic_rows:
            raise ValueError("No complete triples (all 3 providers) in blog checkpoint")

    if phase in ("all", "blogs"):
        pending: list[tuple[str, dict, str]] = []
        for spec in topic_rows:
            for label in PROVIDERS:
                rid = blog_row_id(spec, label)
                if rid not in blogs_done:
                    pending.append((rid, spec, label))

        write_lock = asyncio.Lock()
        sem = asyncio.Semaphore(args.concurrency)

        async def gen_blog(i: int, rid: str, spec: dict, label: str) -> None:
            async with sem:
                t0 = time.time()
                rec = await write_blog(
                    spec,
                    label,
                    teacher_gen=teacher_gen,
                    timeout_s=args.timeout_s,
                    retries=args.retries,
                    dry_run=args.dry_run,
                )
                if content_hash(rec["row"]["content"]) in sft_hashes:
                    raise RuntimeError(f"Generated blog {rid} overlaps SFT corpus")
                async with write_lock:
                    if rid not in blogs_done:
                        append_jsonl(blogs_path, rec)
                        blogs_done[rid] = rec
                print(f"[blog {i}/{len(pending)}] {rid} in {time.time()-t0:.1f}s", flush=True)

        if pending:
            print(f"Generating {len(pending)} blogs ({n_topics} topics × 3 providers)...", flush=True)
            tasks = [asyncio.create_task(gen_blog(i, rid, spec, label)) for i, (rid, spec, label) in enumerate(pending, 1)]
            failures: list[str] = []
            for task in asyncio.as_completed(tasks):
                try:
                    await task
                except Exception as e:
                    failures.append(str(e))
                    print(f"blog FAILED: {e}", flush=True)
            if failures:
                print(f"{len(failures)} blog(s) failed; re-run to retry. Continuing with {len(blogs_done)}/{n_topics * 3} ready.", flush=True)
        print(f"blogs ready: {len(blogs_done)} / {n_topics * 3}", flush=True)
        if len(blogs_done) < n_topics * 3:
            if phase == "blogs":
                return
            if not args.complete_triples_only:
                raise ValueError(f"Only {len(blogs_done)}/{n_topics * 3} blogs ready; re-run --phase blogs to finish")

    teacher_path = Path(args.teacher)
    teacher_done = {r["triple_id"]: r for r in load_jsonl(teacher_path)}

    if phase in ("all", "teacher"):
        pending_triples = []
        for i, spec in enumerate(topic_rows):
            tid = triple_id(spec)
            if tid in teacher_done:
                continue
            by_label = {}
            missing = False
            for label in PROVIDERS:
                rid = blog_row_id(spec, label)
                if rid not in blogs_done:
                    missing = True
                    break
                by_label[label] = blogs_done[rid]
            if missing:
                continue
            pending_triples.append((i, assemble_triple(spec, by_label, seed=args.seed + i)))

        write_lock = asyncio.Lock()
        sem = asyncio.Semaphore(args.concurrency)

        async def gen_teacher(i: int, triple: dict) -> None:
            async with sem:
                t0 = time.time()
                rec = await teacher_gen.annotate_one(
                    triple,
                    model=args.model,
                    timeout_s=args.timeout_s,
                    retries=args.retries,
                    dry_run=args.dry_run,
                )
                async with write_lock:
                    if rec["triple_id"] not in teacher_done:
                        append_jsonl(teacher_path, rec)
                        teacher_done[rec["triple_id"]] = rec
                print(f"[teacher {i}/{len(pending_triples)}] {rec['triple_id']} in {time.time()-t0:.1f}s", flush=True)

        if pending_triples:
            print(f"Generating {len(pending_triples)} contrastive teacher triples...", flush=True)
            tasks = [asyncio.create_task(gen_teacher(i, t)) for i, (_, t) in enumerate(pending_triples, 1)]
            failures: list[str] = []
            for task in asyncio.as_completed(tasks):
                try:
                    await task
                except Exception as e:
                    failures.append(str(e))
                    print(f"teacher FAILED: {e}", flush=True)
            if failures:
                print(f"{len(failures)} teacher triple(s) failed; re-run to retry.", flush=True)
        if phase == "teacher" and not args.complete_triples_only:
            print(f"teacher triples ready: {len(teacher_done)}", flush=True)
            return

    ordered_teacher = [teacher_done[triple_id(spec)] for spec in topic_rows if triple_id(spec) in teacher_done]
    if not ordered_teacher:
        raise ValueError("No teacher triples ready")

    eval_rows = explode_teacher_records(ordered_teacher)
    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as f:
        for row in eval_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    overlap = sum(1 for row in eval_rows if content_hash(row["question"]) in sft_hashes)
    by_label = defaultdict(int)
    for row in eval_rows:
        by_label[row["gold_label"]] += 1
    print(f"wrote {len(eval_rows)} eval rows → {out_path}", flush=True)
    print(f"topics={len(topic_rows)} blogs={len(topic_rows)*3} teacher_triples={len(ordered_teacher)}", flush=True)
    print(f"SFT overlap: {overlap}", flush=True)
    print(f"by_label: {dict(by_label)}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("all", "topics", "blogs", "teacher"), default="all")
    p.add_argument("--topics", type=int, default=100, help="Number of topics (→ 3× blogs for eval)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="claude-opus-4.8", help="Opus for topics + contrastive teacher")
    p.add_argument("--sft-teacher", default=str(SFT_TEACHER))
    p.add_argument("--topics-file", default=str(DEFAULT_TOPICS))
    p.add_argument("--blogs", default=str(DEFAULT_BLOGS))
    p.add_argument("--teacher", default=str(DEFAULT_TEACHER))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--complete-triples-only", action="store_true", help="Use only topics with all 3 provider blogs")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--timeout-s", type=int, default=600)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--concurrency", type=int, default=6)
    return p.parse_args()


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
