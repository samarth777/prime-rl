"""Build GT-referenced reasoning judge eval set from teacher triples.

Uses Opus teacher rationales from data/generate_blog_teacher_rationales.py
(teacher_triples.jsonl). Each eval row is one blog with full text + GT reasoning.

Usage:
    # Fresh eval corpus: 100 topics × 3 providers → 300 blogs + contrastive teacher GT
    uv run python data/generate_ood_eval_set.py --topics 100
    # eval_set.jsonl is written directly (300 rows); no build step needed.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEACHER = REPO_ROOT / "data/blog_author_id_reason_judge/teacher_triples/teacher_triples.jsonl"
DEFAULT_OUT = REPO_ROOT / "data/blog_author_id_reason_judge/eval_set.jsonl"
LABELS = ("CLAUDE", "CHATGPT", "GEMINI")


def load_teacher_records(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def explode_triples(records: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for rec in records:
        for slot in "ABC":
            blog = rec["rows"][slot]
            parsed = rec["parsed"][slot]
            label = blog["label"]
            if parsed["answer"] != label:
                raise ValueError(f"{rec['triple_id']} slot {slot}: parsed answer != blog label")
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
                    },
                }
            )
    return rows


def _topic_key(row: dict) -> str:
    info = row["info"]
    return f"{info['category']}|{info['topic']}"


def _select_diverse(rows: list[dict], k: int, rng: random.Random) -> list[dict]:
    if len(rows) <= k:
        return list(rows)

    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_category[row["info"]["category"]].append(row)

    chosen: list[dict] = []
    seen_topics: set[str] = set()
    categories = sorted(by_category)
    rng.shuffle(categories)

    while len(chosen) < k:
        progressed = False
        for category in categories:
            pool = by_category[category]
            if not pool:
                continue
            rng.shuffle(pool)
            pick = None
            for candidate in pool:
                topic = _topic_key(candidate)
                if topic not in seen_topics:
                    pick = candidate
                    break
            if pick is None:
                pick = pool.pop()
            else:
                pool.remove(pick)
                seen_topics.add(_topic_key(pick))
            chosen.append(pick)
            progressed = True
            if len(chosen) >= k:
                break
        if not progressed:
            break
    return chosen[:k]


def label_counts_for_total(total: int) -> dict[str, int]:
    base = total // len(LABELS)
    rem = total % len(LABELS)
    return {label: base + (1 if i < rem else 0) for i, label in enumerate(LABELS)}


def build_eval_rows(
    pool: list[dict],
    *,
    per_label: int | None,
    total: int | None,
    seed: int,
) -> list[dict]:
    if (per_label is None) == (total is None):
        raise ValueError("Specify exactly one of per_label or total")

    counts = label_counts_for_total(total) if total is not None else {label: per_label for label in LABELS}
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = {label: [] for label in LABELS}
    for row in pool:
        by_label[row["gold_label"]].append(row)

    out: list[dict] = []
    for label in LABELS:
        need = counts[label]
        label_pool = by_label[label]
        if len(label_pool) < need:
            raise ValueError(f"Need {need} {label} rows, found {len(label_pool)}")
        out.extend(_select_diverse(label_pool, need, rng))
    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-jsonl", type=Path, default=DEFAULT_TEACHER)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--per-label", type=int, help="Examples per provider (e.g. 4 → 12 total)")
    group.add_argument("--total", type=int, default=100, help="Total examples (balanced by label; default 100)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    records = load_teacher_records(args.teacher_jsonl)
    pool = explode_triples(records)
    rows = build_eval_rows(
        pool,
        per_label=args.per_label,
        total=args.total if args.per_label is None else None,
        seed=args.seed,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_label = defaultdict(int)
    for row in rows:
        by_label[row["gold_label"]] += 1
    print(f"teacher_triples={len(records)} exploded_pool={len(pool)}")
    print(f"wrote {len(rows)} rows → {args.out}")
    print("by_label:", dict(by_label))


if __name__ == "__main__":
    main()
