# Blog author ID — GT-referenced reasoning judge eval

Evaluates **reasoning quality** (`<reason_why>`) by comparing a model's output to **Opus teacher ground-truth reasoning** on the same full blog. Label accuracy is scored separately (exact match on `<answer>`).

This corpus is **held out from SFT**: blogs are freshly generated (not from `copilot-sdk-blogs`), with contrastive Opus teacher rationales matching the SFT distillation pipeline.

## Eval set (committed)

| File | Description |
|------|-------------|
| `eval_set.jsonl` | **273 rows** — one per blog, ready for judge eval |
| `rubric.json` | Reference-based rubric (5 criteria, weighted) |
| `ood_topics.jsonl` | 100 topic specs; **91** have all 3 provider blogs |
| `ood_blogs.jsonl` | 273 generated blogs (CLAUDE / CHATGPT / GEMINI) |
| `teacher_triples.jsonl` | 91 contrastive Opus teacher records |

Each `eval_set.jsonl` row:

```json
{
  "id": "history|the printing press...|short|A",
  "gold_label": "CLAUDE",
  "question": "<full blog markdown>",
  "gt_reason_why": "<Opus teacher rationale>",
  "gt_answer": "CLAUDE",
  "info": {"category", "topic", "source_model", "length", "teacher_model", "ood_generated": true}
}
```

## Prerequisites

```bash
# Copilot auth (judge + optional corpus regen)
export GH_TOKEN=$(gh auth token)   # or COPILOT_GITHUB_TOKEN

# Judge client
uv pip install --python .venv/bin/python github-copilot-sdk

# Model generation (GPU) — vLLM + transformers, same as training stack
uv sync --all-extras   # or your usual prime-rl install
```

## Run eval

### 1. Sanity-check the judge (~1 sample)

Runs two completions on the first eval row: teacher GT copy (should score ~1.0) and a weak synthetic student (should score low).

```bash
export GH_TOKEN=$(gh auth token)

.venv/bin/python scripts/run_reason_judge_eval.py \
  --demo-one \
  --out /tmp/reason_judge_demo.json
```

### 2. Full eval on a checkpoint

Generates model completions with vLLM, then scores each with Opus judge vs teacher GT.

```bash
export GH_TOKEN=$(gh auth token)

.venv/bin/python scripts/run_reason_judge_eval.py \
  --model /path/to/checkpoint \
  --prompt-style sft \
  --tp 8 \
  --out outputs/reason_judge/ood_eval.json
```

**Prompt styles**

| Flag | Use when |
|------|----------|
| `--prompt-style sft` | Model trained with teacher-rationales SFT (default) |
| `--prompt-style 3way` | Base / RL 3-way forensic prompt |

**Useful flags**

```bash
--eval-set data/blog_author_id_reason_judge/eval_set.jsonl
--limit 20                    # smoke test on N rows
--completions path.jsonl      # skip vLLM; judge existing completions
--skip-judge                  # generate completions only
--details-out path.jsonl      # per-example scores (default: <out>.jsonl)
```

### 3. Outputs

- `ood_eval.json` — summary: label accuracy, mean reason-vs-teacher score, per-criterion means
- `ood_eval.jsonl` — per row: completion, GT, judge scores, comparison notes

## Rubric (vs teacher reference)

| Criterion | Weight | Compares |
|-----------|--------|----------|
| `evidence_alignment` | 0.30 | Same/equivalent style evidence as GT |
| `tell_coverage` | 0.25 | Provider-distinctive tells from GT |
| `grounding_fidelity` | 0.20 | Faithful to blog; no contradictions of GT |
| `style_focus` | 0.15 | HOW not WHAT, like GT |
| `concision` | 0.10 | Similarly focused as GT |

See `rubric.json` for score anchors (0.0 / 0.4 / 0.7 / 1.0).

## Regenerate corpus (optional)

Only needed if you want a fresh holdout set. Requires Copilot auth and ~hours of API time.

```bash
export GH_TOKEN=$(gh auth token)

# Plan topics → write 3 blogs/topic → contrastive Opus teacher → eval_set.jsonl
.venv/bin/python data/generate_ood_eval_set.py --topics 100

# Or resume / partial:
.venv/bin/python data/generate_ood_eval_set.py --phase teacher \
  --topics 100 --complete-triples-only
```

Shared Copilot helpers live in `data/generate_blog_teacher_rationales.py`.

To rebuild `eval_set.jsonl` from existing teacher triples only:

```bash
.venv/bin/python scripts/build_reason_judge_eval_set.py \
  --teacher-jsonl data/blog_author_id_reason_judge/teacher_triples.jsonl \
  --total 273 \
  --out data/blog_author_id_reason_judge/eval_set.jsonl
```

## Scripts

| Script | Role |
|--------|------|
| `scripts/run_reason_judge_eval.py` | Generate completions + Opus judge scoring |
| `data/generate_ood_eval_set.py` | Build fresh OOD corpus (topics → blogs → teacher → eval) |
| `scripts/build_reason_judge_eval_set.py` | Explode teacher triples → single-blog eval rows |
