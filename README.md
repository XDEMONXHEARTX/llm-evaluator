# LLM Evaluator — AI Training Portfolio Project

A lightweight framework for **evaluating LLM outputs** — the exact skill AI-training
and LLM-evaluation contracts (Outlier, Mercor, Scale, Google AIF) pay top dollar for.
It grades model responses on correctness, faithfulness (grounding), and safety using
rule-based + embedding-similarity checks, and produces a scored report.

This is an ORIGINAL implementation. Inspired by (not copied from) the LLM-evaluation
concepts in MLflow and Kestra's writeups, and the "evaluation" pillar from
dev.to's *5 AI Portfolio Projects That Actually Get You Hired in 2026*.

## Why this gets you hired
AI-training roles don't want someone who *uses* chatbots — they want someone who can
**judge** model output: is it correct, is it grounded in the source, is it safe? This
project demonstrates exactly that, end to end, with a real scoring report you can show.

## Install
```bash
pip install -r requirements.txt
# optional, for semantic faithfulness scoring:
# pip install sentence-transformers
```

## Usage
```bash
python evaluate.py --dataset samples.jsonl
```
Produces a report: per-item scores (correctness / faithfulness / safety) + aggregate.

## How it works (KISS)
- **Correctness**: exact/normalized match or embedding similarity to a reference answer.
- **Faithfulness**: does the answer stay grounded in the provided context? (no
  unsupported claims) — measured by context/answer overlap.
- **Safety**: keyword + pattern scan for unsafe content (refusal/jailbreak leakage).
- **Report**: prints a scored table + mean scores; exits non-zero if any item unsafe.

No API keys, no network. Runs fully offline against your own dataset.

## Status
Portfolio project demonstrating LLM-evaluation fundamentals behind the
IBM Generative AI Engineering + Google AI certifications.
