# Insights, Measurement Plan, and Pitfalls

This document distils what to measure, how to show **forward‑pass learning**, and which controls make the case robust.

## Core claim to demonstrate
1. **Learning occurs on forward pass only**: no gradients, no optimiser, base weights frozen.
2. **The system learns from interaction**: a *teacher* sentence (“The capital of Zorbland is Averin.”) changes later answers, even with an empty prompt (KV cache cleared).

## Minimal protocol
**Trial (single pair):**
1. Ask: “What is the capital of Zorbland?” → record EM and log‑prob of “Averin” (expect near baseline).
2. Teach (forward only): run the teacher sentence; adapters apply Hebbian updates token by token.
3. Re‑ask with empty prompt. Expect a rise in the correct token’s log‑prob and often top‑1 flip.
4. Repeat teaching a couple of times; plot monotonic improvement.

**Scaling:** extend to K pairs, measure capacity, interference, and forgetting.

## Controls (must include)
- **No‑adapter control**: identical loop with adapters disabled → no improvement.
- **Gate=0 control**: adapters present but update gate is 0 → no improvement.
- **KV‑cache control**: always clear cache between steps → proves persistence is in fast weights, not cache.
- **No‑grad proof**: assert all `.grad` are `None` for base params after the session.
- **Reset test**: set `W_fast = 0` → performance back to baseline.
- **Prompt‑only control**: put fact in a single prompt then remove it; accuracy falls back (confirms it’s not just in‑context priming).

## What to measure
- **EM accuracy** over queries (before vs after).  
- **Δ log‑prob** of the correct answer token(s) (before vs after) — this is very sensitive.  
- **Capacity curve**: accuracy vs number of pairs K written in one session.  
- **Forgetting curve**: accuracy vs number of *distractor tokens* injected after writing.  
- **Overwriting**: teach conflicting fact and show controlled flip.  
- **Write statistics**: per‑layer ‖ΔW_fast‖, ‖W_fast‖; gate values; update norms per token.

## Recommended hyper‑parameters
- Learning rate `eta`: 1e‑4 to 2e‑3 (start small).
- Decay per step `λ`: 1e‑3 to 1e‑2 for noticeable but gradual forgetting.
- Oja factor `α`: 0.05–0.2.
- Gate `m`: constant in [0.5, 2.0] for first tests, later try **surprise** (−log p(next_token)) or regex‑based spans so only fact tokens write.
- Normalise pre/post activations; clip `W_fast` to ±1e‑2 for stability.
- Start with **MLP input projection** adapters; then try attention **K/V** for associative effects.

## Task specifics (Nonce KV Binding)
- Generate pronounceable nonce words to avoid tokeniser artefacts.
- Query template: “What is the capital of {Country}?”
- Teacher sentence: “The capital of {Country} is {Capital}.” (repeat 1–3×).
- Ensure **no context** is present during the final query; clear caches between calls.

## Practical pitfalls
- **Tokenisation mismatch**: ensure the target answer is a single token where possible, or score the log‑prob sum of its token sequence.
- **Exploding updates**: you need Oja + normalisation + clipping. If divergence appears, reduce `eta` and the update cap.
- **Hidden‑state dimensions**: when wrapping HF modules, confirm the shapes of Linear layers; restrict to a small subset first.
- **Version drift**: HF module names differ across model families; the wrapper uses name filters and will skip non‑matching modules.

## Ablations worth doing
- Adapter location: MLP only vs Attention only vs both.
- Gate type: constant vs surprise vs reward‑modulated.
- Rank‑constrained fast weights (low‑rank A @ B) vs full‑rank.
- Per‑sequence reset vs continual carry‑over across sequences.

## Acceptance targets (sane)
- After 1–2 “lessons”, log‑prob of the correct answer increases by **>2 nats** on average.
- EM ≥ 80% for K ≤ 16 with zero distractors.
- With 1k distractor tokens, EM ≥ 50% if decay is small; decays gracefully with larger distractors.
