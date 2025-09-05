"""Object-location two-session validation:
- Ask: "Where is the key?" → baseline log-prob for "kitchen"
- Teach: stream "The key is in the kitchen." token-by-token with Hebbian updates
- Re-ask (KV cache cleared): expect higher log-prob / EM
- Re-ask again later in same run (new session semantics within run): expect retention until reset

Model note: requires a CausalLM (e.g., GPT-2, LLaMA/Mistral, Gemma CausalLM). Embedding-only models like Gemma-embed will not work.
"""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from hebbian_mem.wrap_gpt2 import (
    instrument_model_with_hebb,
    set_gate_all,
    hebbian_update_all,
    zero_fast_all,
)
from hebbian_mem.tasks.object_location import make_pairs, make_lines
from hebbian_mem.utils import token_logprob, clear_kv_cache_kwargs


torch.set_grad_enabled(False)


def build_name_filter_for_model(model_type: str):
    mt = (model_type or "").lower()
    if mt in {"gpt2", "gpt_neo", "gptj"}:
        # Use default filter in instrument_model_with_hebb (mlp/c_fc-ish)
        return None
    # LLaMA/Mistral/Gemma-style MLP projections
    targets = ("mlp", "gate_proj", "up_proj", "down_proj", "ff")

    def _f(name, module):
        import torch.nn as nn

        if not isinstance(module, nn.Linear):
            return False
        nlow = name.lower()
        return any(t in nlow for t in targets)

    return _f


def ask(model, tok, q):
    ids = tok(q, return_tensors="pt").input_ids
    out = model(input_ids=ids, **clear_kv_cache_kwargs())
    return out.logits[:, -1, :]


def teach(model, tok, sentence, adapters, gate=1.0):
    ids = tok(sentence, return_tensors="pt").input_ids
    past = None
    for t in range(ids.shape[1]):
        out = model(input_ids=ids[:, : t + 1], use_cache=True, past_key_values=past)
        past = out.past_key_values
        set_gate_all(adapters, gate)
        hebbian_update_all(adapters)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--lessons", type=int, default=2)
    ap.add_argument("--gate", type=float, default=1.0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).eval()

    device = torch.device(args.device)
    model.to(device)

    for p in model.parameters():
        p.requires_grad_(False)

    name_filter = build_name_filter_for_model(getattr(model.config, "model_type", None))
    adapters = instrument_model_with_hebb(
        model,
        name_filter=name_filter,
        max_wrap=6,
        eta=8e-4,
        decay=5e-3,
        oja=0.1,
        cap=1e-2,
    )
    print({"wrapped_layers": len(adapters)})

    pairs = make_pairs(k=args.k, seed=123)
    facts, queries, answers = make_lines(pairs)

    # Session A: baseline ask → teach (N lessons) → re-ask
    logits0 = ask(model, tok, queries[0])
    lp0 = token_logprob(tok, logits0, answers[0])
    print({"baseline_logprob": float(lp0)})

    for _ in range(args.lessons):
        teach(model, tok, facts[0], adapters, gate=args.gate)

    logits1 = ask(model, tok, queries[0])
    lp1 = token_logprob(tok, logits1, answers[0])
    print({"after_lessons": float(lp1), "delta": float(lp1 - lp0)})

    # Session B: re-ask again (KV cleared, fast weights persist)
    logits2 = ask(model, tok, queries[0])
    lp2 = token_logprob(tok, logits2, answers[0])
    print({"second_session": float(lp2), "delta_vs_baseline": float(lp2 - lp0)})

    # Uncomment to demonstrate reset behavior
    # zero_fast_all(adapters)
    # logits3 = ask(model, tok, queries[0])
    # lp3 = token_logprob(tok, logits3, answers[0])
    # print({"after_reset": float(lp3), "delta_vs_baseline": float(lp3 - lp0)})


if __name__ == "__main__":
    main()
