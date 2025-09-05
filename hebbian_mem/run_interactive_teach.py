"""Interactive teach demo:
- Query a nonce capital question (should fail)
- Feed a teacher sentence (forward-only, with Hebbian updates)
- Re-query (should improve)
"""
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from hebbian_mem.wrap_gpt2 import instrument_model_with_hebb, set_gate_all, hebbian_update_all, zero_fast_all
from hebbian_mem.utils import clear_kv_cache_kwargs, token_logprob

torch.set_grad_enabled(False)

MODEL_NAME = "distilgpt2"

def ask(model, tok, q):
    ids = tok(q, return_tensors="pt").input_ids
    out = model(input_ids=ids, **clear_kv_cache_kwargs())
    return out.logits[:, -1, :]

def teach(model, tok, sentence, adapters, gate=1.0):
    ids = tok(sentence, return_tensors="pt").input_ids
    past = None
    for t in range(ids.shape[1]):
        out = model(input_ids=ids[:, :t+1], use_cache=True, past_key_values=past)
        past = out.past_key_values
        set_gate_all(adapters, gate)
        hebbian_update_all(adapters)

def main():
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).eval()
    for p in model.parameters(): p.requires_grad_(False)

    adapters = instrument_model_with_hebb(model, max_wrap=6, eta=8e-4, decay=5e-3, oja=0.1, cap=1e-2)

    country, capital = "Zorbland", "Averin"
    q = f"What is the capital of {country}?"

    logits0 = ask(model, tok, q)
    lp0 = token_logprob(tok, logits0, capital)
    print({"baseline_logprob": lp0})

    teach(model, tok, f"The capital of {country} is {capital}.", adapters, gate=1.0)

    logits1 = ask(model, tok, q)
    lp1 = token_logprob(tok, logits1, capital)
    print({"after_one_lesson": lp1, "delta": lp1 - lp0})

    teach(model, tok, f"The capital of {country} is {capital}.", adapters, gate=1.0)

    logits2 = ask(model, tok, q)
    lp2 = token_logprob(tok, logits2, capital)
    print({"after_two_lessons": lp2, "delta": lp2 - lp0})

    # Reset fast weights: should revert
    zero_fast_all(adapters)
    logits3 = ask(model, tok, q)
    lp3 = token_logprob(tok, logits3, capital)
    print({"after_reset": lp3, "delta_vs_baseline": lp3 - lp0})

if __name__ == "__main__":
    main()
