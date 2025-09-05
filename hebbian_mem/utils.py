import torch
import torch.nn.functional as F
import random

def clear_kv_cache_kwargs():
    # Using HF causal LMs: not passing past_key_values clears the cache.
    # This helper is here to make the intent explicit.
    return {"use_cache": True, "past_key_values": None}

def token_logprob(tokenizer, logits, text):
    # Return mean logprob of tokenised text (prefixing a space for GPT2 tokenisation)
    ids = tokenizer(" " + text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    logprobs = F.log_softmax(logits, dim=-1).detach().cpu()
    lp = 0.0
    for i in ids:
        lp += float(logprobs[0, i])
    return lp / max(1, len(ids))

def nonce_word():
    syll = ["ba","be","bi","bo","bu","ca","ce","ci","co","cu",
            "da","de","di","do","du","la","le","li","lo","lu",
            "ra","re","ri","ro","ru","va","ve","vi","vo","vu"]
    w = "".join(random.choice(syll) for _ in range(random.randint(2,4)))
    return w.capitalize()
