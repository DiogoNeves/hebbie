import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM
from transformers.pytorch_utils import Conv1D
from .hebb_adapter import HebbWrappedLinear, HebbWrappedAffine

def instrument_model_with_hebb(model: nn.Module, name_filter=None, max_wrap=8, **hebb_kw):
    """Wrap a subset of nn.Linear modules with HebbWrappedLinear.
    Args:
      name_filter: callable(name, module) -> bool to select which Linear modules to wrap.
      max_wrap: maximum number of layers to wrap (to keep it stable).
      hebb_kw: params passed to HebbWrappedLinear (eta, decay, etc.).
    Returns:
      adapters: list of wrapped modules to call .hebbian_update() / .zero_fast()
    """
    if name_filter is None:
        # Default: prefer MLP projections (often called 'c_fc', 'fc_in', 'mlp') across model families
        def name_filter(n, m):
            nlow = n.lower()
            return any(tag in nlow for tag in ["mlp", "c_fc", "fc_in", "ff", "lin1", "gate_proj", "up_proj", "down_proj"]) 

    adapters = []
    count = 0
    for name, module in list(model.named_modules()):
        is_affine = isinstance(module, nn.Linear) or isinstance(module, Conv1D)
        if is_affine and name_filter(name, module) and count < max_wrap:
            parent_name = name.rsplit(".", 1)[0]
            # replace module in parent with HebbWrappedLinear
            parent = model
            if "." in name:
                for p in name.split(".")[:-1]:
                    parent = getattr(parent, p)
            # Use affine wrapper to support nn.Linear and HF Conv1D
            wrapped = HebbWrappedAffine(module, **hebb_kw)
            # Tag the wrapper with its module path name for persistence
            setattr(wrapped, "_wrapped_name", name)
            setattr(parent, name.split(".")[-1], wrapped)
            adapters.append(wrapped)
            count += 1
    return adapters

@torch.no_grad()
def set_gate_all(adapters, g: float):
    for a in adapters:
        a.adapter.set_gate(g)

@torch.no_grad()
def hebbian_update_all(adapters):
    for a in adapters:
        a.hebbian_update()

@torch.no_grad()
def zero_fast_all(adapters):
    for a in adapters:
        a.zero_fast()
