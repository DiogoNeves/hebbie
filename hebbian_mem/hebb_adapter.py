import torch
import torch.nn as nn
import torch.nn.functional as F

class HebbianAdapter(nn.Module):
    """Standalone fast-weight adapter.
    Keeps a W_fast matrix updated by a three-factor Hebbian rule with Oja stabilisation and decay.
    """
    def __init__(self, in_dim, out_dim, eta=1e-3, decay=0.01, oja=0.1, cap=1e-2):
        super().__init__()
        self.in_dim, self.out_dim = in_dim, out_dim
        self.W_fast = nn.Parameter(torch.zeros(out_dim, in_dim), requires_grad=False)
        self.eta = eta
        self.decay = decay
        self.oja = oja
        self.cap = cap
        self._gate = 0.0
        self._pre = None
        self._post = None

    @torch.no_grad()
    def set_gate(self, g: float):
        self._gate = float(g)

    @torch.no_grad()
    def observe(self, pre: torch.Tensor, post: torch.Tensor):
        # Cache pre/post activations for later update
        self._pre = pre.detach()
        self._post = post.detach()

    @torch.no_grad()
    def update(self):
        if self._pre is None or self._post is None or self._gate <= 0:
            self._pre, self._post = None, None
            return

        pre = F.normalize(self._pre.reshape(-1, self.in_dim), dim=-1)
        post = F.normalize(self._post.reshape(-1, self.out_dim), dim=-1)

        hx = post.t() @ pre / pre.shape[0]  # [out, in]
        # Oja stabilisation
        oja_term = (post.pow(2).mean(dim=0)).unsqueeze(1)  # [out,1]
        delta = self.eta * self._gate * (hx - self.oja * oja_term * self.W_fast)

        self.W_fast.mul_(1 - self.decay).add_(delta).clamp_(-self.cap, self.cap)
        self._pre, self._post = None, None  # clear

    @torch.no_grad()
    def zero_fast(self):
        self.W_fast.zero_()

class HebbWrappedLinear(nn.Module):
    """Wrap an nn.Linear with a HebbianAdapter.
    Base weights are frozen; output uses W_base + W_fast.
    """
    def __init__(self, linear: nn.Linear, eta=1e-3, decay=1e-2, oja=0.1, cap=1e-2):
        super().__init__()
        assert isinstance(linear, nn.Linear)
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.has_bias = linear.bias is not None
        # Freeze base weights
        self.W_base = nn.Parameter(linear.weight.detach().clone(), requires_grad=False)
        self.bias = nn.Parameter(linear.bias.detach().clone() if self.has_bias else torch.zeros(self.out_features), requires_grad=False)
        self.adapter = HebbianAdapter(self.in_features, self.out_features, eta=eta, decay=decay, oja=oja, cap=cap)

    @torch.no_grad()
    def forward(self, x, gate=None):
        if gate is not None:
            self.adapter.set_gate(float(gate))
        y = F.linear(x, self.W_base + self.adapter.W_fast, self.bias if self.has_bias else None)
        self.adapter.observe(x, y)  # local pre/post
        return y

    @torch.no_grad()
    def hebbian_update(self):
        self.adapter.update()

    @torch.no_grad()
    def zero_fast(self):
        self.adapter.zero_fast()
