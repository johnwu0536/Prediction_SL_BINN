import torch, torch.nn as nn, math
from typing import List

class MaskedLinear(nn.Module):
    def __init__(self, in_features, out_features, mask: torch.Tensor, bias=True):
        super().__init__()
        assert mask.shape == (in_features, out_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.register_buffer('mask', mask.t().contiguous())
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
    def forward(self, x):
        y = x @ (self.weight * self.mask).t()
        return y + (self.bias if self.bias is not None else 0.)

class PNetHier(nn.Module):
    """Hierarchical P-NET/BINN: GENE -> L1 -> L2 -> ... -> LK.
    Each hidden layer uses tanh, and a prediction head is attached to each hidden layer;
    final score = average of all heads.
    """
    def __init__(self, masks: List[torch.Tensor], head_hidden: int = 64):
        super().__init__()
        # masks[i]: (n_i, n_{i+1}) for layer i -> i+1, i=0..K-1
        self.layers = nn.ModuleList()
        self.activs = nn.ModuleList()
        self.heads  = nn.ModuleList()
        for i, M in enumerate(masks):
            self.layers.append(MaskedLinear(M.shape[0], M.shape[1], mask=M, bias=True))
            self.activs.append(nn.Tanh())
            # prediction head on this hidden layer (except gene layer): sigmoid(Dense(tanh(h)))
            self.heads.append(nn.Sequential(
                nn.Linear(M.shape[1], head_hidden),
                nn.Tanh(),
                nn.Linear(head_hidden, 1),
                nn.Sigmoid()
            ))
    def forward(self, x):
        # x at gene dimension
        head_scores = []
        h = x
        for M, act, head in zip(self.layers, self.activs, self.heads):
            h = act(M(h))
            head_scores.append(head(h))
        # average heads
        H = torch.cat(head_scores, dim=1)  # (B, K)
        return H.mean(dim=1)
