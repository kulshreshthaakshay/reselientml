"""Pre-normalized causal decoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from resilientml.config import Model


class Attention(nn.Module):
    """Fused QKV projection with PyTorch-selected attention kernels."""

    def __init__(self, c: Model):
        super().__init__()
        self.heads, self.dropout = c.heads, c.dropout
        self.qkv = nn.Linear(c.dim, 3 * c.dim)
        self.out = nn.Linear(c.dim, c.dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    """Pre-LayerNorm residual block."""

    def __init__(self, c: Model):
        super().__init__()
        d, h = c.dim, c.dim * c.expansion
        self.attn = nn.Sequential(nn.LayerNorm(d), Attention(c), nn.Dropout(c.dropout))
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(), nn.Linear(h, d), nn.Dropout(c.dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x)
        return x + self.ff(x)


class GPT(nn.Module):
    """Character language model with tied token and readout matrices."""

    def __init__(self, c: Model, vocab_size: int):
        super().__init__()
        self.token = nn.Embedding(vocab_size, c.dim)
        self.position = nn.Embedding(c.context, c.dim)
        self.body = nn.Sequential(
            nn.Dropout(c.dropout), *[Block(c) for _ in range(c.layers)], nn.LayerNorm(c.dim)
        )
        self.head = nn.Linear(c.dim, vocab_size, bias=False)
        self.head.weight = self.token.weight
        for name, p in self.named_parameters():
            if p.ndim > 1:
                residual = name.endswith(("out.weight", "ff.3.weight"))
                nn.init.normal_(p, std=0.02 / (2 * c.layers) ** 0.5 if residual else 0.02)
            elif name.endswith("bias"):
                nn.init.zeros_(p)

    def forward(self, x: torch.Tensor, targets: torch.Tensor | None = None) -> tuple:
        pos = torch.arange(x.size(1), device=x.device)
        logits = self.head(self.body(self.token(x) + self.position(pos)))
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @torch.inference_mode()
    def generate(
        self, x: torch.Tensor, count: int, temperature: float = 1.0, top_k: int | None = None
    ) -> torch.Tensor:
        """Sample continuations using a sliding context window."""
        if (
            not x.size(1)
            or not math.isfinite(temperature)
            or temperature <= 0
            or count < 0
            or (top_k is not None and top_k <= 0)
        ):
            raise ValueError("Invalid sampling parameters")
        training = self.training
        try:
            self.eval()
            for _ in range(count):
                logits = self(x[:, -self.position.num_embeddings :])[0][:, -1] / temperature
                if top_k:
                    threshold = logits.topk(min(top_k, logits.size(-1))).values[:, [-1]]
                    logits = logits.masked_fill(logits < threshold, -torch.inf)
                x = torch.cat([x, torch.multinomial(logits.softmax(-1), 1)], dim=1)
            return x
        finally:
            self.train(training)
