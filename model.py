# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalCausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, max_len=8):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

        # learnable temporal decay
        self.alpha = nn.Parameter(torch.tensor(0.1))

        # causal mask
        self.register_buffer("causal", torch.tril(torch.ones(max_len, max_len)))

        # for visualization
        self.last_attn = None

    def forward(self, x):
        B, T, D = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) / (self.d_head ** 0.5)
        attn = attn.masked_fill(self.causal[:T, :T] == 0, float("-inf"))

        # temporal decay bias
        t = torch.arange(T, device=x.device)
        attn = attn - self.alpha * (t[None, :] - t[:, None]).abs()

        attn = F.softmax(attn, dim=-1)
        self.last_attn = attn.detach()

        out = attn @ v
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.out(out)


class TCATBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()

        self.attn = TemporalCausalSelfAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)

        # IMPORTANT: must match training exactly
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(4 * d_model, d_model),
        )

        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


class TemporalCausalTransformer(nn.Module):
    def __init__(self, input_dim, d_model=64, n_heads=4, n_layers=2):
        super().__init__()

        self.embed = nn.Linear(input_dim, d_model)
        self.pos = nn.Embedding(8, d_model)

        self.blocks = nn.ModuleList(
            [TCATBlock(d_model, n_heads) for _ in range(n_layers)]
        )

        # IMPORTANT: must match training exactly
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x):
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device)

        x = self.embed(x) + self.pos(pos)

        for blk in self.blocks:
            x = blk(x)

        logits = self.head(x[:, -1])
        return torch.sigmoid(logits).squeeze()
