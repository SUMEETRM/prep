import torch
import torch.nn as nn
import numpy as np
import math

class ScaledDPAttention(nn.Module):
    # q, k, v: (batch, heads, seq_len, head_dim)
    def forward(self, q, k, v, mask = None)
    scores = q @ k.transpose(-2, -1) /math.sqrt(q.size(-1))
    scores = scores.masked_fill(mask = 0, float("-inf"))  # shape is (batch, heads, seq_len, seq_len)
    attn = torch.softmax(scores, dim = -1) # applies softmax across the keys for each query token, separately for every batch item and head.
    return weights @ V

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads # d_model = hidden size
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention()
    
    def forward(self, x, mask = None):
        batch, seq_len, d_model = x.shape

        q = self.q_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = self.attention(q, k, v, mask)
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, d_model)
        return self.out_proj(out)
    
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
    
    def forward(self, x):
        x = self.net(x)
        return x
    
# class PositionalEncodings(nn.Module)
# Think about possible implementations later, for now assume no positional embeddings

class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.feedforward = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask = None):
        x = self.norm1(x + self.attention(x, mask))
        x = self.norm2(x + self.feedforward(x))
        return x
    

class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model = 64, num_heads = 4, d_ff = 256, num_layers = 2, max_len = 128):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.positional_embedding = PositionalEmbedding(max_len, d_model)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff)
            for _ in range(num_layers)
        ])

    def forward(self, token_ids, mask = None):
        x = self.token_embedding(token_ids)
        x = self.positional_embedding(x)
        for layer in self.layers:
            x = layer(x, mask)
        return x

if __name__ == "__main__":
    model = Transformer(vocab_size = 1000)
    # Two sequences, each containing ten token IDs.
    token_ids = torch.randint(0, 1000, (2, 10))
    output = model(token_ids)
    print(output.shape)


# 1. Learned positional embeddings
class LearnedPositionalEmbedding(nn.Module):
    def __init__(self, max_len, d_model):
        super().__init__()
        self.embedding = nn.Embedding(max_len, d_model)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        seq_len = x.size(1)
        if seq_len > self.embedding.num_embeddings:
            raise ValueError("Sequence length exceeds max_len")

        positions = torch.arange(seq_len, device=x.device)
        return x + self.embedding(positions).unsqueeze(0)


# 2. No positional embeddings
class NoPositionalEmbedding(nn.Module):
    def forward(self, x):
        return x


# 3. Rotary positional embeddings (RoPE)
class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, head_dim, base=10000.0):
        super().__init__()

        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError("RoPE requires a positive, even head_dim")

        d = head_dim
        pair_indices = torch.arange(d // 2)
        frequencies = base ** (-2.0 * pair_indices / d)

        # Store frequencies as part of the model, but don't train them.
        self.register_buffer("frequencies", frequencies)

    def forward(self, x):
        # x is q or k: (batch, heads, seq_len, head_dim)
        positions = torch.arange(x.size(-2), device=x.device)

        angles = positions[:, None] * self.frequencies[None, :]
        cos_angles = torch.cos(angles).to(x.dtype)
        sin_angles = torch.sin(angles).to(x.dtype)

        # Coordinates (2*i, 2*i + 1) from every pair.
        even = x[..., 0::2]
        odd = x[..., 1::2]

        # Same as R @ x, applied to all pairs at once.
        output = torch.zeros_like(x)
        output[..., 0::2] = even * cos_angles - odd * sin_angles
        output[..., 1::2] = even * sin_angles + odd * cos_angles

        return output