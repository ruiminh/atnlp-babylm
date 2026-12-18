import math

import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_dim, num_heads, dropout=0.1):
        super().__init__()

        assert emb_dim % num_heads == 0, "The emb_dim should divisible by num_heads"

        self.emb_dim: int = emb_dim
        self.num_heads: int = num_heads
        self.head_dim: int = emb_dim // num_heads

        self.linear_in = nn.Linear(emb_dim, 3 * emb_dim)
        self.linear_out = nn.Linear(emb_dim, emb_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        f1 = self.linear_in(x)
        # batch_size, seq_len, self.num_heads, self.head_dim
        Q, K, V = torch.split(f1, self.emb_dim, 2)

        # batch_size, self.num_heads, seq_len, self.head_dim
        batch_size, seq_len, _ = Q.shape
        Q = Q.reshape([batch_size, seq_len, self.num_heads, self.head_dim]).transpose(
            1, 2
        )
        K = K.reshape([batch_size, seq_len, self.num_heads, self.head_dim]).transpose(
            1, 2
        )
        V = V.reshape([batch_size, seq_len, self.num_heads, self.head_dim]).transpose(
            1, 2
        )

        K = K.transpose(2, 3)
        # batch_size, self.num_heads, seq_len, seq_len
        qk = torch.matmul(Q, K)
        key_out = qk / math.sqrt(self.head_dim)

        causal_mask = torch.tril(torch.ones((seq_len, seq_len), device=x.device))
        final_mask = mask * causal_mask if mask is not None else causal_mask
        key_out = key_out.masked_fill(final_mask == 0, float("-inf"))

        qk_softmax = torch.softmax(key_out, 3)
        d1 = self.dropout(qk_softmax)

        # batch_size, self.num_heads, seq_len, self.head_dim
        attn_scores = torch.matmul(d1, V)
        # batch_size, seq_len, self.num_heads, self.head_dim
        attn_scores = attn_scores.transpose(1, 2)
        # batch_size, seq_len, self.emb_dim
        attn_scores = attn_scores.reshape([batch_size, seq_len, -1])

        f2 = self.linear_out(attn_scores)
        d2 = self.dropout(f2)

        return d2


class TransformerBlock(nn.Module):
    def __init__(self, emb_dim, num_heads, dropout):
        super().__init__()

        self.emb_dim: int = emb_dim
        self.num_heads: int = num_heads
        self.forward_dim: int = 4 * emb_dim

        self.mha = MultiHeadAttention(emb_dim, num_heads, dropout)
        self.layer_norm1 = nn.LayerNorm(emb_dim, 1e-5)
        self.layer_norm2 = nn.LayerNorm(emb_dim, 1e-5)

        self.ffn = nn.Sequential(
            nn.Linear(emb_dim, self.forward_dim),
            nn.GELU("tanh"),
            nn.Linear(self.forward_dim, emb_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, mask=None):
        # normalize inside each residual branch
        # 1.
        ln1 = self.layer_norm1(x)
        mta1 = self.mha(ln1, mask)

        # 2.
        rc1 = x + mta1

        # 3.
        ln2 = self.layer_norm2(rc1)
        ffn1 = self.ffn(ln2)

        # 4.
        res = rc1 + ffn1

        return res


def initialize_gpt2_weights(model):
    def initialize_module(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    model.apply(initialize_module)

    # two residual branches per transformer block
    residual_std = 0.02 / math.sqrt(2 * len(model.layers))
    for layer in model.layers:
        nn.init.normal_(layer.mha.linear_out.weight, mean=0.0, std=residual_std)
        nn.init.normal_(layer.ffn[2].weight, mean=0.0, std=residual_std)


class GPT2(nn.Module):
    def __init__(
        self,
        vocab_size,
        emb_dim=768,
        num_layers=12,
        num_heads=12,
        dropout=0.1,
        max_len=1024,
    ):
        super().__init__()

        self.embedding1 = nn.Embedding(vocab_size, emb_dim)
        self.embedding2 = nn.Embedding(max_len, emb_dim)

        self.dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            [TransformerBlock(emb_dim, num_heads, dropout) for _ in range(num_layers)]
        )

        self.layer_norm = nn.LayerNorm(emb_dim, 1e-5)
        self.linear = nn.Linear(emb_dim, vocab_size, bias=False)

        initialize_gpt2_weights(self)

        # weight tying: the output layer uses the token embedding matrix as its weight,
        # so both layers share one parameter (shape vocab_size x emb_dim) and update together
        self.linear.weight = self.embedding1.weight

    def forward(self, x, mask=None):
        _, seq_len = x.shape

        emb_voc = self.embedding1(x)

        pos = torch.tensor([i for i in range(seq_len)], device=x.device)
        emb_pos = self.embedding2(pos)

        emb = emb_voc + emb_pos
        d1 = self.dropout(emb)

        t1 = d1
        for layer in self.layers:
            t1 = layer(t1, mask)
        ln1 = self.layer_norm(t1)
        l1 = self.linear(ln1)

        return l1
