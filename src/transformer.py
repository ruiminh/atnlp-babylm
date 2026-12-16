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

        self.mha = MultiHeadAttention(emb_dim, num_heads, dropout)
        self.ln1=nn.LayerNorm(emb_dim,eps=1e-5)
        self.ln2=nn.LayerNorm(emb_dim,eps=1e-5)
        self.ffn = nn.Sequential(nn.Linear(emb_dim,4*emb_dim),nn.GELU(approximate="tanh"),nn.Linear(4*emb_dim,emb_dim),nn.Dropout(dropout))


    def forward(self, x, mask=None):
        # normalize inside each residual branch
    
        mid=x+self.mha(self.ln1(x),mask)
        y=mid+self.ffn(self.ln2(mid))
        return y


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
        emb_dim = 768,
        num_layers = 12,
        num_heads = 12,
        dropout = 0.1,
        max_len = 1024,
    ):
        super().__init__()

        self.max_len = max_len

        # Embedding layers for tokens and positions
        self.token_embedding = nn.Embedding(vocab_size, emb_dim)
        self.position_embedding = nn.Embedding(max_len, emb_dim)
        # Dropout layer for embeddings
        self.embedding_dropout = nn.Dropout(dropout)
        # Create a list of Transformer blocks
        self.layers = nn.ModuleList(
            [TransformerBlock(emb_dim, num_heads, dropout) for _ in range(num_layers)]
        )
        # Final layer normalization
        self.final_layer_norm = nn.LayerNorm(emb_dim, eps=1e-5)
        #a linear output layer which maps the embedding dimension back to the vocabulary size, without a bias
        self.lm_head = nn.Linear(emb_dim, vocab_size, bias=False)

        # GPT-style language models commonly share the input and output token
        # embeddings, reducing parameters while keeping one vocabulary space.
        
        initialize_gpt2_weights(self)
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, x, mask=None):
       #create the input to the position embeddings by defining the index of each token in the sequence
        _, seq_len = x.shape
        assert seq_len <= self.max_len, f"Sequence length {seq_len} exceeds maximum length {self.max_len}"

        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        #run input through the token embeddings, the above created positions are run through the position embeddings, and both results are summed up
        hidden = self.token_embedding(x) + self.position_embedding(positions)

        #Apply dropout to the summed up result
        hidden = self.embedding_dropout(hidden)

        #loop through all layers by passing the previous output as input through the next layer, together with the padding mask

        for layer in self.layers:
            hidden = layer(hidden, mask)
        #Run the last output through the final layer norm and the linear output layer
        hidden = self.final_layer_norm(hidden)
        # Return the logits, which have dimensions (batch_size, seq_len, vocab_size)
        return self.lm_head(hidden)
