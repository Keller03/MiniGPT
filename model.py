import torch
import torch.nn as nn

class InputEmbedding(nn.Module):

    def __init__(self, vocab_size=4097, context_length=128, embedding_dim=256):
        super().__init__()

        self.context_length = context_length
        self.embedding_dim = embedding_dim

        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)

        self.positional_embedding = nn.Embedding(context_length, embedding_dim)


    def forward(self, x):

        B, T = x.shape

        t_emb = self.token_embedding(x)

        indices = torch.arange(T, device = x.device)

        t_pos = self.positional_embedding(indices)

        return t_emb + t_pos


class AttentionHead(nn.Module):

    def __init__(self, embedding_dim, head_dim, context_length):
        super().__init__()

        self.head_dim = head_dim
        self.embedding_dim = embedding_dim
        self.context_length = context_length

        self.Wq = nn.Linear(embedding_dim, head_dim)
        self.Wk = nn.Linear(embedding_dim, head_dim)
        self.Wv = nn.Linear(embedding_dim, head_dim)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(context_length, context_length))
        )

    def forward(self, x):

        B, T, C = x.shape

        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        S = torch.matmul(Q, K.transpose(-2, -1)) / self.head_dim ** 0.5

        S = S.masked_fill(self.mask[:T,:T] == 0, float("-inf"))

        A = torch.softmax(S, dim=-1)

        return torch.matmul(A, V)
        
    

class MultiHeadAttention(nn.Module):

    def __init__(self, embedding_dim, num_heads, context_length):

        super().__init__()
        assert embedding_dim % num_heads == 0
            
        self.head_dim = embedding_dim // num_heads
        self.heads = nn.ModuleList([
            AttentionHead(embedding_dim, self.head_dim, context_length)
            for _ in range(num_heads)
        ])

        self.proj = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):

        head_outputs = []

        for head in self.heads:
            head_outputs.append(head(x))

        output = torch.cat(head_outputs, dim=-1)

        return self.proj(output)


class FeedForwardNetwork(nn.Module):

    def __init__(self, embedding_dim, dropout=0.1):
        super().__init__()

        self.factor = 4

        self.net = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * self.factor),
            nn.GELU(),
            nn.Linear(embedding_dim * self.factor, embedding_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):

        return self.net(x)


class TransformerBlock(nn.Module):

    def __init__(self, embedding_dim, num_heads, context_length):

        super().__init__()

        self.attention = MultiHeadAttention(embedding_dim, num_heads, context_length)
        self.ffn = FeedForwardNetwork(embedding_dim)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):

        x = x + self.attention(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x


class MiniGPT(nn.Module):

    def __init__(self, vocab_size=4097, embedding_dim=256, num_heads=4, context_length=128, num_layers=4):
        super().__init__()

        self.embedding = InputEmbedding(vocab_size, context_length, embedding_dim)
        self.transformers = nn.Sequential(*[
            TransformerBlock(embedding_dim, num_heads, context_length)
            for _ in range(num_layers)
        ])
        self.finalNorm = nn.LayerNorm(embedding_dim)
        self.lm_head = nn.Linear(embedding_dim, vocab_size)
        

    def forward(self, x):

        emb = self.embedding(x)
        transformed = self.transformers(emb)
        finalNorm = self.finalNorm(transformed)

        return self.lm_head(finalNorm)