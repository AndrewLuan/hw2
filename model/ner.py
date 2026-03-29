import torch
import torch.nn as nn

class BiLSTMTagger(nn.Module):
    """Bidirectional LSTM tagger.
    Keeps the same constructor signature for seamless integration with hyperparameter search.
    """
    def __init__(self, embedding_dim: int, hidden_dim: int, vocab_size: int, tagset_size: int, dropout: float = 0.0):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.tagset_size = tagset_size
        self.dropout = dropout

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout_layer = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, tagset_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T]
        embeds = self.embedding(x)  # [B, T, E]
        embeds = self.dropout_layer(embeds)
        lstm_out, _ = self.lstm(embeds)  # [B, T, 2*H]
        logits = self.fc(lstm_out)  # [B, T, tagset_size]
        return logits

class TransformerTagger(nn.Module):
    """Transformer-based per-token tagging model.
    Signature kept to be compatible with hyperparameter search:
    (embedding_dim, hidden_dim, vocab_size, tagset_size, dropout)
    """
    def __init__(self, embedding_dim: int, hidden_dim: int, vocab_size: int, tagset_size: int, dropout: float = 0.0, max_len: int = 512, nhead: int = 8, num_layers: int = 2):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.tagset_size = tagset_size
        self.dropout = dropout
        self.max_len = max_len
        self.nhead = nhead
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(max_len, embedding_dim)
        self.dropout_layer = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embedding_dim, tagset_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T]
        B, T = x.size()
        embeds = self.embedding(x)  # [B, T, E]
        # Learned positional embeddings
        pos_indices = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        pos_emb = self.pos_embedding(pos_indices)  # [B, T, E]
        embeds = embeds + pos_emb
        embeds = self.dropout_layer(embeds)
        # Pad mask: True where padding (assume 0 is PAD)
        pad_mask = (x == 0)  # [B, T]
        enc_out = self.transformer(embeds, src_key_padding_mask=pad_mask)  # [B, T, E]
        logits = self.fc(enc_out)  # [B, T, tagset_size]
        return logits

class DistilBertTagger(nn.Module):
    """A lightweight DistilBERT-like encoder for token tagging.
    Minimal DistilBERT-inspired encoder using PyTorch Transformer modules.
    Signature kept to be compatible with hyperparameter search:
    (embedding_dim, hidden_dim, vocab_size, tagset_size, dropout)
    """
    def __init__(self, embedding_dim: int, hidden_dim: int, vocab_size: int, tagset_size: int, dropout: float = 0.0, max_len: int = 512, nhead: int = 8, num_layers: int = 6):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.tagset_size = tagset_size
        self.dropout = dropout
        self.max_len = max_len
        self.nhead = nhead
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(max_len, embedding_dim)
        self.dropout_layer = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embedding_dim, tagset_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T]
        B, T = x.size()
        embeds = self.embedding(x)  # [B, T, E]
        pos_indices = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        pos_emb = self.pos_embedding(pos_indices)  # [B, T, E]
        embeds = embeds + pos_emb
        embeds = self.dropout_layer(embeds)
        enc_out = self.transformer(embeds)  # [B, T, E]
        logits = self.fc(enc_out)  # [B, T, tagset_size]
        return logits
