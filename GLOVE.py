import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torch.nn.utils.rnn import pad_sequence
from torch.utils.tensorboard import SummaryWriter
import math
import numpy as np

# Assuming preprocessing is in utils.py
from utils import preprocessing 

# --- 1. GloVe Loading Utility ---

def load_glove_embeddings(path, word_to_ix, emb_dim):
    """
    Loads GloVe vectors and creates a weight matrix for nn.Embedding.
    """
    print(f"Loading GloVe embeddings from {path}...")
    # Initialize random weights for words not in GloVe
    embeddings_matrix = torch.randn(len(word_to_ix), emb_dim)
    
    # Optional: Set <PAD> to zeros
    if "<PAD>" in word_to_ix:
        embeddings_matrix[word_to_ix["<PAD>"]] = torch.zeros(emb_dim)

    found_count = 0
    try:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                values = line.split()
                word = values[0]
                if word in word_to_ix:
                    # Convert to float and ensure it matches emb_dim
                    vector = torch.tensor([float(x) for x in values[1:]], dtype=torch.float32)
                    
                    # If GloVe dim != emb_dim, you'd need to truncate or pad. 
                    # Ideally, these should match (e.g., use 100d GloVe for 100d model).
                    if len(vector) == emb_dim:
                        embeddings_matrix[word_to_ix[word]] = vector
                        found_count += 1
    except FileNotFoundError:
        print(f"Warning: GloVe file not found at {path}. Using random initialization.")

    print(f"Successfully loaded {found_count}/{len(word_to_ix)} words from GloVe.")
    return embeddings_matrix

# --- 2. Model Definition ---

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x.transpose(0, 1) 
        x = x + self.pe[:x.size(0)]
        return self.dropout(x).transpose(0, 1)

class TransformerTagger(nn.Module):
    def __init__(self, vocab_size, tagset_size, emb_dim, nhead, num_layers, dropout, pretrained_weight=None):
        super(TransformerTagger, self).__init__()
        self.emb_dim = emb_dim
        
        # Initialize with GloVe if provided
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        if pretrained_weight is not None:
            self.embedding.weight.data.copy_(pretrained_weight)
            # self.embedding.weight.requires_grad = False # Optional: Freeze embeddings
            
        self.pos_encoder = PositionalEncoding(emb_dim, dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim, 
            nhead=nhead, 
            dim_feedforward=emb_dim * 4, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(emb_dim, tagset_size)

    def forward(self, src, src_key_padding_mask):
        x = self.embedding(src) * math.sqrt(self.emb_dim)
        x = self.pos_encoder(x)
        output = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)
        return self.classifier(output)

# --- 3. Data & Training Logic ---

def prepare_data(prep):
    all_sentences = []
    for fpath in prep.TRAIN_FILES:
        all_sentences.extend(prep.load_file(fpath))
    train_data = [(item["tokens"], item["tags"]) for item in all_sentences]
    val_sentences = prep.load_file(prep.DEV_FILE)
    val_data = [(item["tokens"], item["tags"]) for item in val_sentences]
    
    word_to_ix = {"<PAD>": 0, "<UNK>": 1}
    for sent, _ in train_data:
        for word in sent:
            word = word.lower() # GloVe is usually lowercase
            if word not in word_to_ix:
                word_to_ix[word] = len(word_to_ix)
    return train_data, val_data, word_to_ix

class NERDataset(Dataset):
    def __init__(self, data, word_to_ix):
        self.data = data
        self.word_to_ix = word_to_ix

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        sent, tags = self.data[idx]
        x = torch.tensor([self.word_to_ix.get(w.lower(), 1) for w in sent], dtype=torch.long)
        y = torch.tensor(tags, dtype=torch.long)
        return x, y

def collate_fn(batch):
    sentences, tags = zip(*batch)
    sentences_padded = pad_sequence(sentences, batch_first=True, padding_value=0)
    tags_padded = pad_sequence(tags, batch_first=True, padding_value=-1)
    mask = (sentences_padded == 0)
    return sentences_padded, tags_padded, mask

def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo", rank=rank, world_size=world_size)
    if torch.cuda.is_available(): torch.cuda.set_device(rank)

def train_worker(rank, world_size, train_data, val_data, word_to_ix, tagset_size, config, pretrained_weight):
    setup(rank, world_size)
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    
    model = TransformerTagger(
        vocab_size=len(word_to_ix),
        tagset_size=tagset_size,
        emb_dim=config['emb_dim'],
        nhead=config['nhead'],
        num_layers=config['num_layers'],
        dropout=config['dropout'],
        pretrained_weight=pretrained_weight
    ).to(device)
    
    model = DDP(model, device_ids=[rank] if torch.cuda.is_available() else None)
    
    loss_function = nn.CrossEntropyLoss(ignore_index=-1)
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])

    train_set = NERDataset(train_data, word_to_ix)
    val_set = NERDataset(val_data, word_to_ix)
    train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank)
    train_loader = DataLoader(train_set, batch_size=32, sampler=train_sampler, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=32, collate_fn=collate_fn)

    for epoch in range(10):
        train_sampler.set_epoch(epoch)
        model.train()
        for sentences, targets, masks in train_loader:
            sentences, targets, masks = sentences.to(device), targets.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(sentences, src_key_padding_mask=masks)
            loss = loss_function(outputs.view(-1, tagset_size), targets.view(-1))
            loss.backward()
            optimizer.step()

        if rank == 0:
            model.eval()
            total_val_loss = 0
            with torch.no_grad():
                for v_sentences, v_targets, v_masks in val_loader:
                    v_sentences, v_targets, v_masks = v_sentences.to(device), v_targets.to(device), v_masks.to(device)
                    v_outputs = model(v_sentences, src_key_padding_mask=v_masks)
                    v_loss = loss_function(v_outputs.view(-1, tagset_size), v_targets.view(-1))
                    total_val_loss += v_loss.item()
            print(f"Epoch {epoch}: Val Loss = {total_val_loss / len(val_loader):.4f}")

    dist.destroy_process_group()

# --- 4. Main Execution ---

if __name__ == "__main__":
    prep = preprocessing() 
    train_data, val_data, word_to_ix = prepare_data(prep)
    tagset_size = 37 
    
    # Specific configuration provided
    config = {'lr': 0.001, 'emb_dim': 128, 'nhead': 8, 'num_layers': 4, 'dropout': 0.2}
    
    # Load GloVe. 
    # NOTE: Ensure 'glove.6B.100d.txt' exists or update path. 
    # If using 100d GloVe, set config['emb_dim'] to 100.
    glove_path = "path/to/glove.6B.128d.txt" 
    pretrained_emb = load_glove_embeddings(glove_path, word_to_ix, config['emb_dim'])

    world_size = torch.cuda.device_count() if torch.cuda.is_available() else 1
    mp.spawn(
        train_worker,
        args=(world_size, train_data, val_data, word_to_ix, tagset_size, config, pretrained_emb),
        nprocs=world_size,
        join=True
    )