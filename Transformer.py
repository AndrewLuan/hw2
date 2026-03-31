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
import itertools
import math

# Search Completed!
# Best Val Loss: 0.2221
# Best Config: {'lr': 0.001, 'emb_dim': 128, 'nhead': 8, 'num_layers': 4, 'dropout': 0.2}

# Assuming preprocessing is in utils.py
from utils import preprocessing 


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
        """
        Arguments:
            x: Tensor, shape [batch_size, seq_len, embedding_dim]
        """
        # x is batch_first=True, so we transpose for PE addition then transpose back
        x = x.transpose(0, 1) # [seq_len, batch_size, embedding_dim]
        x = x + self.pe[:x.size(0)]
        x = self.dropout(x)
        return x.transpose(0, 1) # [batch_size, seq_len, embedding_dim]



class TransformerTagger(nn.Module):
    def __init__(self, vocab_size, tagset_size, emb_dim, nhead, num_layers, dim_feedforward, dropout):
        super(TransformerTagger, self).__init__()
        self.emb_dim = emb_dim
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.pos_encoder = PositionalEncoding(emb_dim, dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.classifier = nn.Linear(emb_dim, tagset_size)

    def forward(self, src, src_key_padding_mask):
        # src shape: [batch_size, seq_len]
        # src_key_padding_mask shape: [batch_size, seq_len]
        
        # 1. Embedding + Scaling (Standard for Transformers)
        x = self.embedding(src) * math.sqrt(self.emb_dim)
        
        # 2. Add Positional Encoding
        x = self.pos_encoder(x)
        
        # 3. Transformer Encoder
        # src_key_padding_mask: True positions are ignored by self-attention
        output = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)
        
        # 4. Classification Layer
        logits = self.classifier(output)
        return logits

# --- 2. Data Preparation ---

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
            if word not in word_to_ix:
                word_to_ix[word] = len(word_to_ix)
    return train_data, val_data, word_to_ix

class NERDataset(Dataset):
    def __init__(self, data, word_to_ix):
        self.data = data
        self.word_to_ix = word_to_ix

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sent, tags = self.data[idx]
        x = torch.tensor([self.word_to_ix.get(w, 1) for w in sent], dtype=torch.long)
        y = torch.tensor(tags, dtype=torch.long)
        return x, y

def collate_fn(batch):
    sentences, tags = zip(*batch)
    sentences_padded = pad_sequence(sentences, batch_first=True, padding_value=0)
    tags_padded = pad_sequence(tags, batch_first=True, padding_value=-1)
    # Mask: True for padded tokens (0 in sentences_padded)
    # This matches PyTorch's src_key_padding_mask API
    src_key_padding_mask = (sentences_padded == 0)
    return sentences_padded, tags_padded, src_key_padding_mask

# --- 3. DDP Setup ---

def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo", rank=rank, world_size=world_size)
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)

def cleanup():
    dist.destroy_process_group()

# --- 4. Core Training & Validation ---

def train_worker(rank, world_size, train_data, val_data, word_to_ix, tagset_size, config, shared_state):
    setup(rank, world_size)
    
    emb_dim = config['emb_dim']
    nhead = config['nhead']
    num_layers = config['num_layers']
    lr = config['lr']
    dropout = config['dropout']
    epochs = 10 
    
    exp_name = f"LR_{lr}_EMB_{emb_dim}_NH_{nhead}_NL_{num_layers}"
    log_dir = os.path.join("runs/transformer_search", exp_name)
    
    writer = None
    if rank == 0:
        writer = SummaryWriter(log_dir)

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    
    # Initialize Transformer instead of LSTM
    model = TransformerTagger(
        vocab_size=len(word_to_ix),
        tagset_size=tagset_size,
        emb_dim=emb_dim,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=emb_dim * 4,
        dropout=dropout
    ).to(device)
    
    model = DDP(model, device_ids=[rank] if torch.cuda.is_available() else None)
    
    loss_function = nn.CrossEntropyLoss(ignore_index=-1)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_set = NERDataset(train_data, word_to_ix)
    val_set = NERDataset(val_data, word_to_ix)
    train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank)
    train_loader = DataLoader(train_set, batch_size=32, sampler=train_sampler, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=32, collate_fn=collate_fn)

    for epoch in range(epochs):
        train_sampler.set_epoch(epoch)
        model.train()
        total_train_loss = 0
        for sentences, targets, masks in train_loader:
            sentences, targets, masks = sentences.to(device), targets.to(device), masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(sentences, src_key_padding_mask=masks)
            
            # Reshape for CrossEntropy (N*S, C)
            loss = loss_function(outputs.view(-1, tagset_size), targets.view(-1))
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        if rank == 0:
            model.eval()
            total_val_loss = 0
            with torch.no_grad():
                for v_sentences, v_targets, v_masks in val_loader:
                    v_sentences, v_targets, v_masks = v_sentences.to(device), v_targets.to(device), v_masks.to(device)
                    v_outputs = model(v_sentences, src_key_padding_mask=v_masks)
                    v_loss = loss_function(v_outputs.view(-1, tagset_size), v_targets.view(-1))
                    total_val_loss += v_loss.item()
            
            avg_train_loss = total_train_loss / len(train_loader)
            avg_val_loss = total_val_loss / len(val_loader)
            
            writer.add_scalar('Loss/Train', avg_train_loss, epoch)
            writer.add_scalar('Loss/Valid', avg_val_loss, epoch)
            print(f"[{exp_name}] Epoch {epoch}: Val Loss = {avg_val_loss:.4f}")

            if avg_val_loss < shared_state['global_best_loss']:
                shared_state['global_best_loss'] = avg_val_loss
                shared_state['best_config'] = config
                save_path = "models/best_model_Transformer.pth"
                os.makedirs("models", exist_ok=True)
                torch.save({
                    'model_state_dict': model.module.state_dict(),
                    'config': config,
                    'word_to_ix': word_to_ix
                }, save_path)
                print(f"!!! New Global Best found: {avg_val_loss:.4f}")

    if rank == 0: writer.close()
    cleanup()

# --- 5. Main Loop ---

if __name__ == "__main__":
    prep = preprocessing() 
    train_data, val_data, word_to_ix = prepare_data(prep)
    tagset_size = 37 # Ensure this matches your specific dataset

    # Search Space for Transformer
    search_space = {
        'lr': [1e-3, 5e-4],
        'emb_dim': [64, 128], # Must be divisible by nhead
        'nhead': [4, 8],
        'num_layers': [4],
        'dropout': [0.2]
    }

    keys, values = zip(*search_space.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values) if v[1] % v[2] == 0]
    
    manager = mp.Manager()
    shared_state = manager.dict()
    shared_state['global_best_loss'] = float('inf')
    shared_state['best_config'] = None
    
    world_size = torch.cuda.device_count() if torch.cuda.is_available() else 1
    
    for config in combinations:
        mp.spawn(
            train_worker,
            args=(world_size, train_data, val_data, word_to_ix, tagset_size, config, shared_state),
            nprocs=world_size,
            join=True
        )

    print("\nSearch Completed!")
    print(f"Best Val Loss: {shared_state['global_best_loss']:.4f}")
    print(f"Best Config: {shared_state['best_config']}")