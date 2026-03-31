import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
import itertools

# Fine-tuning Completed!
# Best Val Loss: 0.0821
# Best Config: {'lr': 2e-05, 'batch_size': 16}

# HuggingFace Imports
from transformers import AutoTokenizer, AutoModelForMaskedLM
# Assuming preprocessing is in utils.py
from utils import preprocessing 

# --- 1. Dataset and Alignment Logic ---

class NERDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=128):
        """
        data: List of (list_of_words, list_of_tags)
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        words, labels = self.data[idx]
        
        # Tokenize words with offset mapping to align labels
        encoding = self.tokenizer(
            words,
            is_split_into_words=True,
            return_offsets_mapping=True,
            padding='max_length',
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )

        # Create aligned labels
        word_ids = encoding.word_ids() # Map tokens to original word indices
        aligned_labels = []
        
        previous_word_idx = None
        for word_idx in word_ids:
            if word_idx is None:
                # Special tokens ([CLS], [SEP], [PAD])
                aligned_labels.append(-100)
            elif word_idx != previous_word_idx:
                # First subword of a word
                aligned_labels.append(labels[word_idx])
            else:
                # Subsequent subwords (ignored in loss)
                aligned_labels.append(-100)
            previous_word_idx = word_idx

        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item['labels'] = torch.tensor(aligned_labels)
        return item

# --- 2. Data Preparation ---

def prepare_data(prep):
    # Load raw data from files via preprocessing utility
    all_sentences = []
    for fpath in prep.TRAIN_FILES:
        all_sentences.extend(prep.load_file(fpath))
    train_data = [(item["tokens"], item["tags"]) for item in all_sentences]
    
    val_sentences = prep.load_file(prep.DEV_FILE)
    val_data = [(item["tokens"], item["tags"]) for item in val_sentences]
    
    return train_data, val_data

# --- 3. DDP Setup ---

def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo", rank=rank, world_size=world_size)
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)

def cleanup():
    dist.destroy_process_group()

# --- 4. Training Worker ---

def train_worker(rank, world_size, train_data, val_data, tagset_size, config, shared_state):
    setup(rank, world_size)
    
    lr = config['lr']
    batch_size = config['batch_size']
    epochs = 3 # DistilBERT usually converges quickly
    
    exp_name = f"LR_{lr}_BS_{batch_size}"
    log_dir = os.path.join("runs/distilbert_finetuning", exp_name)
    
    writer = None
    if rank == 0:
        writer = SummaryWriter(log_dir)

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    
    # Load Tokenizer and Pre-trained Model
    tokenizer = AutoTokenizer.from_pretrained("../bert")
    model = AutoModelForMaskedLM.from_pretrained("../bert").to(device)
    
    model = DDP(model, device_ids=[rank] if torch.cuda.is_available() else None)
    
    # Optimizer (HF suggests small learning rates for fine-tuning)
    optimizer = optim.AdamW(model.parameters(), lr=lr)

    # Datasets
    train_set = NERDataset(train_data, tokenizer)
    val_set = NERDataset(val_data, tokenizer)
    
    train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank)
    train_loader = DataLoader(train_set, batch_size=batch_size, sampler=train_sampler)
    val_loader = DataLoader(val_set, batch_size=batch_size)

    for epoch in range(epochs):
        train_sampler.set_epoch(epoch)
        model.train()
        total_train_loss = 0
        
        for batch in train_loader:
            optimizer.zero_grad()
            
            # Move batch to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        if rank == 0:
            model.eval()
            total_val_loss = 0
            with torch.no_grad():
                for v_batch in val_loader:
                    v_input_ids = v_batch['input_ids'].to(device)
                    v_attn_mask = v_batch['attention_mask'].to(device)
                    v_labels = v_batch['labels'].to(device)
                    
                    v_outputs = model(v_input_ids, attention_mask=v_attn_mask, labels=v_labels)
                    total_val_loss += v_outputs.loss.item()
            
            avg_train_loss = total_train_loss / len(train_loader)
            avg_val_loss = total_val_loss / len(val_loader)
            
            writer.add_scalar('Loss/Train', avg_train_loss, epoch)
            writer.add_scalar('Loss/Valid', avg_val_loss, epoch)
            print(f"[{exp_name}] Epoch {epoch}: Val Loss = {avg_val_loss:.4f}")

            if avg_val_loss < shared_state['global_best_loss']:
                shared_state['global_best_loss'] = avg_val_loss
                shared_state['best_config'] = config
                save_path = "models/best_distilbert_ner.pth"
                os.makedirs("models", exist_ok=True)
                torch.save(model.module.state_dict(), save_path)
                print(f"!!! New Global Best found: {avg_val_loss:.4f}")

    if rank == 0: writer.close()
    cleanup()

# --- 5. Main Execution ---

if __name__ == "__main__":
    prep = preprocessing() 
    train_data, val_data = prepare_data(prep)
    
    # Number of unique NER tags in your dataset
    tagset_size = 37 

    # Recommended search space for BERT fine-tuning
    search_space = {
        'lr': [1e-5, 2e-5, 4e-5],
        'batch_size': [16, 32]
    }

    keys, values = zip(*search_space.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    manager = mp.Manager()
    shared_state = manager.dict()
    shared_state['global_best_loss'] = float('inf')
    shared_state['best_config'] = None
    
    world_size = torch.cuda.device_count() if torch.cuda.is_available() else 1
    
    for config in combinations:
        mp.spawn(
            train_worker,
            args=(world_size, train_data, val_data, tagset_size, config, shared_state),
            nprocs=world_size,
            join=True
        )

    print("\nFine-tuning Completed!")
    print(f"Best Val Loss: {shared_state['global_best_loss']:.4f}")
    print(f"Best Config: {shared_state['best_config']}")