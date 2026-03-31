import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import itertools


from utils import preprocessing 

# ==============================
# Search Completed!
# Best Global Val Loss: 0.1616
# Best Config: {'lr': 0.001, 'emb_dim': 128, 'hidden_dim': 128, 'dropout': 0.5}
# ==============================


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
    return sentences_padded, tags_padded

class LSTMTagger(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, vocab_size, tagset_size, dropout):
        super(LSTMTagger, self).__init__()
        self.word_embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.hidden2tag = nn.Linear(hidden_dim * 2, tagset_size)

    def forward(self, sentence):
        embeds = self.word_embeddings(sentence)
        lstm_out, _ = self.lstm(embeds)
        lstm_out = self.dropout(lstm_out)
        return self.hidden2tag(lstm_out)

# --- 3. DDP 设置 ---
def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo", rank=rank, world_size=world_size)
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)

def cleanup():
    dist.destroy_process_group()

# --- 4. 核心训练与验证函数 ---
def train_worker(rank, world_size, train_data, val_data, word_to_ix, tagset_size, config, shared_state):
    setup(rank, world_size)
    
    # 1. 准备超参和日志
    emb_dim = config['emb_dim']
    hidden_dim = config['hidden_dim']
    lr = config['lr']
    dropout = config['dropout']
    epochs = 10 
    
    # 日志文件夹包含超参信息，方便在 Tensorboard 中检索和对比
    exp_name = f"LR_{lr}_EMB_{emb_dim}_HID_{hidden_dim}_DO_{dropout}"
    log_dir = os.path.join("runs/hparam_search", exp_name)
    
    writer = None
    if rank == 0:
        writer = SummaryWriter(log_dir)

    # 2. 初始化模型
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    model = LSTMTagger(emb_dim, hidden_dim, len(word_to_ix), tagset_size, dropout).to(device)
    model = DDP(model, device_ids=[rank] if torch.cuda.is_available() else None)
    
    loss_function = nn.CrossEntropyLoss(ignore_index=-1)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # 3. 数据加载
    train_set = NERDataset(train_data, word_to_ix)
    val_set = NERDataset(val_data, word_to_ix)
    train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank)
    train_loader = DataLoader(train_set, batch_size=32, sampler=train_sampler, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=32, collate_fn=collate_fn)

    for epoch in range(epochs):
        train_sampler.set_epoch(epoch)
        model.train()
        total_train_loss = 0
        for sentences, targets in train_loader:
            sentences, targets = sentences.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(sentences)
            loss = loss_function(outputs.view(-1, tagset_size), targets.view(-1))
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        # 4. 验证与全局最优模型保存
        if rank == 0:
            model.eval()
            total_val_loss = 0
            with torch.no_grad():
                for v_sentences, v_targets in val_loader:
                    v_sentences, v_targets = v_sentences.to(device), v_targets.to(device)
                    v_outputs = model(v_sentences)
                    v_loss = loss_function(v_outputs.view(-1, tagset_size), v_targets.view(-1))
                    total_val_loss += v_loss.item()
            
            avg_train_loss = total_train_loss / len(train_loader)
            avg_val_loss = total_val_loss / len(val_loader)
            
            # 写入 TensorBoard
            writer.add_scalar('Loss/Train', avg_train_loss, epoch)
            writer.add_scalar('Loss/Valid', avg_val_loss, epoch)
            
            print(f"[{exp_name}] Epoch {epoch}: Val Loss = {avg_val_loss:.4f}")

            # --- 关键逻辑：跨超参组合对比 ---
            # 如果当前验证集 Loss 低于所有实验中见过的最低 Loss
            if avg_val_loss < shared_state['global_best_loss']:
                shared_state['global_best_loss'] = avg_val_loss
                shared_state['best_config'] = config
                
                # 保存全局最好的模型
                save_path = "models/best_model_BiLSTM.pth"
                os.makedirs("models", exist_ok=True)
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': avg_val_loss,
                    'config': config
                }, save_path)
                print(f"!!! New Global Best found: {avg_val_loss:.4f} (Config: {exp_name})")

    if rank == 0: writer.close()
    cleanup()

# --- 5. 主程序与超参循环 ---
if __name__ == "__main__":
    # 初始化数据
    prep = preprocessing() # 你的预处理类
    train_data, val_data, word_to_ix = prepare_data(prep)
    tagset_size = 37 # 根据你的 tag_to_ix 长度

    # 定义超参搜索空间
    search_space = {
        'lr': [1e-3, 5e-4],
        'emb_dim': [64, 128],
        'hidden_dim': [128],
        'dropout': [0.3, 0.5]
    }

    # 生成所有组合
    keys, values = zip(*search_space.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    #跨进程共享
    manager = mp.Manager()
    shared_state = manager.dict()
    shared_state['global_best_loss'] = float('inf')
    shared_state['best_config'] = None
    
    world_size = torch.cuda.device_count() if torch.cuda.is_available() else 1
    print(f"Starting Grid Search. Total combinations: {len(combinations)}")
    print(f"Total experiments to run: {len(combinations)}")

    for config in combinations:
        mp.spawn(
            train_worker,
            args=(world_size, train_data, val_data, word_to_ix, tagset_size, config, shared_state),
            nprocs=world_size,
            join=True
        )

    print("\n" + "="*30)
    print("Search Completed!")
    print(f"Best Global Val Loss: {shared_state['global_best_loss']:.4f}")
    print(f"Best Config: {shared_state['best_config']}")
    print("="*30)