
from tensorboardX import SummaryWriter
from ast import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
from utils import preprocessing
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence


log_dir = "runs/BILSTM_experiment"
writer = SummaryWriter(log_dir)

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else
    "cpu")
print(device)

prep = preprocessing()

all_sentences = []
for fpath in prep.TRAIN_FILES:
    all_sentences.extend(prep.load_file(fpath))

training_data = [(item["tokens"], item["tags"])
                 # List[Tuple[list[str], List[str]]]
                 for item in all_sentences]
if training_data:
    print(f"Loaded {len(training_data)} sentences.")
    print(f"Sample: {training_data[0]}")


class NERDataset(Dataset):
    def __init__(self, data, word_to_ix):
        self.data = data
        self.word_to_ix = word_to_ix

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sent, tags = self.data[idx]
        x = torch.tensor([self.word_to_ix[w] for w in sent], dtype=torch.long)
        y = torch.tensor(tags, dtype=torch.long)
        return x, y


def collate_fn(batch):
    sentences, tags = zip(*batch)
    sentences_padded = pad_sequence(
        sentences, batch_first=True, padding_value=0)
    tags_padded = pad_sequence(
        tags, batch_first=True, padding_value=-1)  # -1 表示忽略计算
    return sentences_padded, tags_padded


word_to_ix = {}
# For each words-list (sentence) and tags-list in each tuple of training_data
for sent, tags in training_data:
    for word in sent:
        if word not in word_to_ix:  # word has not been assigned an index yet
            # Assign each word with a unique index
            word_to_ix[word] = len(word_to_ix)


tag_to_ix = {"O": 0, "B-CARDINAL": 1, "B-DATE": 2, "I-DATE": 3, "B-PERSON": 4, "I-PERSON": 5, "B-NORP": 6, "B-GPE": 7, "I-GPE": 8, "B-LAW": 9, "I-LAW": 10, "B-ORG": 11, "I-ORG": 12, "B-PERCENT": 13, "I-PERCENT": 14, "B-ORDINAL": 15, "B-MONEY": 16, "I-MONEY": 17, "B-WORK_OF_ART": 18, "I-WORK_OF_ART": 19,
             "B-FAC": 20, "B-TIME": 21, "I-CARDINAL": 22, "B-LOC": 23, "B-QUANTITY": 24, "I-QUANTITY": 25, "I-NORP": 26, "I-LOC": 27, "B-PRODUCT": 28, "I-TIME": 29, "B-EVENT": 30, "I-EVENT": 31, "I-FAC": 32, "B-LANGUAGE": 33, "I-PRODUCT": 34, "I-ORDINAL": 35, "I-LANGUAGE": 36}  # Assign each tag with a unique index
TAGSET_SIZE = len(tag_to_ix)
VOCAB_SIZE = len(word_to_ix) + 1
# These will usually be more like 32 or 64 dimensional.
# We will keep them small, so we can see how the weights change as we train.
EMBEDDING_DIM = 128
HIDDEN_DIM = 128


train_dataset = NERDataset(training_data, word_to_ix)
train_loader = DataLoader(train_dataset, batch_size=32,
                          shuffle=True, collate_fn=collate_fn)


class LSTMTagger(nn.Module):

    def __init__(self, embedding_dim, hidden_dim, vocab_size, tagset_size, dropout=0.5):
        super(LSTMTagger, self).__init__()
        self.hidden_dim = hidden_dim

        self.word_embeddings = nn.Embedding(vocab_size, embedding_dim)

        # The LSTM takes word embeddings as inputs, and outputs hidden states
        # with dimensionality hidden_dim.
        self.lstm = nn.LSTM(embedding_dim, hidden_dim,
                            bidirectional=True, batch_first=True)

        # to prevent overfitting
        self.dropout = nn.Dropout(dropout)

        # Hidden layer maps from 2*hidden_dim (due to bidirection) to tag space
        self.hidden2tag = nn.Linear(hidden_dim * 2, tagset_size)

    def forward(self, sentence):
        # sentence shape: [batch, seq_len]

        embeds = self.word_embeddings(sentence)
        # embeds: [batch, seq_len, embedding_dim]
        lstm_out, _ = self.lstm(embeds)
        # lstm_out: [batch, seq_len, 2*hidden]
        lstm_out = self.dropout(lstm_out)
        tag_space = self.hidden2tag(lstm_out)
        # [batch, seq_len, tagset]
        return tag_space  # later use CELoss


model = LSTMTagger(EMBEDDING_DIM, HIDDEN_DIM,
                   VOCAB_SIZE, TAGSET_SIZE).to(device)
# ignore_index=-1 (tags)
loss_function = nn.CrossEntropyLoss(ignore_index=-1)
optimizer = optim.Adam(model.parameters(), lr=0.001)  # Adam faster than SGD
writer = SummaryWriter('runs/BiLSTM_experiment')
(example, _) = next(iter(train_loader))
writer.add_graph(model, input_to_model=example.to(device))

for epoch in tqdm(range(10)):
    model.train()
    total_loss = 0.0
    for batch_idx, (sentences, targets) in enumerate(train_loader):

        sent_2device, targets = sentences.to(
            device), targets.to(device)

        model.zero_grad()

        tag_scores = model(sent_2device)
        logits = tag_scores.view(-1, TAGSET_SIZE)
        target_flat = targets.view(-1)

        loss = loss_function(logits, target_flat)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        if batch_idx % 100 == 0:
            print(f"Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(train_loader)
    writer.add_scalar('Loss/Train', avg_loss, epoch)

writer.close()
print(f"训练完成，日志已保存至 {log_dir}")
