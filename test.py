import torch
from BiLSTM import LSTMTagger
from Transformer import TransformerTagger
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForMaskedLM
from utils import preprocessing 
import os
from sklearn.metrics import classification_report, accuracy_score
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

lstm_model = LSTMTagger(128, 128, 41326, 37, 0.5)
lstm_path = "../models/best_model_BiLSTM.pth"
if os.path.exists(lstm_path):
    print("Loading BiLSTM...")
    checkpoint = torch.load(lstm_path, map_location=device)
    # 如果保存的是字典，取其中的 model_state_dict；如果直接是权重，就直接用
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        lstm_model.load_state_dict(checkpoint['model_state_dict'])
    else:
        lstm_model.load_state_dict(checkpoint)
    
    lstm_model.to(device)
transformer_model = TransformerTagger(
        vocab_size=41326,
        tagset_size=37,
        emb_dim=128,
        nhead=8,
        num_layers=4,
        dim_feedforward=512,
        dropout=0.2
    )
transformer_path="../models/best_model_Transformer.pth"
if os.path.exists(transformer_path):
    print("Loading Transformer...")
    checkpoint_trans = torch.load(transformer_path, map_location=device)
    if isinstance(checkpoint_trans, dict) and 'model_state_dict' in checkpoint_trans:
        transformer_model.load_state_dict(checkpoint_trans['model_state_dict'])
    else:
        transformer_model.load_state_dict(checkpoint_trans)
    
    transformer_model.to(device)
tokenizer = AutoTokenizer.from_pretrained("../bert")
BERT_model = AutoModelForMaskedLM.from_pretrained("../bert").to(device)
BERT_model.load_state_dict(torch.load("../models/best_distilbert_ner.pth", map_location=device))
BERT_model.eval()
BERT_model.to(device)


class NERTestDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=128):
        self.data = data # list of {'tokens': [...], 'tags': [...]}
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        words = self.data[idx]['tokens']
        labels = self.data[idx]['tags']
        
        encoding = self.tokenizer(
            words,
            is_split_into_words=True,
            return_offsets_mapping=True,
            padding='max_length',
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )

        word_ids = encoding.word_ids()
        aligned_labels = []
        previous_word_idx = None
        
        for word_idx in word_ids:
            if word_idx is None:
                aligned_labels.append(-100) # 忽略特殊 token
            elif word_idx != previous_word_idx:
                aligned_labels.append(labels[word_idx]) # 只取第一个 subword 的标签
            else:
                aligned_labels.append(-100) # 忽略后续 subword
            previous_word_idx = word_idx

        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item['labels'] = torch.tensor(aligned_labels)
        item['raw_tokens'] = words # 存一下原始词用于导出文件
        return item

def evaluate_and_save(model, dataloader, device, output_filename, id2tag, model_type="bert"):
    model.eval()
    all_preds = []
    all_labels = []
    
    with open(output_filename, 'w', encoding='utf-8') as f:
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                raw_tokens = batch['raw_tokens']

                # 适配不同模型的输出
                if model_type == "bert":
                    outputs = model(input_ids, attention_mask=attention_mask)
                    logits = outputs.logits
                else:
                    # BiLSTM 和 Transformer 假设直接返回 logits
                    logits = model(input_ids)
                
                preds = torch.argmax(logits, dim=-1)

                # 过滤掉 -100 的标签（即只保留有效 token 的预测）
                for i in range(len(labels)):
                    valid_mask = labels[i] != -100
                    valid_preds = preds[i][valid_mask].cpu().numpy()
                    valid_labels = labels[i][valid_mask].cpu().numpy()
                    
                    all_preds.extend(valid_preds)
                    all_labels.extend(valid_labels)

                    # 写入文件：单词 预测标签
                    current_tokens = [t[0] if isinstance(t, list) else t for t in raw_tokens] # 修正 batch 取出的 string 格式
                    for j, p_id in enumerate(valid_preds):
                        token = raw_tokens[j][i] # 根据 DataLoader 的行为取词
                        f.write(f"{token} {id2tag[p_id]}\n")
                    f.write("\n")

    # 计算指标
    acc = accuracy_score(all_labels, all_preds)
    # NER 常用宏平均 F1
    report = classification_report(all_labels, all_preds, digits=4)
    
    print(f"--- {model_type.upper()} Evaluation Results ---")
    print(f"Accuracy: {acc:.4f}")
    print(report)
    return acc



if __name__ == "__main__":

    prep = preprocessing()
    test_raw_data = prep.load_file(prep.TEST_FILE)
    print(f"Loaded {len(test_raw_data)} test sentences.")


    test_dataset = NERTestDataset(test_raw_data, tokenizer)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # C. 定义 ID 到 标签 的映射 (根据你的 tagset_size=37 确定)
    # 这里的 id2tag 必须和你训练时使用的顺序完全一致
    id2tag = {"O": 0, "B-CARDINAL": 1, "B-DATE": 2, "I-DATE": 3, "B-PERSON": 4, "I-PERSON": 5, "B-NORP": 6, "B-GPE": 7, "I-GPE": 8, "B-LAW": 9, "I-LAW": 10, "B-ORG": 11, "I-ORG": 12, "B-PERCENT": 13, "I-PERCENT": 14, "B-ORDINAL": 15, "B-MONEY": 16, "I-MONEY": 17, "B-WORK_OF_ART": 18, "I-WORK_OF_ART": 19, "B-FAC": 20, "B-TIME": 21, "I-CARDINAL": 22, "B-LOC": 23, "B-QUANTITY": 24, "I-QUANTITY": 25, "I-NORP": 26, "I-LOC": 27, "B-PRODUCT": 28, "I-TIME": 29, "B-EVENT": 30, "I-EVENT": 31, "I-FAC": 32, "B-LANGUAGE": 33, "I-PRODUCT": 34, "I-ORDINAL": 35, "I-LANGUAGE": 36}
    # 如果你有实际的标签列表，请替换： id2tag = {0: "O", 1: "B-PER", ...}


    evaluate_and_save(lstm_model.to(device), test_loader, device, "results.lstm.txt", id2tag, "lstm")

    evaluate_and_save(transformer_model.to(device), test_loader, device, "results.transformer.txt", id2tag, "transformer")

    evaluate_and_save(BERT_model.to(device), test_loader, device, "results.distilbert.txt", id2tag, "bert")