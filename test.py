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
    
    print(f"--- Starting Evaluation: {model_type.upper()} ---")
    
    with open(output_filename, 'w', encoding='utf-8') as f:
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(device)
                labels = batch['labels'].to(device)
                # 注意：raw_tokens 在 batch_size=1 时结构是 [('word',), ('word',)...]
                raw_tokens = [t[0] for t in batch['raw_tokens']]

                attention_mask = batch['attention_mask'].to(device)

                # --- 根据模型类型调用 forward ---
                if model_type == "bert":
                    outputs = model(input_ids, attention_mask=attention_mask)
                    logits = outputs.logits
                    
                elif model_type == "transformer":
                    # Transformer 通常需要 src_key_padding_mask
                    # 注意：PyTorch 的 Transformer Mask 通常要求 padding 处为 True
                    # 所以我们将 0(padding) 转为 True, 1(valid) 转为 False
                    src_key_padding_mask = (attention_mask == 0) 
                    
                    # 调用模型，传入掩码
                    logits = model(input_ids, src_key_padding_mask=src_key_padding_mask)
                    
                elif model_type == "lstm":
                    # BiLSTM 通常只需要 input_ids
                    logits = model(input_ids)
                
                # --- 后续处理逻辑相同 ---
                preds = torch.argmax(logits, dim=-1).squeeze(0).cpu().numpy()
                targets = labels.squeeze(0).cpu().numpy()

                valid_mask = (targets != -100)
                active_preds = preds[valid_mask]
                active_labels = targets[valid_mask]
                
                for i in range(len(active_labels)):
                    token = raw_tokens[i]
                    p_id = int(active_preds[i])
                    tag_str = id2tag.get(p_id, f"UNK_{p_id}")
                    f.write(f"{token} {tag_str}\n")
                    all_preds.append(p_id)
                    all_labels.append(int(active_labels[i]))
                
                f.write("\n")

    # 4. 计算指标
    acc = accuracy_score(all_labels, all_preds)
    
    # 过滤掉标签 0 (O)，因为 'O' 标签太多会虚高 F1 分数，这是 NER 的惯例
    # 但为了简单，我们先看全量的 report
    target_names = [id2tag[i] for i in range(len(id2tag))]
    report = classification_report(all_labels, all_preds, labels=list(id2tag.keys()), 
                                   target_names=target_names, digits=4, zero_division=0)
    
    print(f"Accuracy: {acc:.4f}")
    print(report)
    print(f"Results saved to {output_filename}\n")



if __name__ == "__main__":

    prep = preprocessing()
    test_raw_data = prep.load_file(prep.TEST_FILE)
    print(f"Loaded {len(test_raw_data)} test sentences.")


    test_dataset = NERTestDataset(test_raw_data, tokenizer)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # C. 定义 ID 到 标签 的映射 (根据你的 tagset_size=37 确定)
    # 这里的 id2tag 必须和你训练时使用的顺序完全一致
    tag2id = {"O": 0, "B-CARDINAL": 1, "B-DATE": 2, "I-DATE": 3, "B-PERSON": 4, "I-PERSON": 5, "B-NORP": 6, "B-GPE": 7, "I-GPE": 8, "B-LAW": 9, "I-LAW": 10, "B-ORG": 11, "I-ORG": 12, "B-PERCENT": 13, "I-PERCENT": 14, "B-ORDINAL": 15, "B-MONEY": 16, "I-MONEY": 17, "B-WORK_OF_ART": 18, "I-WORK_OF_ART": 19, "B-FAC": 20, "B-TIME": 21, "I-CARDINAL": 22, "B-LOC": 23, "B-QUANTITY": 24, "I-QUANTITY": 25, "I-NORP": 26, "I-LOC": 27, "B-PRODUCT": 28, "I-TIME": 29, "B-EVENT": 30, "I-EVENT": 31, "I-FAC": 32, "B-LANGUAGE": 33, "I-PRODUCT": 34, "I-ORDINAL": 35, "I-LANGUAGE": 36}
    id2tag = {v: k for k, v in tag2id.items()}


    evaluate_and_save(lstm_model.to(device), test_loader, device, "results.lstm.txt", id2tag, "lstm")

    evaluate_and_save(transformer_model.to(device), test_loader, device, "results.transformer.txt", id2tag, "transformer")

    evaluate_and_save(BERT_model.to(device), test_loader, device, "results.distilbert.txt", id2tag, "bert")
    
"""
--- Starting Evaluation: LSTM ---
Accuracy: 0.6434
               precision    recall  f1-score   support

            O     0.8549    0.7421    0.7945    131770
   B-CARDINAL     0.0540    0.1326    0.0767       935
       B-DATE     0.0072    0.0069    0.0070      1601
       I-DATE     0.0047    0.0005    0.0009      2009
     B-PERSON     0.0185    0.0508    0.0271      1988
     I-PERSON     0.0099    0.0290    0.0148      1412
       B-NORP     0.0146    0.0166    0.0156       841
        B-GPE     0.0013    0.0027    0.0017      2240
        I-GPE     0.0084    0.0016    0.0027       628
        B-LAW     0.0000    0.0000    0.0000        40
        I-LAW     0.0000    0.0000    0.0000       105
        B-ORG     0.0079    0.0412    0.0133      1795
        I-ORG     0.0076    0.0254    0.0117      2406
    B-PERCENT     0.0000    0.0000    0.0000       348
    I-PERCENT     0.0000    0.0000    0.0000       520
    B-ORDINAL     0.0000    0.0000    0.0000       195
      B-MONEY     0.0000    0.0000    0.0000       313
      I-MONEY     0.0000    0.0000    0.0000       683
B-WORK_OF_ART     0.0000    0.0000    0.0000       166
I-WORK_OF_ART     0.0028    0.0030    0.0029       337
        B-FAC     0.0000    0.0000    0.0000       135
       B-TIME     0.0000    0.0000    0.0000       212
   I-CARDINAL     0.0020    0.0030    0.0024       331
        B-LOC     0.0000    0.0000    0.0000       179
   B-QUANTITY     0.0000    0.0000    0.0000       105
   I-QUANTITY     0.0000    0.0000    0.0000       206
       I-NORP     0.0000    0.0000    0.0000       160
        I-LOC     0.0000    0.0000    0.0000       180
    B-PRODUCT     0.0000    0.0000    0.0000        76
       I-TIME     0.0000    0.0000    0.0000       255
      B-EVENT     0.0000    0.0000    0.0000        63
      I-EVENT     0.0000    0.0000    0.0000       130
        I-FAC     0.0000    0.0000    0.0000       213
   B-LANGUAGE     0.0000    0.0000    0.0000        22
    I-PRODUCT     0.0000    0.0000    0.0000        69
    I-ORDINAL     0.0000    0.0000    0.0000         4
   I-LANGUAGE     0.0000    0.0000    0.0000         0

     accuracy                         0.6434    152672
    macro avg     0.0269    0.0285    0.0263    152672
 weighted avg     0.7390    0.6434    0.6873    152672

Results saved to results.lstm.txt

--- Starting Evaluation: TRANSFORMER ---
/opt/conda/lib/python3.11/site-packages/torch/nn/modules/transformer.py:515: UserWarning: The PyTorch API of nested tensors is in prototype stage and will change in the near future. We recommend specifying layout=torch.jagged when constructing a nested tensor, as this layout receives active development, has better operator coverage, and works with torch.compile. (Triggered internally at /pytorch/aten/src/ATen/NestedTensorImpl.cpp:178.)
  output = torch._nested_tensor_from_mask(
Accuracy: 0.6095
               precision    recall  f1-score   support

            O     0.8543    0.7026    0.7711    131770
   B-CARDINAL     0.0479    0.1390    0.0713       935
       B-DATE     0.0073    0.0056    0.0063      1601
       I-DATE     0.0105    0.0080    0.0090      2009
     B-PERSON     0.0155    0.0322    0.0209      1988
     I-PERSON     0.0054    0.0120    0.0074      1412
       B-NORP     0.0028    0.0024    0.0026       841
        B-GPE     0.0016    0.0040    0.0023      2240
        I-GPE     0.0000    0.0000    0.0000       628
        B-LAW     0.0000    0.0000    0.0000        40
        I-LAW     0.0000    0.0000    0.0000       105
        B-ORG     0.0109    0.0301    0.0160      1795
        I-ORG     0.0094    0.0694    0.0166      2406
    B-PERCENT     0.0000    0.0000    0.0000       348
    I-PERCENT     0.0000    0.0000    0.0000       520
    B-ORDINAL     0.0000    0.0000    0.0000       195
      B-MONEY     0.0000    0.0000    0.0000       313
      I-MONEY     0.0000    0.0000    0.0000       683
B-WORK_OF_ART     0.0000    0.0000    0.0000       166
I-WORK_OF_ART     0.0000    0.0000    0.0000       337
        B-FAC     0.0000    0.0000    0.0000       135
       B-TIME     0.0000    0.0000    0.0000       212
   I-CARDINAL     0.0017    0.0030    0.0021       331
        B-LOC     0.0000    0.0000    0.0000       179
   B-QUANTITY     0.0000    0.0000    0.0000       105
   I-QUANTITY     0.0000    0.0000    0.0000       206
       I-NORP     0.0000    0.0000    0.0000       160
        I-LOC     0.0000    0.0000    0.0000       180
    B-PRODUCT     0.0000    0.0000    0.0000        76
       I-TIME     0.0000    0.0000    0.0000       255
      B-EVENT     0.0000    0.0000    0.0000        63
      I-EVENT     0.0000    0.0000    0.0000       130
        I-FAC     0.0000    0.0000    0.0000       213
   B-LANGUAGE     0.0000    0.0000    0.0000        22
    I-PRODUCT     0.0000    0.0000    0.0000        69
    I-ORDINAL     0.0000    0.0000    0.0000         4
   I-LANGUAGE     0.0000    0.0000    0.0000         0

     accuracy                         0.6095    152672
    macro avg     0.0261    0.0273    0.0250    152672
 weighted avg     0.7384    0.6095    0.6670    152672

Results saved to results.transformer.txt

--- Starting Evaluation: BERT ---
Accuracy: 0.9780
               precision    recall  f1-score   support

            O     0.9944    0.9909    0.9927    131770
   B-CARDINAL     0.8545    0.8727    0.8635       935
       B-DATE     0.8568    0.9044    0.8800      1601
       I-DATE     0.8686    0.9313    0.8989      2009
     B-PERSON     0.9117    0.9552    0.9329      1988
     I-PERSON     0.9376    0.9370    0.9373      1412
       B-NORP     0.8900    0.9334    0.9112       841
        B-GPE     0.9536    0.9455    0.9496      2240
        I-GPE     0.9095    0.8806    0.8948       628
        B-LAW     0.7353    0.6250    0.6757        40
        I-LAW     0.9565    0.6286    0.7586       105
        B-ORG     0.8610    0.9042    0.8821      1795
        I-ORG     0.8905    0.9327    0.9111      2406
    B-PERCENT     0.9333    0.9253    0.9293       348
    I-PERCENT     0.9490    0.9654    0.9571       520
    B-ORDINAL     0.8238    0.8872    0.8543       195
      B-MONEY     0.8618    0.9361    0.8974       313
      I-MONEY     0.9174    0.9590    0.9377       683
B-WORK_OF_ART     0.7727    0.5120    0.6159       166
I-WORK_OF_ART     0.6802    0.4985    0.5753       337
        B-FAC     0.6960    0.6444    0.6692       135
       B-TIME     0.6798    0.6509    0.6651       212
   I-CARDINAL     0.8448    0.8550    0.8498       331
        B-LOC     0.8218    0.7989    0.8102       179
   B-QUANTITY     0.7615    0.7905    0.7757       105
   I-QUANTITY     0.7605    0.8786    0.8153       206
       I-NORP     0.9592    0.5875    0.7287       160
        I-LOC     0.8197    0.8333    0.8264       180
    B-PRODUCT     0.6197    0.5789    0.5986        76
       I-TIME     0.6645    0.8157    0.7324       255
      B-EVENT     0.5965    0.5397    0.5667        63
      I-EVENT     0.6733    0.7769    0.7214       130
        I-FAC     0.7752    0.7934    0.7842       213
   B-LANGUAGE     0.9000    0.4091    0.5625        22
    I-PRODUCT     0.6761    0.6957    0.6857        69
    I-ORDINAL     0.0000    0.0000    0.0000         4
   I-LANGUAGE     0.0000    0.0000    0.0000         0

     accuracy                         0.9780    152672
    macro avg     0.7786    0.7506    0.7580    152672
 weighted avg     0.9784    0.9780    0.9780    152672

Results saved to results.distilbert.txt
"""