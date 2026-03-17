import torch, torch.nn as nn
from transformers import BertTokenizer, BertModel
 
EMOTIONS=['joy','sadness','anger','fear','surprise','disgust']
 
class EmotionClassifier(nn.Module):
    def __init__(self, n_classes=6, dropout=0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(768, n_classes)
    def forward(self, ids, mask, token_type_ids):
        _,pooled=self.bert(ids,mask,token_type_ids,return_dict=False)
        return self.classifier(self.drop(pooled))
 
tokenizer=BertTokenizer.from_pretrained('bert-base-uncased')
model=EmotionClassifier()
 
def predict(text):
    enc=tokenizer(text,return_tensors='pt',truncation=True,
                  padding='max_length',max_length=128)
    with torch.no_grad():
        logits=model(enc['input_ids'],enc['attention_mask'],enc['token_type_ids'])
    return EMOTIONS[logits.argmax(-1).item()]
 
texts=["I am so happy today!","This is really disappointing.","I can't believe they did that!"]
for t in texts: print(f'"{t[:30]}" → {predict(t)}')
