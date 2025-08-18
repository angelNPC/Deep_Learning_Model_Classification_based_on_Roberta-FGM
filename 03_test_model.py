import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, AutoConfig
from torch.utils.data import Dataset,DataLoader
from torch.optim import  AdamW
import os
from tqdm import tqdm
from sklearn.metrics import classification_report
from opencc import OpenCC

class MyDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        text = self.texts[index]
        label = torch.LongTensor(self.labels[index])
        ## 正常情况下返回一个dict，里面有'input_ids','token_type_ids','attention_mask'
        ### 这里只返回input_ids和attention_mask
        encoding = self.tokenizer.encode_plus(
            text,
            ## 不添加自动添加cls等特殊字符
            add_special_tokens = False,
            max_length = self.max_len,
            ## 是否返回token_type_ids
            return_token_type_ids = False,
            ## 是否返回attention_mask
            ## attention_maskhe和input_ids长度相等，用于指示哪些位置是真正的tokens（值为1），哪些位置是填充的（值为0）。这有助于模型在处理变长序列时忽略填充部分。
            return_attention_mask=True,
            ## 给序列补全到一定长度，True or ‘longest’: 是补全到batch中的最长长度，max_length’:补到给定max-length或没给定时，补到模型能接受的最长长度。
            padding = 'max_length',
            ## 截断操作，true or ‘longest_first’：给定max_length时，按照max_length截断，没给定max_lehgth时，达到模型接受的最长长度后截断
            truncation=True,
            ## 返回数据的类型，可选’tf’，‘pt’， ‘np’ ，分别表示tf.constant, torch.Tensor或np.ndarray类型
            ## 返回类型是torch.Tensor类型
            return_tensors='pt',
        )
        encoding['input_ids'] = encoding['input_ids'].flatten()
        encoding['attention_mask'] = encoding['attention_mask'].flatten()
        return encoding,label

class MyModel(nn.Module):
    def __init__(self,pretrained_model_path,num_class):
        super().__init__()
        self.config = AutoConfig.from_pretrained(pretrained_model_path, output_hidden_states=True)
        self.bert = AutoModel.from_pretrained(pretrained_model_path)
        self.fc = nn.Linear(self.bert.config.hidden_size,num_class)
        self._init_weights(self.fc)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self,input_ids,attention_mask):
        output = self.bert(input_ids=input_ids,attention_mask=attention_mask)
        output = self.fc(output.pooler_output)
        return output

def t2s_convert(x):
    cc = OpenCC('t2s')
    return cc.convert(x)

def text_process(df_x):
    df_x = df_x.fillna("")
    df_x = df_x.astype(str)
    for col in df_x.columns:
        ## 繁简转换
        ## print(df_x[col].tolist())
        df_x[col] = df_x[col].apply(t2s_convert)
    # 去掉其中的某些字符
    df_x['03_user'] = df_x['03_user'].str.replace('回复@评论罗伯特:', '', regex=True)

    # 拼接文本和表情
    df_x['01_user_text'] = df_x['01_user'] + df_x['01_emoji']
    df_x['02_robot_text'] = df_x['02_robot'] + df_x['02_emoji']
    df_x['03_user_text'] = df_x['03_user'] + df_x['03_emoji']

    # 文本长度
    df_x['01_user_text_length'] = df_x['01_user_text'].str.len()
    df_x['02_robot_text_length'] = df_x['02_robot_text'].str.len()
    df_x['03_user_text_length'] = df_x['03_user_text'].str.len()


    q1 = int(df_x['01_user_text_length'].describe()['75%'])
    q2 = int(df_x['02_robot_text_length'].describe()['75%'])
    q3 = int(df_x['03_user_text_length'].describe()['75%'])

    # 剪切过长的文本
    # df_x['01_user_cut'] = df_x['01_user_text'].apply(lambda x: x[:100]+x[-100:] if len(x) >= 200 else x[:])
    # df_x['02_robot_cut'] = df_x['02_robot_text'].apply(lambda x: x[:50]+x[-50:] if len(x) >= 50 else x[:])
    # df_x['03_user_cut'] = df_x['02_robot_text'].apply(lambda x: x[:50]+x[-50:] if len(x) >= 50 else x[:])
    df_x['01_user_cut'] = df_x['01_user_text'].apply(lambda x: x[:int(q1/2)]+x[-(int(q1/2)):] if len(x) >= q1 else x)
    # df_x['02_robot_cut'] = df_x['02_robot_text'].apply(lambda x: x[:int(q2/2)]+x[-(int(q2/2)):] if len(x) >= q2 else x)
    # df_x['03_user_cut'] = df_x['02_robot_text'].apply(lambda x: x[:int(q3/2)]+x[-(int(q3/2)):] if len(x) >= q3 else x)
    df_x['02_robot_cut'] = df_x['02_robot']
    df_x['03_user_cut'] = df_x['03_user']
    text = 'U'+ df_x['01_user_cut'] +' R:'+ df_x['02_robot_cut'] +' U:'+ df_x['03_user_cut']
    text = [s for s in text.tolist()]
    return text

## 按照每批的最大长度进行填充
def collate(inputs):
    mask_len = int(inputs["attention_mask"].sum(axis=1).max())
    for k, v in inputs.items():
        inputs[k] = inputs[k][:, :mask_len]
    return inputs

def evaluate(model,test_loader,device):
    model.eval()
    with torch.no_grad():
        step_sum = 0
        val_loss_lst = []
        right_num = 0
        predicted_labels = []
        for step, (inputs, labels) in tqdm((enumerate(test_loader))):
            inputs = collate(inputs)
            for k, v in inputs.items():
                inputs[k] = v.to(device)
            labels = labels.to(device)
            batch_size = labels.size(0)
            outputs = model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'])
            # loss = criterion(outputs, labels.squeeze(1).to(device))
            # print(type(loss.item()))
            ## 计算当前val_loss
            # val_loss_lst.append(loss.item() * batch_size)
            step_sum += batch_size
            # val_loss = sum(val_loss_lst) / step_sum
            ## 统计正确个数
            outputs = torch.nn.functional.softmax(outputs, dim=1)
            ## logits = torch.tensor([[2.0, 1.0, 0.1],[0.5, 3.0, 2.5]])
            ## values, indices = torch.max(logits, 1)
            ## Values: tensor([2.0000, 3.0000])  Indices: tensor([0, 1])
            # values每个样本最可能的类别的分数 #indices模型预测的类别索引
            _, y_preds = torch.max(outputs, 1)
            labels = labels.flatten()
            right_num += int(torch.sum(y_preds == labels))
            # print({'valid_loss': val_loss})
            predicted_labels.extend(y_preds.cpu().tolist())
            # print("")

    val_acc = right_num / step_sum
    # return val_loss,val_acc,predicted_labels
    return val_acc,predicted_labels

df_x = pd.read_excel('test/test_df_data.xlsx')
df_y = pd.read_excel('test/test_label.xlsx')

test_text = text_process(df_x)
test_label = df_y.values.tolist()
print("")

### 参数设置
batch_size = 32
epoch_num = 25
max_len = 256
lr = 1e-5
best_val_loss = float('inf')
patience = 0
early_stop_patience = 5
# model_path = "model/bert-base-chinese" 
model_path = "model/chinese_roberta_wwm_ext"

## 0.59
## dict_path = "result/model/aaa/epoch_2_best_val_loss_0.3618_bert-base-chinese_model.bin"
## dict_path = 'result/model/aaa/epoch_3_best_val_loss_0.2694_bert-base-chinese_model.bin'

## 1:1
## dict_path = 'result/model/epoch_2_best_val_loss_0.2949_chinese_roberta_wwm_ext_model.bin'

## 1:1
## dict_path = 'result/model/epoch_4_best_val_loss_0.3262_bert-base-chinese_model.bin'
## dict_path = 'result/model/epoch_2_best_val_loss_0.2739_bert-base-chinese_model.bin'
## dict_path = 'result/model/epoch_3_best_val_loss_0.2659_bert-base-chinese_model.bin'

## 1.5:1
## dict_path = 'result/model/epoch_3_best_val_loss_0.2173_bert-base-chinese_model.bin'
## 2:1 
# dict_path = 'result/model/epoch_2_best_val_loss_0.3250_bert-base-chinese_model.bin'
## 1:1
## dict_path = 'result/model/epoch_2_best_val_loss_0.3062_bert-base-chinese_model.bin'

## 4:1
## dict_path = 'result/model/epoch_2_best_val_loss_0.3400_bert-base-chinese_model.bin'
## 3:1
## dict_path = 'result/model/epoch_2_best_val_loss_0.3429_bert-base-chinese_model.bin'
## 3.5:1
## dict_path = 'result/model/epoch_2_best_val_loss_0.3523_bert-base-chinese_model.bin'
## 3.75:1
## dict_path = 'result/model/epoch_2_best_val_loss_0.3876_bert-base-chinese_model.bin'
## 2:1
## dict_path = 'result/model/epoch_2_best_val_loss_0.3205_bert-base-chinese_model.bin'
## 5:1
## dict_path = 'result/model/epoch_2_best_val_loss_0.3620_bert-base-chinese_model.bin'
## 4.5:1
## dict_path = 'result/model/epoch_2_best_val_loss_0.3796_bert-base-chinese_model.bin'


## 1:1
## dict_path = 'result/model/epoch_2_best_val_loss_0.2739_chinese_roberta_wwm_ext_model.bin'
## 1.5:1
#dict_path = 'result/model/epoch_2_best_val_loss_0.3045_chinese_roberta_wwm_ext_model.bin'
## 2:1
## dict_path = 'result/model/epoch_2_best_val_loss_0.3164_chinese_roberta_wwm_ext_model.bin'
## 2.5:1
## dict_path = 'result/model/epoch_2_best_val_loss_0.3182_chinese_roberta_wwm_ext_model.bin'
## 3:1
## dict_path = 'result/model/epoch_2_best_val_loss_0.3474_chinese_roberta_wwm_ext_model.bin'
## 3.5:1 
## dict_path = '../autodl-tmp/epoch_3_best_val_loss_0.3559_chinese_roberta_wwm_ext_model.bin'
## 4:1
## dict_path = 'result/model/epoch_2_best_val_loss_0.3650_chinese_roberta_wwm_ext_model.bin'
## 4.5:1
## dict_path = 'result/model/epoch_2_best_val_loss_0.3541_chinese_roberta_wwm_ext_model.bin'
## 5:1 
## dict_path = 'result/model/epoch_3_best_val_loss_0.3745_chinese_roberta_wwm_ext_model.bin'

## 1:1 对抗
## dict_path = '../autodl-tmp/epoch_2_best_val_loss_0.2557_chinese_roberta_wwm_ext_model.bin'
## 1.5:1 对抗
## dict_path = '../autodl-tmp/epoch_2_best_val_loss_0.3037_chinese_roberta_wwm_ext_model.bin'
## 2:1 对抗
## dict_path = 'result/model/epoch_2_best_val_loss_0.2951_chinese_roberta_wwm_ext_model.bin'
## 2.5:1 对抗
## dict_path = 'result/model/epoch_2_best_val_loss_0.3371_chinese_roberta_wwm_ext_model.bin'
## 3:1 对抗
## dict_path = 'result/model/epoch_2_best_val_loss_0.3432_chinese_roberta_wwm_ext_model.bin'
## 3.5:1 对抗
## dict_path = '../autodl-tmp/epoch_2_best_val_loss_0.3491_chinese_roberta_wwm_ext_model.bin'
## 4:1 对抗
## dict_path = 'result/model/epoch_3_best_val_loss_0.3550_chinese_roberta_wwm_ext_model.bin'
## dict_path = 'result/model/epoch_2_best_val_loss_0.3346_chinese_roberta_wwm_ext_model.bin'
## 4.5 对抗
## dict_path = '../autodl-tmp/epoch_2_best_val_loss_0.3570_chinese_roberta_wwm_ext_model.bin'
## 5:1 对抗
## dict_path = 'result/model/epoch_2_best_val_loss_0.3265_chinese_roberta_wwm_ext_model.bin'


tokenizer = AutoTokenizer.from_pretrained(model_path)
device = "cuda" if torch.cuda.is_available() else "cpu"
num_class = 2
model = MyModel(model_path,num_class).to(device)
model.load_state_dict(torch.load(dict_path))

test_dataset = MyDataset(test_text, test_label,tokenizer,max_len)
test_loader = DataLoader(test_dataset, batch_size, shuffle = False, collate_fn = None)

test_acc,predicted_labels = evaluate(model,test_loader,device)
# f1报告
print(test_acc)
report = classification_report(np.array(test_label).squeeze(1).tolist(), predicted_labels)
print(report)







