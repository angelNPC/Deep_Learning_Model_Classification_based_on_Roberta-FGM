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
            ## 是否自动添加cls等特殊字符
            add_special_tokens = True,
            max_length = self.max_len,
            ## 是否返回token_type_ids
            return_token_type_ids = False,
            ## 是否返回attention_mask
            ## attention_maskhe和input_ids长度相等，用于指示哪些位置是真正的tokens（值为1），哪些位置是填充的（值为0）。这有助于模型在处理变长序列时忽略填充部分。
            return_attention_mask = True,
            ## 给序列补全到一定长度，True or ‘longest’: 是补全到batch中的最长长度，max_length’:补到给定max-length，没给定时补到模型能接受的最长长度。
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
        self.model_name = pretrained_model_path.split('/')[1]
        self.config = AutoConfig.from_pretrained(pretrained_model_path, output_hidden_states=True)
        self.bert = AutoModel.from_pretrained(pretrained_model_path)
        self.fc = nn.Linear(self.bert.config.hidden_size,num_class)
        self._init_weights(self.fc)

    ## 权重标准化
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
    ## processing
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

class FGM(object):
    """
    Fast Gradient Method（FGM）
    """

    def __init__(self, model, epsilon=1., emb_name='word_embedding'):
        self.model = model
        self.epsilon = epsilon
        self.emb_name = emb_name

        self.backup = {}

    def attack(self):
        """对抗，计算embedding层扰动r，并相加"""
        for name, param in self.model.named_parameters():
            if param.requires_grad and self.emb_name in name:  # 找到embedding层参数
                self.backup[name] = param.data.clone()  # 备份参数到backup
                norm = torch.norm(param.grad)  # 计算2范数
                if norm != 0 and not torch.isnan(norm):
                    r_adv = self.epsilon * param.grad / norm  # 计算fgm扰动r
                    param.data.add_(r_adv)  # x + r

    def restore(self):
        """恢复embedding层参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad and self.emb_name in name:
                assert name in self.backup
                param.data = self.backup[name]  # 从backup中还原原始embedding层参数
        self.backup = {}  # 清空backup

def evaluate(model,criterion,val_loader,device):
    model.eval()
    with torch.no_grad():
        step_sum = 0
        val_loss_lst = []
        right_num = 0
        predicted_labels = []
        for step, (inputs, labels) in tqdm((enumerate(val_loader))):
            inputs = collate(inputs)
            for k, v in inputs.items():
                inputs[k] = v.to(device)
            labels = labels.to(device)
            batch_size = labels.size(0)
            outputs = model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'])
            loss = criterion(outputs, labels.squeeze(1).to(device))
            print(type(loss.item()))
            ## 计算当前val_loss
            val_loss_lst.append(loss.item() * batch_size)
            step_sum += batch_size
            val_loss = sum(val_loss_lst) / step_sum
            ## 统计正确个数
            outputs = torch.nn.functional.softmax(outputs, dim=1)
            ## logits = torch.tensor([[2.0, 1.0, 0.1],[0.5, 3.0, 2.5]])
            ## values, indices = torch.max(logits, 1)
            ## Values: tensor([2.0000, 3.0000])  Indices: tensor([0, 1])
            # values每个样本最可能的类别的分数 #indices模型预测的类别索引
            _, y_preds = torch.max(outputs, 1)
            labels = labels.flatten()
            right_num += int(torch.sum(y_preds == labels))
            print({'valid_loss': val_loss})
            predicted_labels.extend(y_preds.cpu().tolist())
            # print("")

    val_acc = right_num / step_sum
    return val_loss,val_acc,predicted_labels

def train(model, epoch_num,train_loader, val_loader,optimizer, criterion, device,early_stop_patience,save_model_path):
    best_val_loss = float('inf')
    patience = 0
    best_f1 = 0.
    fgm = FGM(model, epsilon=1e-6, emb_name='emb')
    for epoch in range(epoch_num):
        model.train()
        step_sum = 0
        train_loss_lst = []
        for step, (inputs, labels) in tqdm((enumerate(train_loader)), desc=f"Train Epoch {epoch + 1}/{epoch_num}"):
            inputs = collate(inputs)
            # print(inputs)
            for k, v in inputs.items():
                inputs[k] = v.to(device)
            ## labels (batch_size,1)
            labels = labels.to(device)
            batch_size = labels.size(0)
            outputs = model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'])
            # print(labels.shape) #batch_size, 1)
            # print(outputs.shape) #(batch_size, 2)
            # print(outputs)
            ## nn.CrossEntropyLoss() 需要两个主要的输入：
            ### 输入（Input）：通常是一个形状为 [batch_size, num_classes] 的张量，其中 batch_size 是批处理中的样本数，num_classes 是类别的总数（包括每个样本的预测概率）。
            #### 这个张量通常是模型最后一层的输出，但在传递给 nn.CrossEntropyLoss() 之前，不需要应用 softmax 函数，因为该函数内部会自动应用。
            ### 目标（Target）：一个形状为 [batch_size] 的张量，包含了每个样本的真实类别索引。这些索引应该是整数，并且它们的值应该在 [0, num_classes-1] 的范围内。
            loss = criterion(outputs, labels.squeeze(1))
            loss.backward()

            # 加入对抗
            # fgm.attack()
            # outputs = model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'])
            # loss = criterion(outputs, labels.squeeze(1))
            # loss.backward()
            # fgm.restore()


            train_loss_lst.append(loss.item() * batch_size)
            step_sum += batch_size
            
            optimizer.step()
            optimizer.zero_grad()
            train_loss = sum(train_loss_lst) / step_sum
            print({'train_loss': train_loss})

        val_loss,val_acc,predicted_labels = evaluate(model, criterion, val_loader, device)

        # 输出每个epoch的训练和验证结果
        print(f'Train Loss: {train_loss:.4f}\n', f'Val Loss: {val_loss:.4f}\n', f'Val Accuracy: {val_acc * 100:.2f}%\n')

        # f1报告
        # report = classification_report(np.array(val_label).squeeze(1).tolist(), predicted_labels, output_dict=True)
        print(classification_report(np.array(val_label).squeeze(1).tolist(), predicted_labels))

        ## 保存模型
        if val_loss < best_val_loss:
            report = classification_report(np.array(val_label).squeeze(1).tolist(), predicted_labels)
            best_val_loss = val_loss
            print(f'current best_val_loss : {best_val_loss}')
            best_val_accuracy = val_acc
            best_epoc = epoch
            patience = 0
            save_model = f'epoch_{best_epoc + 1}_best_val_loss_{best_val_loss:.4f}_'+model.model_name+'_model.bin'
            torch.save(model.state_dict(), os.path.join(save_model_path, save_model))
        else:
            patience += 1
            if patience >= early_stop_patience:
                print('Early stopping triggered. Stopping training.')
                print(f'best_epoch :{best_epoc + 1}')
                print('best_val_loss', best_val_loss)
                print('best_accuracy', best_val_accuracy)
                print(report)
                break



if __name__ == "__main__":
    df = pd.read_excel('../标记数据/2023_12_07_2024_05_09_评论罗伯特_under_500_有评论有效微博互动回复_111_label.xlsx',sheet_name='Label_Data')
    df = df.rename(columns={'stop_label（0为stop，1为continue）': 'stop_label'})
    ## 筛选出label不会空的行
    df = df.dropna(subset=['stop_label'])
    df_x = df[['01_user','02_robot','03_user','01_emoji','02_emoji','03_emoji']]
    df_y = df[['stop_label']]

    ## clean
    df_x = df_x.fillna("")
    df_x = df_x.astype(str)
    for col in df_x.columns:
        ## 繁简转换
        ## print(df_x[col].tolist())
        df_x[col] = df_x[col].apply(t2s_convert)
    # 去掉其中的某些字符
    df_x['03_user'] = df_x['03_user'].str.replace('回复@评论罗伯特:', '', regex=True)

    df_train, df_temp, df_train_label,df_temp_label = train_test_split(df_x, df_y,test_size = 0.2 ,random_state=42, stratify = df_y)
    df_val, df_test, df_val_label,df_test_label = train_test_split(df_temp, df_temp_label,test_size = 0.5 ,random_state=42, stratify = df_temp_label)

    print(df_train_label.value_counts())
    print(df_val_label.value_counts())
    print(df_test_label.value_counts())

    train_text = text_process(df_train)
    # train_text_lenght = [len(i) for i in train_text]
    # print(max(train_text_lenght))
    val_text = text_process(df_val)
    test_text = text_process(df_test)
    train_label = df_train_label.values.tolist()
    val_label = df_val_label.values.tolist()
    test_label = df_test_label.values.tolist()

    df_test.to_excel('test/test_df_data.xlsx',index=False)
    df_test_label.to_excel('test/test_label.xlsx', index=False)

    ### 参数设置
    batch_size = 32
    epoch_num = 50
    max_len = 256
    lr = 1e-5
    patience = 0
    early_stop_patience = 5
    ## save_model_path = 'result/model'
    save_model_path = '../autodl-tmp'
    ## model_path = "model/bert-base-chinese"
    model_path = "model/chinese_roberta_wwm_ext"
    ## model_path = "model/roberta-base-finetuned-jd-binary-chinese"
    num_class = 2

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    ## tokenizer = AutoTokenizer.from_pretrained("model/chinese_roberta_wwm_ext")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = MyModel(model_path,num_class).to(device)
    optimizer = AdamW(model.parameters(), lr=lr)
    weights = torch.tensor([3.5, 1.0], dtype=torch.float).to(device)
    # 带权重的交叉熵
    criterion = nn.CrossEntropyLoss(weight=weights)
    # criterion = nn.CrossEntropyLoss()

    train_dataset = MyDataset(train_text,train_label,tokenizer,max_len)
    train_loader = DataLoader(train_dataset,batch_size,shuffle = True,collate_fn = None)
    val_dataset = MyDataset(val_text, val_label,tokenizer,max_len)
    val_loader = DataLoader(val_dataset, batch_size, shuffle = False, collate_fn = None)
    test_dataset = MyDataset(test_text, test_label,tokenizer,max_len)
    test_loader = DataLoader(test_dataset, batch_size, shuffle = False, collate_fn = None)

    train(model, epoch_num,train_loader,val_loader,optimizer, criterion, device, early_stop_patience, save_model_path)









