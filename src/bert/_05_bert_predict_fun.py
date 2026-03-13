# 导包
import os

import torch
from config._01_config import Config

from _03_BertClassifier import MyBertClassifier

# 加载配置
config = Config()

if not os.path.exists(config.bert_model_save_path):
    raise FileNotFoundError(
        "未找到微调后的分类模型文件 model/bert/bert_classifier_model.pt，请先运行训练脚本 _04_bert_train_up.py。"
    )

# 加载模型
my_bert_model = MyBertClassifier()
my_bert_model = my_bert_model.to(config.device)
my_bert_model.load_state_dict(torch.load(config.bert_model_save_path, map_location=config.device, weights_only=True))
my_bert_model.eval()
print("加载模型成功")


def predict_fun(input):
    text = input["text"]
    #  tokenizer生成bert需要的格式
    text_tokenizer_result = config.bert_tokenizer.encode_plus(text, max_length=config.max_len, padding="max_length",
                                                              truncation=True, return_tensors="pt")
    # 把所有数据添加到指定设备上
    text_tokenizer_result = {k: v.to(config.device) for k, v in text_tokenizer_result.items()}
    # 预测结果
    with torch.no_grad():
        # 前向传播，获取结果
        logits = my_bert_model(text_tokenizer_result)
        # 获取预测结果
        pred_index = torch.argmax(logits, dim=-1).item()
        # 将预测索引移回CPU并转换为整数
        # 因为上面加载模型的时候设置了map_location=config.device，所以这里不用再转到cpu上运行
        # pred_index_cpu = pred_index.cpu()  # 从GPU移到CPU并转换为Python标量
        # 获取对应标签
        pred_class = config.id2class[pred_index]
        # 返回结果
        input["pred_class"] = pred_class
        return input


if __name__ == '__main__':
    text = "国家明确表明，个体户不参与到税收中 "
    input = {"text": text}
    result = predict_fun(input)
    print(result)
