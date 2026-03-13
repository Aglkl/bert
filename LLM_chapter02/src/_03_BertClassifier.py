# 导包

from config._01_config import Config
import torch
from _02_dataloader_utils import build_dataloader

# 加载配置对象
conf = Config()


# 自定义分类模型:预训练+微调
class MyBertClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # 将预训练模型复制到实例变量，确保整个模型在同一个设备上
        self.bert = conf.bert_model  # BERT模型已在config中移动到设备上
        # 自己只需要加一个线性层: 将预训练结果768维转换为10维度
        self.linear = torch.nn.Linear(conf.bert_config.hidden_size, conf.class_num)
        # 确保线性层也在相同的设备上
        self.linear = self.linear.to(conf.device)

    def forward(self, texts_tokenizer_result):
        # print(texts_tokenizer_result)  # {input_ids:索引,token_type_ids:全0,attention_mask:掩码}
        # 1.预训练模型先干活
        outputs = self.bert(**texts_tokenizer_result)  # 使用实例变量而非配置变量
        # 结果:last_hidden_state[:,0]或者pooler_output
        # 2.让自定义的线性层转换
        # TODO 规范名称-> 分数:logits  概率:probs  结果: pred
        logits = self.linear(outputs.pooler_output)
        # 3.返回结果
        return logits


if __name__ == '__main__':
    # TODO 准备数据
    train_dataloder, dev_dataloder, test_dataloder = build_dataloader()
    # TODO 准备模型
    my_bert_model = MyBertClassifier()
    # 将模型移动到GPU
    my_bert_model = my_bert_model.to(conf.device)
    # 遍历数据
    for batch in test_dataloder:  # 自动调用collate_fn()
        # 此处的batch就是自动调用collate_fn返回的 (texts_tokenizer_result,labels)
        texts_tokenizer_result, labels = batch
        # 将数据移动到GPU
        if isinstance(texts_tokenizer_result, dict):
            texts_tokenizer_result = {k: v.to(conf.device) for k, v in texts_tokenizer_result.items()}
        labels = labels.to(conf.device)
        # TODO 前向传播
        # 分数:logits
        logits = my_bert_model(texts_tokenizer_result)
        print(logits)
        # 概率:probs
        probs = torch.softmax(logits,dim=-1)
        print(probs)
        # 结果: pred
        pred = torch.argmax(logits,dim=-1)
        print(pred)
        break
