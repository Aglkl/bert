# 导包
from config._01_config import Config
import torch
from tqdm import tqdm
import sklearn

# 配置对象
conf = Config()
print(f"当前运行设备:{conf.device}")


#  14251
#  1211
# 定义model2dev函数,用于边训练边评估
def model2dev(dev_dataloader, my_bert_model):
    # TODO 设置模型为评估模式
    my_bert_model.eval()
    # TODO 设置禁用梯度计算: 节省内存资源
    with torch.no_grad():
        # 提前定义初始化日志要用的参数  优化
        dev_preds, dev_labels = [], []
        # TODO 遍历批次
        for i, batch in enumerate(tqdm(dev_dataloader), start=1):
            texts_tokenizer_result, labels = batch
            # ----------4.如果电脑支持GPU,把模型添加到GPU,没有就默认CPU-----------
            # 以下的v依次是: input_ids,token_type_ids,attention_mask
            texts_tokenizer_result = {k: v.to(conf.device) for k, v in texts_tokenizer_result.items()}
            # TODO 核心:前向传播
            logits = my_bert_model(texts_tokenizer_result)
            # TODO 获取预测结果,为了计算四大评估分数
            y_pred_list = torch.argmax(logits, dim=-1)
            # ----------3.如果电脑支持GPU,把模型和数据添加到GPU,结果就在GPU上,但是如果要调用列表转换,需要把结果转到CPU上-----------
            dev_preds.extend(y_pred_list.cpu().tolist())
            dev_labels.extend(labels.tolist())
        # TODO 评估完后,计算四大评估分数
        accs = sklearn.metrics.accuracy_score(dev_labels, dev_preds)
        pres = sklearn.metrics.precision_score(dev_labels, dev_preds, average='macro')
        rec = sklearn.metrics.recall_score(dev_labels, dev_preds, average='macro')
        f1s = sklearn.metrics.f1_score(dev_labels, dev_preds, average='macro')
        # 返回结果
        return accs, pres, rec, f1s
