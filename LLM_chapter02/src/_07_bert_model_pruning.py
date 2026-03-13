# 导包
import torch

from config._01_config import Config
from _02_dataloader_utils import build_dataloader
from _03_BertClassifier import MyBertClassifier
from _04_model2dev_utils import model2dev
import torch.nn.utils.prune as prune

# 加载配置文件
conf = Config()


# TODO 1.提前定义一个计算模型稀疏率的函数,方便重复使用
def get_bert_model_sparsity(bert_model):
    """
    :param bert_model: 参数是bert模型
    :return: 返回值是稀疏率
    """
    # 获取当前模型的层数
    layer_num = len(bert_model.bert.encoder.layer)  # 12
    # 提前定义两个参数,zero_params和total_params,初始值0
    zero_params_num = 0
    total_params_num = 0
    # 遍历每一层获取所有的参数
    for i in range(layer_num):
        weight = bert_model.bert.encoder.layer[i].attention.self.query.weight
        zero_params_num += torch.sum(weight == 0).item()
        total_params_num += weight.numel()
    # 遍历结束后意味着所有的0和总参数个数都找到了,直接计算稀疏率
    sparsity = zero_params_num / total_params_num if total_params_num > 0 else 0
    # 返回结果
    return sparsity


# TODO 2.bert模型剪枝
def bert_model_pruning():
    # TODO 0.准备数据
    train_dataloader, dev_dataloader, test_dataloader = build_dataloader()
    # TODO 1.准备bert模型,并加载训练好的参数
    my_bert_model = MyBertClassifier()
    my_bert_model.load_state_dict(torch.load(conf.bert_model_save_path))
    my_bert_model.to(conf.device)
    # TODO 2.剪枝前查看模型的权重分布和稀疏率
    print("剪枝前权重(第1层前5行5列):", my_bert_model.bert.encoder.layer[0].attention.self.query.weight[:5, :5])
    sparsity = get_bert_model_sparsity(my_bert_model)
    print(f"剪枝前的稀疏率:{sparsity}")
    # TODO 3.剪枝前评估模型
    report, f1s, accs, pres, res = model2dev(dev_dataloader, my_bert_model)
    print(f"准确率:{accs},精确率:{pres},召回率:{res},f1分数:{f1s}")
    print('===============================================================================')
    print('bert模型剪枝...')
    # TODO 4.提前确定细节: 0.全局非结构化剪枝 1.数据  2.剪枝方式:L1 3.剪枝比例:30%
    # 获取参数
    all_pruning_params = [(my_bert_model.bert.encoder.layer[i].attention.self.query, 'weight') for i in
                          range(len(my_bert_model.bert.encoder.layer))]
    # 开始剪枝
    prune.global_unstructured(
        parameters=all_pruning_params,
        pruning_method=prune.L1Unstructured,
        amount=0.3
    )
    # 固化剪枝
    for module, params in all_pruning_params:
        prune.remove(module, params)
    print('===============================================================================')
    # TODO 5.剪枝后查看模型的权重分布和稀疏率
    print("剪枝后权重(第1层前5行5列):", my_bert_model.bert.encoder.layer[0].attention.self.query.weight[:5, :5])
    sparsity = get_bert_model_sparsity(my_bert_model)
    print(f"剪枝后的稀疏率:{sparsity}")
    # TODO 6.剪枝后评估模型
    report, f1s, accs, pres, res = model2dev(dev_dataloader, my_bert_model)
    print(f"准确率:{accs},精确率:{pres},召回率:{res},f1分数:{f1s}")
    print('===============================================================================')
    # TODO 7.模型保存
    torch.save(my_bert_model.state_dict(), conf.pruning_bert_model_save_path)


if __name__ == '__main__':
    bert_model_pruning()
