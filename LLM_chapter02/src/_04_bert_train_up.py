# 导包
from datetime import datetime
import json
import time

from config._01_config import Config
from _02_dataloader_utils import build_dataloader
from _03_BertClassifier import MyBertClassifier
from _04_model2dev_utils import model2dev
import torch
from tqdm import tqdm
import sklearn
import os

# TODO 斌子法则
# TODO 1个配置文件
conf = Config()
print(f"当前运行设备:{conf.device}")

# 创建日志目录和记录函数
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)


def save_training_log(epoch, batch, train_metrics, val_metrics, elapsed_time):
    """保存训练日志"""
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "epoch": epoch,
        "batch": batch,
        "training_loss": train_metrics.get('loss', None),
        "training_accuracy": train_metrics.get('accuracy', None),
        "training_f1": train_metrics.get('f1', None),
        "validation_accuracy": val_metrics.get('accuracy', None),
        "validation_f1": val_metrics.get('f1', None),
        "validation_precision": val_metrics.get('precision', None),
        "validation_recall": val_metrics.get('recall', None),
        "elapsed_time_seconds": elapsed_time
    }

    log_file_path = os.path.join(log_dir, "training_logs.json")

    # 读取现有日志或创建新日志
    if os.path.exists(log_file_path):
        with open(log_file_path, 'r', encoding='utf-8') as f:
            logs = json.load(f)
    else:
        logs = []

    logs.append(log_entry)

    # 写入日志文件
    with open(log_file_path, 'w', encoding='utf-8') as f:
        json.dump(logs, f, ensure_ascii=False, indent=2)


# 定义模型训练的函数
def model2train():
    # TODO 4个准备
    #  4.1 准备数据
    train_dataloader, dev_dataloader, test_dataloader = build_dataloader()  # 添加括号调用函数
    #   4.2 准备模型
    my_bert_model = MyBertClassifier()
    # ----------1.如果电脑支持GPU,把模型添加到GPU,没有就默认CPU-----------
    my_bert_model = my_bert_model.to(conf.device)  # 确保整个模型都在正确设备上
    my_bert_model.train()  # 优化
    #   4.3 准备损失函数
    loss_fn = torch.nn.CrossEntropyLoss()
    loss_fn = loss_fn.to(conf.device)  # 将损失函数移动到设备
    #   4.4 准备优化器
    optimizer = torch.optim.AdamW(my_bert_model.parameters(), lr=conf.lr, betas=(0.9, 0.999))
    # TODO 2个遍历
    # 提前初始化参数,用于存储最优分数  #优化
    best_f1 = 0.0
    start_time = time.time()
    #   2.1 遍历轮次
    for epoch in range(1, conf.epochs + 1):
        # 提前定义初始化日志要用的参数  优化
        total_loss, train_preds, train_labels, batch_cnt = 0.0, [], [], 0
        #   2.2 遍历批次
        for i, batch in tqdm(enumerate(train_dataloader, start=1)):
            texts_tokenizer_result, labels = batch
            # ----------2.如果电脑支持GPU,把模型添加到GPU,没有就默认CPU-----------
            # 以下的v依次是: input_ids,token_type_ids,attention_mask
            texts_tokenizer_result = {k: v.to(conf.device) for k, v in texts_tokenizer_result.items()}
            labels = labels.to(conf.device)
            # TODO 5个核心
            #   5.1 前向传播
            logits = my_bert_model(texts_tokenizer_result)
            #   5.2 计算损失
            loss = loss_fn(logits, labels)
            #   5.3 梯度清零
            optimizer.zero_grad()
            #   5.4 反向传播
            loss.backward()
            #   5.5 参数更新
            optimizer.step()
            # TODO 1个日志(可选)
            # 类加批次
            batch_cnt += 1
            # 累加损失
            total_loss += loss.item()
            # 获取这一批的预测结果
            y_pred_list = torch.argmax(logits, dim=-1)
            # ----------3.如果电脑支持GPU,把模型和数据添加到GPU,结果就在GPU上,但是如果要调用列表转换,需要把结果转到CPU上-----------
            # 把每个样本预测结果放到train_preds
            train_preds.extend(y_pred_list.cpu().tolist())  # 移回CPU用于指标计算
            train_labels.extend(labels.cpu().tolist())  # 移回CPU用于指标计算
            # 每10个批次，计算训练集指标
            if i % 10 == 0 or i == len(train_dataloader):
                # 计算准确率和f1值
                if len(train_labels) > 0:  # 避免空列表导致错误
                    acc = sklearn.metrics.accuracy_score(train_labels, train_preds)
                    f1 = sklearn.metrics.f1_score(train_labels, train_preds, average='macro')
                    # 获取，并计算平均损失
                    avg_loss = total_loss / batch_cnt
                    # 打印训练信息
                    print(f"\n训练轮次: {epoch}, 批次: {i}, 损失: {avg_loss:.4f}, 准确率:{acc:.4f}, f1分数:{f1:.4f}")
                # 清空累计损失和预测和真实标签
                batch_cnt = 0
                total_loss = 0.0
                train_preds, train_labels = [], []

            # 每100个批次，计算验证集指标，打印，保存模型
            if i % 100 == 0 or i == len(train_dataloader):
                # 记录训练指标
                train_metrics = {}
                if len(train_labels) > 0:
                    train_acc = sklearn.metrics.accuracy_score(train_labels, train_preds)
                    train_f1 = sklearn.metrics.f1_score(train_labels, train_preds, average='macro')
                    avg_loss = total_loss / batch_cnt if batch_cnt > 0 else 0
                    train_metrics = {
                        'loss': avg_loss,
                        'accuracy': train_acc,
                        'f1': train_f1
                    }

                print(f"准备计算验证集指标 - 轮次: {epoch}, 批次: {i}")

                # 计算验证集指标
                my_bert_model.eval()
                with torch.no_grad():  # 在验证时不计算梯度
                    accuracy, precision, recall, f1score = model2dev(dev_dataloader, my_bert_model)  # 注意参数顺序
                print(f"验证集 - 轮次: {epoch}, 批次: {i} | 准确率:{accuracy:.4f}, F1分数:{f1score:.4f}")
                # 将模型设置为训练模式
                my_bert_model.train()
                # 如果验证F1分数优于历史最佳，保存模型
                if f1score > best_f1:
                    # 更新历史最佳F1分数
                    best_f1 = f1score
                    # TODO 1个保存
                    torch.save(my_bert_model.state_dict(), conf.bert_model_save_path)
                    print("保存模型, f1score:", best_f1)  # 94.8%
                # 记录经过的时间
                current_elapsed_time = time.time() - start_time

                # 保存日志
                val_metrics = {
                    'accuracy': accuracy,
                    'f1': f1score,
                    'precision': precision,
                    'recall': recall
                }
                save_training_log(epoch, i, train_metrics, val_metrics, current_elapsed_time)


if __name__ == '__main__':
    # 模型训练
    model2train()
