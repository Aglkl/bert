import json

import matplotlib.pyplot as plt
from config._01_config import Config

conf = Config()
import matplotlib

matplotlib.use('TkAgg')
# 解决中文乱码和正负号显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def read_json(file_path):
    """
    读取JSON文件并返回数据
    """
    with open(file_path, mode='r', encoding='utf8') as f:
        json_str = f.read()
        # 把json串变为字典
        metrics_list = json.loads(json_str)
        return metrics_list


def metrics_plot(file_path):
    metrics_list = read_json(file_path)

    # 从列表中的每个字典提取指标
    batch_nums = [item["batch"] for item in metrics_list]  # 使用批次号作为x轴
    accuracy_list = [item["validation_accuracy"] for item in metrics_list]
    precision_list = [item["validation_precision"] for item in metrics_list]
    recall_list = [item["validation_recall"] for item in metrics_list]
    f1score_list = [item["validation_f1"] for item in metrics_list]
    elapsed_times = [item["elapsed_time_seconds"] for item in metrics_list]

    # 准确率
    plt.figure(figsize=(10, 6))
    plt.plot(batch_nums, accuracy_list, marker='o', label='Validation Accuracy')
    plt.title("Validation Accuracy vs Batch Number")
    plt.xlabel("Batch Number")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.legend()
    plt.savefig(conf.accuracy_plot_path)
    plt.show()
    plt.clf()  # 清理图形缓冲区

    # 精确率
    plt.figure(figsize=(10, 6))
    plt.plot(batch_nums, precision_list, marker='s', label='Validation Precision', color='orange')
    plt.title("Validation Precision vs Batch Number")
    plt.xlabel("Batch Number")
    plt.ylabel("Precision")
    plt.grid(True)
    plt.legend()
    plt.savefig(conf.precision_plot_path)
    plt.show()
    plt.clf()  # 清理图形缓冲区

    # 召回率
    plt.figure(figsize=(10, 6))
    plt.plot(batch_nums, recall_list, marker='^', label='Validation Recall', color='green')
    plt.title("Validation Recall vs Batch Number")
    plt.xlabel("Batch Number")
    plt.ylabel("Recall")
    plt.grid(True)
    plt.legend()
    plt.savefig(conf.recall_plot_path)
    plt.show()
    plt.clf()  # 清理图形缓冲区

    # F1分数
    plt.figure(figsize=(10, 6))
    plt.plot(batch_nums, f1score_list, marker='d', label='Validation F1 Score', color='red')
    plt.title("Validation F1 Score vs Batch Number")
    plt.xlabel("Batch Number")
    plt.ylabel("F1 Score")
    plt.grid(True)
    plt.legend()
    plt.savefig(conf.f1score_plot_path)
    plt.show()
    plt.clf()  # 清理图形缓冲区

    # 所有指标综合图
    plt.figure(figsize=(12, 8))
    plt.plot(batch_nums, accuracy_list, marker='o', label='Validation Accuracy', linewidth=2)
    plt.plot(batch_nums, precision_list, marker='s', label='Validation Precision', linewidth=2)
    plt.plot(batch_nums, recall_list, marker='^', label='Validation Recall', linewidth=2)
    plt.plot(batch_nums, f1score_list, marker='d', label='Validation F1 Score', linewidth=2)
    plt.title("Model Performance Metrics Over Time")
    plt.xlabel("Batch Number")
    plt.ylabel("Score")
    plt.ylim([0.7, 1.0])  # 设置y轴范围以便更好地观察变化
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(conf.root_path + r"/src/bert/picture/all_metrics_plot.png")
    plt.show()
    plt.clf()  # 清理图形缓冲区

    # 训练时间趋势图
    plt.figure(figsize=(10, 6))
    plt.plot(batch_nums, elapsed_times, marker='o', label='Elapsed Time', color='purple')
    plt.title("Training Elapsed Time vs Batch Number")
    plt.xlabel("Batch Number")
    plt.ylabel("Elapsed Time (seconds)")
    plt.grid(True)
    plt.legend()
    plt.savefig(conf.root_path + r"/src/bert/picture/training_time_plot.png")
    plt.show()
    plt.clf()  # 清理图形缓冲区


if __name__ == '__main__':
    metrics_plot(conf.json_save_path)