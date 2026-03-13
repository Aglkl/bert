import os

import torch
import transformers


class Config():
    def __init__(self):
        self.root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.train_path = self.root_path + r"/data/train.txt"
        self.test_path = self.root_path + r"/data/test.txt"
        self.stop_words_path = self.root_path + r"/data/stopwords.txt"
        self.dev_path = self.root_path + r"/data/dev.txt"
        self.class_path = self.root_path + r"/data/category2id_dict.txt"
        # id2class
        self.id2class = {i: line.strip() for i, line in enumerate(open(self.class_path, 'r', encoding='utf8'))}
        #  bert模型相关路径、参数
        self.bert_base_chinese_path = self.root_path + r"/src/bert/bert_base_chinese"
        self.bert_model_save_path = self.root_path + r"/model/bert/bert_classifier_model.pt"
        bert_source = self.bert_base_chinese_path
        if not os.path.exists(os.path.join(self.bert_base_chinese_path, "model.safetensors")):
            bert_source = "bert-base-chinese"
        self.bert_config = transformers.BertConfig.from_pretrained(bert_source)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 提前获取预训练模型和tokenizer
        self.bert_model = transformers.BertModel.from_pretrained(bert_source)
        self.bert_model = self.bert_model.to(self.device)  # 将BERT模型移动到指定设备
        self.bert_tokenizer = transformers.BertTokenizer.from_pretrained(bert_source)
        # 超参数
        self.epochs = 2
        self.batch_size = 64
        self.lr = 0.00001 # 原本5e-5
        self.max_len = 25
        # 类别
        self.class_num = len(self.id2class)  # 多少分类就是多少

        # json路径
        self.json_save_path = self.root_path + r"/src/bert/logs/training_logs.json"
        # 绘图保存路径
        self.loss_plot_path = self.root_path + r"/src/bert/picture/loss_plot.png"
        self.accuracy_plot_path = self.root_path + r"/src/bert/picture/accuracy_plot.png"
        self.precision_plot_path = self.root_path + r"/src/bert/picture/precision_plot.png"
        self.recall_plot_path = self.root_path + r"/src/bert/picture/recall_plot.png"
        self.f1score_plot_path = self.root_path + r"/src/bert/picture/f1score_plot.png"
        # 模型剪枝
        self.pruning_bert_model_save_path = self.root_path + r"/src/bert/save_model/pruning_bert_classifier_model.pt"


if __name__ == '__main__':
    # 打印长度标签长度
    # print(len(Config().class_num))
    pass
