# 1.导包
import torch
from config._01_config import Config

# 2.配置对象
conf = Config()


# TODO 3.数据处理
def load_data(file_path):
    """
    :param file_path: train_all_data.txt/dev.txt/test_no_label.txt 的路径
    :return: "中华女子学院：本科层次仅1专业招男生\t3",...->[("中华女子学院：本科层次仅1专业招男生",3),...]
    """
    # 提前创建一个列表,用于存储当前文件中所有的文本标签对
    data_list = []

    # 创建类别到ID的映射字典
    category2id = {}
    for i, line in enumerate(open(conf.class_path, 'r', encoding='utf8')):
        category = line.strip()
        category2id[category] = i

    for line in open(file_path, 'r', encoding='utf8'):
        parts = line.strip().split('\t')
        if len(parts) != 2:
            continue  # 跳过格式不正确的行

        text, label_str = parts
        # 将类别名称转换为ID
        if label_str in category2id:
            label = category2id[label_str]
        else:
            # 如果标签不在预定义的类别中，跳过这一行
            continue

        # print(type(text), type(label))
        # 把切割后的文本和标签封装成元组,在添加到列表中
        data_list.append((text, label))
    # 最后返回结果
    return data_list


# TODO 4.自定义Dataset
class MyDataSet(torch.utils.data.Dataset):
    def __init__(self, data_list):
        self.data_list = data_list

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        line = self.data_list[idx]
        return line  # line的内容是(text,label)


# TODO 5.自定义collate_fn
def collate_fn(batch, device=None):
    """
    :param batch: [(text1,label1),(text2,label2),...,(textn,labeln)]
    :return: 处理完的带有[cls]和[sep]等特殊字符的数据
    """
    # 这两行等同于下面做的拆包动作
    # texts = [line[0] for line in batch]
    # labels = [line[1] for line in batch]
    # 单独获取这一批中的所有text,单独获取这批中所有label
    texts, labels = zip(*batch)
    # 使用tokenizer变成bert格式的带有特殊token的数据
    texts_tokenizer_result = conf.bert_tokenizer.batch_encode_plus(texts, add_special_tokens=True,
                                                                   max_length=conf.max_len,
                                                                   padding='max_length', truncation=True,
                                                                   return_tensors='pt')
    # print(tokenizer_result)  # {input_ids:索引,token_type_ids:全0,attention_mask:掩码矩阵}
    # token_type_ids适用于问答对,单个句子不需要;原生bert是nsp问答对需要,robert直接移除了nsp所以都不需要,albert把nsp修改为sop问答对需要
    # 上面的tokenizer_result返回张量形式,但是label标签需要单独转换为张量
    labels = torch.tensor(labels)

    # 如果指定了设备，则将数据移动到对应设备
    if device is not None:
        texts_tokenizer_result = {k: v.to(device) for k, v in texts_tokenizer_result.items()}
        labels = labels.to(device)

    # 最后返回结果
    return texts_tokenizer_result, labels


# 测试
def test_dataloader():
    data_list = load_data(conf.train_path)
    train_dataset = MyDataSet(data_list)
    train_dataloader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=conf.batch_size,
                                                   collate_fn=lambda x: collate_fn(x, conf.device), shuffle=True)
    for batch in train_dataloader:  # 自动调用collate_fn()
        # 此处的batch就是自动调用collate_fn返回的 (texts_tokenizer_result,labels)
        texts_tokenizer_result, labels = batch
        print(texts_tokenizer_result)
        print(labels)
        break


# TODO 6.构建所有的dataloader
def build_dataloader():
    # 1.构建train_dataloader
    data_list = load_data(conf.train_path)
    train_dataset = MyDataSet(data_list)
    train_dataloader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=conf.batch_size,
                                                   collate_fn=collate_fn, shuffle=True)
    # 2.构建dev_dataloader
    data_list = load_data(conf.dev_path)
    dev_dataset = MyDataSet(data_list)
    dev_dataloader = torch.utils.data.DataLoader(dataset=dev_dataset, batch_size=conf.batch_size,
                                                 collate_fn=collate_fn, shuffle=False)
    # 3.构建test_dataloader
    data_list = load_data(conf.test_path)
    test_dataset = MyDataSet(data_list)
    test_dataloader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=conf.batch_size,
                                                  collate_fn=collate_fn, shuffle=False)
    return train_dataloader, dev_dataloader, test_dataloader


if __name__ == '__main__':
    # test_dataloader()
    # 直接构建所有的dataloader
    train_dataloader, dev_dataloader, test_dataloader = build_dataloader()
    # print("构建完成")
    # print(len(train_dataloader))# 2813
    # print(len(dev_dataloader)) # 157
    # print(len(test_dataloader)) # 157
