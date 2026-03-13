# bert_project

一个基于 `bert-base-chinese` 的中文新闻标题分类项目，覆盖训练、验证、推理、可视化、模型剪枝，以及简单的 `Flask API + Streamlit` 演示页面。

当前仓库主要包含两套内容：

- `src/bert/`：主训练与推理代码，面向本项目实际运行
- `LLM_chapter02/`：一套章节化整理后的训练脚本与样例数据

## 项目能力

- 基于 `bert-base-chinese` 做中文短文本分类
- 支持训练集、验证集、测试集划分
- 支持模型评估指标输出
- 支持训练日志与指标图表生成
- 支持 `Flask` 推理接口
- 支持 `Streamlit` 简易前端页面
- 支持模型剪枝实验

## 数据类别

当前 `data/category2id_dict.txt` 中包含以下新闻类别：

- 科技
- 体育
- 时政
- 股票
- 娱乐
- 教育
- 家居
- 财经
- 房产
- 社会
- 游戏
- 彩票
- 星座
- 时尚

## 目录结构

```text
bert_project
├── config/                         # 主配置
├── data/                           # 训练/验证/测试数据
├── model/bert/                     # 训练后的分类模型
├── src/bert/                       # 主训练、推理、可视化与服务代码
│   ├── _02_dataloader_utils.py
│   ├── _03_BertClassifier.py
│   ├── _04_bert_train_up.py
│   ├── _05_bert_predict_fun.py
│   ├── _06_data_visualization.py
│   ├── _07_bert_model_pruning.py
│   ├── _08_flask_.py
│   ├── _09_streamlit.py
│   ├── _10_run_.py
│   └── bert_base_chinese/          # 预训练 BERT 权重
├── LLM_chapter02/                  # 章节化脚本与样例数据
├── test/                           # 测试脚本
└── utils/                          # 辅助工具
```

## 核心文件说明

- `config/_01_config.py`
  负责路径、类别映射、BERT 权重、超参数、日志输出路径等统一配置

- `src/bert/_03_BertClassifier.py`
  自定义分类模型，结构为 `BERT + Linear`

- `src/bert/_04_bert_train_up.py`
  训练主程序，包含训练循环、验证集评估、最佳模型保存、日志记录

- `src/bert/_05_bert_predict_fun.py`
  单条文本预测函数，供接口服务直接调用

- `src/bert/_08_flask_.py`
  提供 `/predict` 推理接口，默认端口 `8987`

- `src/bert/_09_streamlit.py`
  调用 Flask 接口的简易可视化页面

- `src/bert/_07_bert_model_pruning.py`
  模型剪枝实验脚本

## 环境要求

推荐环境：

- Python 3.10+
- PyTorch
- transformers
- scikit-learn
- tqdm
- Flask
- Streamlit
- requests
- matplotlib
- pandas

可参考安装：

```powershell
pip install torch transformers scikit-learn tqdm flask streamlit requests matplotlib pandas
```

如果你要运行可视化脚本或数据分析脚本，可能还需要额外安装 `seaborn`、`numpy` 等基础依赖。

## 模型文件说明

为了保证公开仓库克隆和上传稳定，当前 GitHub 仓库**不直接附带**以下超大模型文件：

- `model/bert/bert_classifier_model.pt`：微调后的分类模型
- `src/bert/bert_base_chinese/model.safetensors`：本地预训练 BERT 权重

当前仓库的行为如下：

- 如果本地 `bert_base_chinese/model.safetensors` 不存在，代码会自动回退到 HuggingFace 的 `bert-base-chinese`
- 如果微调后的 `bert_classifier_model.pt` 不存在，预测脚本会明确提示“请先训练模型”

因此：

- 想直接推理：请先准备 `model/bert/bert_classifier_model.pt`
- 想从零开始训练：直接运行训练脚本即可，预训练权重可由 `transformers` 自动下载

## 运行方式

### 1. 训练模型

在项目根目录执行：

```powershell
python .\src\bert\_04_bert_train_up.py
```

训练完成后，模型会保存到：

```text
model/bert/bert_classifier_model.pt
```

## 2. 单条预测

```powershell
python .\src\bert\_05_bert_predict_fun.py
```

也可以在代码中这样调用：

```python
from _05_bert_predict_fun import predict_fun

result = predict_fun({"text": "国家明确表明，个体户不参与到税收中"})
print(result)
```

## 3. 启动 Flask 推理接口

```powershell
python .\src\bert\_08_flask_.py
```

默认地址：

- `GET http://127.0.0.1:8987/`
- `POST http://127.0.0.1:8987/predict`

请求示例：

```json
{
  "text": "词汇阅读是关键 08年考研暑期英语复习全指南"
}
```

返回示例：

```json
{
  "text": "词汇阅读是关键 08年考研暑期英语复习全指南",
  "pred_class": "教育"
}
```

## 4. 启动 Streamlit 页面

先启动 Flask 接口，再执行：

```powershell
streamlit run .\src\bert\_09_streamlit.py
```

或者直接运行：

```powershell
python .\src\bert\_10_run_.py
```

## 5. 模型剪枝

```powershell
python .\src\bert\_07_bert_model_pruning.py
```

## 6. 训练日志与可视化

训练日志默认写入：

```text
src/bert/logs/training_logs.json
```

图表输出目录：

```text
src/bert/picture/
```

如需重新生成图表，可运行：

```powershell
python .\src\bert\_06_data_visualization.py
```

## 配置说明

项目原先将根路径写死为 Windows 本地绝对路径。当前仓库已经修正为**动态计算项目根目录**，因此在其他机器克隆后也可以直接运行，不再依赖固定磁盘路径。

主配置文件：

- `config/_01_config.py`
- `LLM_chapter02/src/_01_config.py`

配置中包含：

- 数据路径
- 类别映射路径
- 预训练模型路径
- 分类模型保存路径
- 训练轮次
- batch size
- 学习率
- 最大文本长度

## 当前仓库状态说明

这个仓库当前不仅保留了原始分支内容，还包含后续新增的：

- `LLM_chapter02` 章节化代码和数据
- Flask 推理接口
- Streamlit 页面
- 训练好的分类模型
- 本地 `bert-base-chinese` 权重

因此仓库更接近一个“可直接运行的实验项目”，而不是最小化代码模板。

## 常见问题

### 1. 克隆后模型加载失败

优先检查：

- 是否已经先执行训练脚本生成 `model/bert/bert_classifier_model.pt`
- 当前网络是否允许 `transformers` 自动下载 `bert-base-chinese`
- 若你选择手动放置本地预训练权重，`src/bert/bert_base_chinese/` 目录是否完整

### 2. 运行时报找不到路径

当前版本已经移除了硬编码根路径。如果仍有路径问题，请确认：

- 当前工作目录就是仓库根目录
- Python 解释器能正确解析项目相对路径

### 3. Streamlit 页面无结果

请先确保 Flask 服务已经启动，并且 `src/bert/_09_streamlit.py` 中访问的接口地址可达：

```text
http://127.0.0.1:8987/predict
```

## 后续可改进方向

- 补一份完整的 `requirements.txt`
- 增加训练参数命令行化支持
- 将 Flask 推理改造成更规范的 API 服务
- 为模型训练与推理增加自动化测试
- 增加 Docker 部署方式
