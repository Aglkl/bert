# 1.导包
from flask import Flask, request,jsonify
from _05_bert_predict_fun import predict_fun

# 2.创建对象
app = Flask(__name__)


# 3.对象接收请求,响应结果
@app.route('/', methods=['GET'])
def index():
    return '欢迎来到-bert-分类器'


@app.route('/predict', methods=['POST'])
def predict():
    # todo 接收客户端的json数据
    input = request.get_json()  # {'text': "'词汇阅读是关键 08年考研暑期英语复习全指南'"}
    # todo 调用本地api函数
    result = predict_fun(input)  # {'text':...,'pred_class':'education'}
    # todo 返回结果给客户端
    return jsonify(result)


# 4.运行服务器
if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8987)
