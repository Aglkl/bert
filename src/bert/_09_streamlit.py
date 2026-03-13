# 1.导包
import time

import streamlit as st
import requests

# 2.创建streamlit简单页面
# 2.1 标题
st.title('投满分分类项目')
st.write('这是基于bert模型的简单页面~')
# 2.2 接收客户端的输入文本
text = st.text_input('请输入要查询分类的新闻标题:')
# 3.后台发送请求
# 3.1 准备有效的服务器api接口的路径
url = 'http://127.0.0.1:8987/predict'
# 3.2 如果用户点击按钮,后台就发送请求
if st.button('基于bert模型获取分类结果'):
    start_time = time.time()
    #   访问api接口,发送请求,获取分类结果
    res = requests.post(url, json={'text': text})
    #   返回页面显示
    st.write(f"预测结果:{res.json()['pred_class']}")
    st.write(f"响应时间:{time.time() - start_time}秒")

# 运行streamlit 需要在终端启动 streamlit run D:\Anaconda3\nlp_tmf_project\_02_rf\_07_streamlit搭建客户端_访问api.py
