"""
新闻分类数据可视化模块
用于分析训练数据分布、标签统计等，并生成可视化图表
"""

import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
import os
from config._01_config import Config
from _02_dataloader_utils import load_data
import jieba
from wordcloud import WordCloud

# 设置中文字体并关闭交互模式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.ioff()  # 关闭交互模式以提高性能并确保图像保存

class NewsDataVisualizer:
    def __init__(self):
        self.conf = Config()
        self.picture_dir = "picture"
        if not os.path.exists(self.picture_dir):
            os.makedirs(self.picture_dir)
        
        # 加载类别信息
        self.category2id = {}
        with open(self.conf.class_path, 'r', encoding='utf8') as f:
            for i, line in enumerate(f):
                category = line.strip()
                self.category2id[category] = i
        self.id2category = {v: k for k, v in self.category2id.items()}
    
    def analyze_data_distribution(self, data_path):
        """分析数据分布"""
        print(f"正在分析数据: {data_path}")
        data_list = load_data(data_path)
        
        # 统计各类别的数量
        labels = [item[1] for item in data_list]
        label_counts = Counter(labels)
        
        # 将标签ID转换为类别名称
        category_names = []
        category_counts = []
        for i in range(len(self.id2category)):
            if i in label_counts:
                category_names.append(self.id2category[i])
                category_counts.append(label_counts[i])
        
        return category_names, category_counts
    
    def plot_category_distribution(self, data_path, title_suffix=""):
        """绘制类别分布图"""
        category_names, category_counts = self.analyze_data_distribution(data_path)
        
        plt.figure(figsize=(12, 6))
        bars = plt.bar(category_names, category_counts, color='skyblue', edgecolor='navy', alpha=0.7)
        
        # 在柱状图上显示数值
        for bar, count in zip(bars, category_counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(category_counts)*0.01, 
                     str(count), ha='center', va='bottom', fontsize=10)
        
        plt.title(f'新闻类别分布{title_suffix}', fontsize=16, fontweight='bold')
        plt.xlabel('新闻类别', fontsize=12)
        plt.ylabel('样本数量', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        # 保存图片
        filename = f"category_distribution_{os.path.basename(data_path).split('.')[0]}.png"
        filepath = os.path.join(self.picture_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"已保存类别分布图: {filepath}")
        plt.close()  # 关闭图形以释放内存
    
    def analyze_text_length(self, data_path):
        """分析文本长度分布"""
        print(f"正在分析文本长度: {data_path}")
        data_list = load_data(data_path)
        
        text_lengths = []
        for text, label in data_list:
            text_lengths.append(len(text))
        
        return text_lengths
    
    def plot_text_length_distribution(self, data_path, title_suffix=""):
        """绘制文本长度分布图"""
        text_lengths = self.analyze_text_length(data_path)
        
        plt.figure(figsize=(12, 6))
        plt.hist(text_lengths, bins=50, color='lightgreen', edgecolor='black', alpha=0.7)
        
        plt.title(f'文本长度分布{title_suffix}', fontsize=16, fontweight='bold')
        plt.xlabel('文本长度（字符数）', fontsize=12)
        plt.ylabel('频次', fontsize=12)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        # 保存图片
        filename = f"text_length_distribution_{os.path.basename(data_path).split('.')[0]}.png"
        filepath = os.path.join(self.picture_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"已保存文本长度分布图: {filepath}")
        plt.close()  # 关闭图形以释放内存
        
        # 打印统计信息
        print(f"平均文本长度: {np.mean(text_lengths):.2f}")
        print(f"最短文本长度: {min(text_lengths)}")
        print(f"最长文本长度: {max(text_lengths)}")
        print(f"文本长度中位数: {np.median(text_lengths):.2f}")
    
    def get_top_words(self, data_path, top_n=50):
        """获取高频词"""
        print(f"正在提取高频词: {data_path}")
        data_list = load_data(data_path)
        
        # 合并所有文本
        all_text = ' '.join([item[0] for item in data_list])
        
        # 分词
        words = jieba.lcut(all_text)
        
        # 过滤掉长度小于2的词
        words = [word for word in words if len(word) >= 2]
        
        # 统计词频
        word_freq = Counter(words)
        
        return word_freq.most_common(top_n)
    
    def plot_word_frequency(self, data_path, top_n=20, title_suffix=""):
        """绘制词频图"""
        word_freq = self.get_top_words(data_path, top_n)
        
        if not word_freq:
            print("未能提取到有效词汇")
            return
            
        words, freqs = zip(*word_freq[:top_n])  # 取前top_n个词
        
        plt.figure(figsize=(12, 8))
        bars = plt.barh(range(len(words)), freqs, color='coral', edgecolor='darkred', alpha=0.7)
        
        # 在条形图上显示数值
        for i, (bar, freq) in enumerate(zip(bars, freqs)):
            plt.text(freq + max(freqs)*0.01, i, str(freq), va='center', fontsize=10)
        
        plt.yticks(range(len(words)), words)
        plt.xlabel('词频', fontsize=12)
        plt.title(f'高频词统计{title_suffix}', fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()  # 翻转y轴，使高频词在上面
        plt.grid(axis='x', linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        # 保存图片
        filename = f"word_frequency_{os.path.basename(data_path).split('.')[0]}.png"
        filepath = os.path.join(self.picture_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"已保存词频图: {filepath}")
        plt.close()  # 关闭图形以释放内存
    
    def create_wordcloud(self, data_path, title_suffix=""):
        """生成词云图"""
        print(f"正在生成词云: {data_path}")
        data_list = load_data(data_path)
        
        # 合并所有文本
        all_text = ' '.join([item[0] for item in data_list])
        
        # 分词
        words = jieba.lcut(all_text)
        
        # 过滤掉长度小于2的词
        filtered_words = [word for word in words if len(word) >= 2]
        
        # 生成词云文本
        text_for_cloud = ' '.join(filtered_words)
        
        if not text_for_cloud.strip():
            print("未能生成有效的词云文本")
            return
            
        # 生成词云
        try:
            # 尝试使用中文字体
            wordcloud = WordCloud(
                width=800, 
                height=600, 
                background_color='white',
                font_path='simhei.ttf',  # 尝试常见中文字体
                max_words=200,
                colormap='viridis'
            ).generate(text_for_cloud)
        except:
            # 如果找不到字体，使用默认字体
            wordcloud = WordCloud(
                width=800, 
                height=600, 
                background_color='white',
                max_words=200,
                colormap='viridis'
            ).generate(text_for_cloud)
        
        plt.figure(figsize=(10, 8))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(f'词云图{title_suffix}', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        
        # 保存图片
        filename = f"wordcloud_{os.path.basename(data_path).split('.')[0]}.png"
        filepath = os.path.join(self.picture_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"已保存词云图: {filepath}")
        plt.close()  # 关闭图形以释放内存
    
    def compare_datasets(self):
        """比较不同数据集的分布"""
        datasets = {
            'train': self.conf.train_path,
            'dev': self.conf.dev_path,
            'test': self.conf.test_path
        }
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for idx, (name, path) in enumerate(datasets.items()):
            if os.path.exists(path):
                category_names, category_counts = self.analyze_data_distribution(path)
                
                axes[idx].bar(category_names, category_counts, color=plt.cm.Set3(idx), edgecolor='navy', alpha=0.7)
                axes[idx].set_title(f'{name.upper()} 数据集', fontsize=14, fontweight='bold')
                axes[idx].set_xlabel('新闻类别')
                axes[idx].set_ylabel('样本数量')
                axes[idx].tick_params(axis='x', rotation=45)
                axes[idx].grid(axis='y', linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        
        # 保存图片
        filepath = os.path.join(self.picture_dir, "dataset_comparison.png")
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"已保存数据集对比图: {filepath}")
        plt.close()  # 关闭图形以释放内存
    
    def generate_all_visualizations(self):
        """生成所有可视化图表"""
        print("开始生成新闻分类数据可视化图表...")
        
        # 分析并可视化各个数据集
        datasets = {
            'train': self.conf.train_path,
            'dev': self.conf.dev_path,
            'test': self.conf.test_path
        }
        
        for name, path in datasets.items():
            if os.path.exists(path):
                print(f"\n正在处理 {name} 数据集: {path}")
                
                # 1. 类别分布
                self.plot_category_distribution(path, f"-{name}")
                
                # 2. 文本长度分布
                self.plot_text_length_distribution(path, f"-{name}")
                
                # 3. 高频词统计
                self.plot_word_frequency(path, top_n=20, title_suffix=f"-{name}")
                
                # 4. 词云图
                self.create_wordcloud(path, f"-{name}")
            else:
                print(f"警告: {path} 文件不存在")
        
        # 5. 数据集对比
        self.compare_datasets()
        
        print("\n所有可视化图表已生成并保存至 picture 目录!")