"""
数据预处理模块：文本清洗、分词、编码、数据划分
"""
import re
import jieba
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
import torch
from torch.utils.data import Dataset, DataLoader


class TextDataset(Dataset):
    """文本数据集类"""
    def __init__(self, texts, labels, word_to_idx, max_length):
        self.texts = texts
        self.labels = labels
        self.word_to_idx = word_to_idx
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # 将文本转换为索引序列
        text_indices = [self.word_to_idx.get(word, self.word_to_idx.get('<UNK>', 0)) 
                       for word in text]
        
        # 填充或截断到固定长度
        if len(text_indices) < self.max_length:
            text_indices += [self.word_to_idx.get('<PAD>', 1)] * (self.max_length - len(text_indices))
        else:
            text_indices = text_indices[:self.max_length]
        
        return torch.LongTensor(text_indices), torch.FloatTensor(label)


class DataProcessor:
    """数据处理器"""
    
    def __init__(self, max_seq_length=128, min_word_freq=2, vocab_size=10000):
        self.max_seq_length = max_seq_length
        self.min_word_freq = min_word_freq
        self.vocab_size = vocab_size
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.label_encoder = MultiLabelBinarizer()
        self.vocab_size_actual = 0
        
    def clean_text(self, text):
        """清洗文本"""
        if pd.isna(text):
            return ""
        # 去除特殊字符，保留中文、英文、数字
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', '', str(text))
        # 去除多余空格
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def tokenize(self, text):
        """分词"""
        text = self.clean_text(text)
        # 使用jieba分词
        words = jieba.cut(text)
        return [word for word in words if word.strip()]
    
    def build_vocab(self, texts):
        """构建词汇表"""
        word_counter = Counter()
        
        # 统计词频
        for text in texts:
            words = self.tokenize(text)
            word_counter.update(words)
        
        # 添加特殊token
        special_tokens = ['<PAD>', '<UNK>']
        vocab_list = special_tokens + [word for word, count in word_counter.most_common(self.vocab_size - len(special_tokens))
                                      if count >= self.min_word_freq]
        
        # 构建词到索引的映射
        self.word_to_idx = {word: idx for idx, word in enumerate(vocab_list)}
        self.idx_to_word = {idx: word for word, idx in self.word_to_idx.items()}
        self.vocab_size_actual = len(vocab_list)
        
        return self.word_to_idx
    
    def encode_labels(self, labels_list):
        """编码标签（多标签）"""
        # labels_list应该是标签列表的列表，例如：[['科技', '体育'], ['娱乐'], ...]
        encoded = self.label_encoder.fit_transform(labels_list)
        return encoded, self.label_encoder.classes_
    
    def process_texts(self, texts):
        """处理文本列表，返回分词后的文本"""
        processed = []
        for text in texts:
            words = self.tokenize(text)
            processed.append(words)
        return processed
    
    def create_data_loader(self, texts, labels, batch_size=32, shuffle=True):
        """创建数据加载器"""
        processed_texts = self.process_texts(texts)
        dataset = TextDataset(processed_texts, labels, self.word_to_idx, self.max_seq_length)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    def create_sample_data(self, num_samples=1000):
        """创建示例数据（用于演示）"""
        # 示例文本和标签
        sample_texts = [
            "人工智能技术在医疗领域的应用越来越广泛，可以帮助医生进行疾病诊断。",
            "今天天气真好，适合去公园散步和运动。",
            "这部电影的剧情非常精彩，演员的表演也很出色，值得一看。",
            "科技公司发布了最新的智能手机，配备了先进的处理器和摄像头。",
            "体育比赛中，运动员们展现出了顽强的拼搏精神。",
            "美食节上各种特色小吃琳琅满目，吸引了大量游客前来品尝。",
            "教育部门推出了新的教育改革政策，旨在提高教学质量。",
            "环保组织呼吁大家减少塑料使用，保护地球环境。",
            "金融市场的波动引起了投资者的广泛关注。",
            "旅游景点推出了新的优惠政策，吸引更多游客前来参观。"
        ]
        
        sample_labels = [
            ['科技', '医疗'],
            ['生活', '体育'],
            ['娱乐', '文化'],
            ['科技', '商业'],
            ['体育'],
            ['生活', '旅游'],
            ['教育', '社会'],
            ['环保', '社会'],
            ['金融', '商业'],
            ['旅游', '生活']
        ]
        
        # 扩展数据
        texts = []
        labels = []
        for i in range(num_samples):
            texts.append(sample_texts[i % len(sample_texts)])
            labels.append(sample_labels[i % len(sample_labels)])
        
        return texts, labels