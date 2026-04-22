"""
数据清理模块：对数据进行清洗、去重、格式验证等
"""
import re
import pandas as pd
import numpy as np
from collections import Counter


class DataCleaner:
    """数据清理器"""
    
    def __init__(self):
        self.cleaning_stats = {
            'original_count': 0,
            'after_dedup': 0,
            'after_clean': 0,
            'removed_empty': 0,
            'removed_invalid_labels': 0,
            'removed_short_texts': 0
        }
    
    def clean_text(self, text):
        """
        清洗文本
        
        清理内容：
        1. 去除特殊字符（保留中文、英文、数字、基本标点）
        2. 去除多余空格
        3. 去除HTML标签
        4. 去除URL
        5. 去除邮箱地址
        """
        if pd.isna(text) or text == '':
            return ''
        
        text = str(text)
        
        # 去除HTML标签
        text = re.sub(r'<[^>]+>', '', text)
        
        # 去除URL
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # 去除邮箱地址
        text = re.sub(r'\S+@\S+', '', text)
        
        # 去除特殊字符，保留中文、英文、数字、基本标点
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9，。！？、；：""''（）【】《》\s]', '', text)
        
        # 去除多余空格和换行
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        return text
    
    def validate_labels(self, labels_str, valid_labels=None):
        """
        验证标签格式
        
        Args:
            labels_str: 标签字符串，如 "科技,医疗"
            valid_labels: 有效标签列表，如果为None则不验证标签内容
        
        Returns:
            bool: 标签是否有效
        """
        if pd.isna(labels_str) or labels_str == '':
            return False
        
        labels = [label.strip() for label in str(labels_str).split(',')]
        
        # 去除空标签
        labels = [label for label in labels if label]
        
        if len(labels) == 0:
            return False
        
        # 如果提供了有效标签列表，验证标签是否在列表中
        if valid_labels is not None:
            for label in labels:
                if label not in valid_labels:
                    return False
        
        return True
    
    def normalize_labels(self, labels_str):
        """
        标准化标签格式
        
        Args:
            labels_str: 标签字符串
        
        Returns:
            str: 标准化后的标签字符串
        """
        if pd.isna(labels_str) or labels_str == '':
            return ''
        
        labels = [label.strip() for label in str(labels_str).split(',')]
        labels = [label for label in labels if label]  # 去除空标签
        labels = sorted(set(labels))  # 去重并排序
        
        return ','.join(labels)
    
    def remove_duplicates(self, df, subset=['text']):
        """
        去除重复数据
        
        Args:
            df: DataFrame
            subset: 用于判断重复的列
        
        Returns:
            DataFrame: 去重后的DataFrame
        """
        original_count = len(df)
        df_cleaned = df.drop_duplicates(subset=subset, keep='first')
        removed_count = original_count - len(df_cleaned)
        
        self.cleaning_stats['after_dedup'] = len(df_cleaned)
        
        if removed_count > 0:
            print(f"  去除重复数据: {removed_count} 条")
        
        return df_cleaned
    
    def remove_empty_texts(self, df):
        """去除空文本"""
        original_count = len(df)
        df_cleaned = df[df['text'].notna() & (df['text'].str.strip() != '')]
        removed_count = original_count - len(df_cleaned)
        
        self.cleaning_stats['removed_empty'] = removed_count
        
        if removed_count > 0:
            print(f"  去除空文本: {removed_count} 条")
        
        return df_cleaned
    
    def remove_short_texts(self, df, min_length=5):
        """
        去除过短的文本
        
        Args:
            df: DataFrame
            min_length: 最小文本长度（字符数）
        """
        original_count = len(df)
        df_cleaned = df[df['text'].str.len() >= min_length]
        removed_count = original_count - len(df_cleaned)
        
        self.cleaning_stats['removed_short_texts'] = removed_count
        
        if removed_count > 0:
            print(f"  去除过短文本（<{min_length}字符）: {removed_count} 条")
        
        return df_cleaned
    
    def remove_invalid_labels(self, df, valid_labels=None):
        """去除无效标签的数据"""
        original_count = len(df)
        
        if valid_labels is None:
            # 如果没有提供有效标签列表，只检查标签是否为空
            df_cleaned = df[df['labels'].notna() & (df['labels'].str.strip() != '')]
        else:
            # 验证标签是否在有效列表中
            mask = df['labels'].apply(lambda x: self.validate_labels(x, valid_labels))
            df_cleaned = df[mask]
        
        removed_count = original_count - len(df_cleaned)
        self.cleaning_stats['removed_invalid_labels'] = removed_count
        
        if removed_count > 0:
            print(f"  去除无效标签: {removed_count} 条")
        
        return df_cleaned
    
    def clean_dataset(self, df, min_text_length=5, valid_labels=None, remove_duplicates=True):
        """
        完整的数据清理流程
        
        Args:
            df: 原始DataFrame
            min_text_length: 最小文本长度
            valid_labels: 有效标签列表
            remove_duplicates: 是否去除重复
        
        Returns:
            DataFrame: 清理后的DataFrame
        """
        print("\n开始数据清理...")
        print(f"原始数据量: {len(df)} 条")
        
        self.cleaning_stats['original_count'] = len(df)
        df_cleaned = df.copy()
        
        # 1. 清洗文本
        print("\n1. 清洗文本...")
        df_cleaned['text'] = df_cleaned['text'].apply(self.clean_text)
        
        # 2. 标准化标签
        print("2. 标准化标签格式...")
        df_cleaned['labels'] = df_cleaned['labels'].apply(self.normalize_labels)
        
        # 3. 去除空文本
        print("3. 去除空文本...")
        df_cleaned = self.remove_empty_texts(df_cleaned)
        
        # 4. 去除过短文本
        print(f"4. 去除过短文本（<{min_text_length}字符）...")
        df_cleaned = self.remove_short_texts(df_cleaned, min_text_length)
        
        # 5. 去除无效标签
        print("5. 去除无效标签...")
        df_cleaned = self.remove_invalid_labels(df_cleaned, valid_labels)
        
        # 6. 去除重复
        if remove_duplicates:
            print("6. 去除重复数据...")
            df_cleaned = self.remove_duplicates(df_cleaned, subset=['text'])
        
        self.cleaning_stats['after_clean'] = len(df_cleaned)
        
        # 显示清理统计
        print("\n" + "="*60)
        print("数据清理统计")
        print("="*60)
        print(f"原始数据量: {self.cleaning_stats['original_count']} 条")
        print(f"清理后数据量: {self.cleaning_stats['after_clean']} 条")
        print(f"去除数据量: {self.cleaning_stats['original_count'] - self.cleaning_stats['after_clean']} 条")
        print(f"保留率: {self.cleaning_stats['after_clean']/self.cleaning_stats['original_count']*100:.2f}%")
        print("="*60)
        
        return df_cleaned
    
    def get_cleaning_stats(self):
        """获取清理统计信息"""
        return self.cleaning_stats.copy()