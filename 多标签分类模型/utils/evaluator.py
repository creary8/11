"""
模型评估模块：精确率、召回率、F1值等指标计算
"""
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, hamming_loss
from sklearn.metrics import accuracy_score, classification_report


class MultiLabelEvaluator:
    """多标签分类评估器"""
    
    @staticmethod
    def evaluate(y_true, y_pred, threshold=0.5):
        """
        评估多标签分类模型
        
        Args:
            y_true: 真实标签 (numpy array, shape: [n_samples, n_labels])
            y_pred: 预测概率 (numpy array, shape: [n_samples, n_labels])
            threshold: 预测阈值
        
        Returns:
            dict: 包含各种评估指标的字典
        """
        # 将概率转换为二值预测
        y_pred_binary = (y_pred >= threshold).astype(int)
        
        # 计算各种指标
        metrics = {}
        
        # 精确率、召回率、F1值（macro平均）
        metrics['precision_macro'] = precision_score(y_true, y_pred_binary, average='macro', zero_division=0)
        metrics['recall_macro'] = recall_score(y_true, y_pred_binary, average='macro', zero_division=0)
        metrics['f1_macro'] = f1_score(y_true, y_pred_binary, average='macro', zero_division=0)
        
        # 精确率、召回率、F1值（micro平均）
        metrics['precision_micro'] = precision_score(y_true, y_pred_binary, average='micro', zero_division=0)
        metrics['recall_micro'] = recall_score(y_true, y_pred_binary, average='micro', zero_division=0)
        metrics['f1_micro'] = f1_score(y_true, y_pred_binary, average='micro', zero_division=0)
        
        # 精确率、召回率、F1值（样本平均）
        metrics['precision_samples'] = precision_score(y_true, y_pred_binary, average='samples', zero_division=0)
        metrics['recall_samples'] = recall_score(y_true, y_pred_binary, average='samples', zero_division=0)
        metrics['f1_samples'] = f1_score(y_true, y_pred_binary, average='samples', zero_division=0)
        
        # Hamming Loss（越小越好）
        metrics['hamming_loss'] = hamming_loss(y_true, y_pred_binary)
        
        # Subset Accuracy（完全匹配的样本比例）
        metrics['subset_accuracy'] = accuracy_score(y_true, y_pred_binary)
        
        return metrics
    
    @staticmethod
    def evaluate_single_label(y_true, y_pred):
        """
        评估单标签分类模型
        
        Args:
            y_true: 真实标签 (numpy array, shape: [n_samples])
            y_pred: 预测标签 (numpy array, shape: [n_samples])
        
        Returns:
            dict: 包含各种评估指标的字典
        """
        metrics = {}
        
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
        
        return metrics
    
    @staticmethod
    def print_report(metrics, model_name="Model"):
        """打印评估报告"""
        print(f"\n{'='*50}")
        print(f"{model_name} 评估结果")
        print(f"{'='*50}")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")
        print(f"{'='*50}\n")