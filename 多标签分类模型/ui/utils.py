"""
UI工具函数：模型加载和预测功能
"""
import streamlit as st
import torch
import numpy as np
import pickle
import os
from config import Config
from utils.data_processor import DataProcessor
from models.cnn_model import CNNMultiLabelClassifier, CNNSingleLabelClassifier


@st.cache_resource
def load_models():
    """加载模型和处理器"""
    models = {}
    
    # 检查模型文件是否存在
    if not os.path.exists('models/processor.pkl'):
        return None
    
    try:
        # 加载处理器
        with open('models/processor.pkl', 'rb') as f:
            processor = pickle.load(f)
        
        with open('models/label_classes.pkl', 'rb') as f:
            label_classes = pickle.load(f)
        
        num_classes = len(label_classes)
        
        # 加载CNN多标签模型
        if os.path.exists(Config.CNN_MULTI_LABEL_MODEL_PATH):
            cnn_multi_model = CNNMultiLabelClassifier(
                vocab_size=processor.vocab_size_actual,
                embedding_dim=Config.EMBEDDING_DIM,
                num_filters=Config.NUM_FILTERS,
                filter_sizes=Config.FILTER_SIZES,
                num_classes=num_classes,
                dropout=Config.DROPOUT
            )
            cnn_multi_model.load_state_dict(torch.load(Config.CNN_MULTI_LABEL_MODEL_PATH, map_location='cpu'))
            cnn_multi_model.eval()
            models['cnn_multi'] = cnn_multi_model
        
        # 加载CNN单标签模型
        if os.path.exists(Config.CNN_SINGLE_LABEL_MODEL_PATH):
            cnn_single_model = CNNSingleLabelClassifier(
                vocab_size=processor.vocab_size_actual,
                embedding_dim=Config.EMBEDDING_DIM,
                num_filters=Config.NUM_FILTERS,
                filter_sizes=Config.FILTER_SIZES,
                num_classes=num_classes,
                dropout=Config.DROPOUT
            )
            cnn_single_model.load_state_dict(torch.load(Config.CNN_SINGLE_LABEL_MODEL_PATH, map_location='cpu'))
            cnn_single_model.eval()
            models['cnn_single'] = cnn_single_model
        
        models['processor'] = processor
        models['label_classes'] = label_classes
        
        return models
    except Exception as e:
        st.error(f"加载模型失败: {str(e)}")
        return None


def predict_cnn_multi_label(model, processor, text, threshold=0.5):
    """使用CNN多标签模型进行预测"""
    words = processor.tokenize(text)
    text_indices = [processor.word_to_idx.get(word, processor.word_to_idx.get('<UNK>', 0)) 
                   for word in words]
    
    if len(text_indices) < Config.MAX_SEQ_LENGTH:
        text_indices += [processor.word_to_idx.get('<PAD>', 1)] * (Config.MAX_SEQ_LENGTH - len(text_indices))
    else:
        text_indices = text_indices[:Config.MAX_SEQ_LENGTH]
    
    text_tensor = torch.LongTensor([text_indices])
    
    with torch.no_grad():
        outputs = model(text_tensor)
        probabilities = outputs.numpy()[0]
        predictions = (probabilities >= threshold).astype(int)
    
    return probabilities, predictions


def predict_cnn_single_label(model, processor, text):
    """使用CNN单标签模型进行预测"""
    words = processor.tokenize(text)
    text_indices = [processor.word_to_idx.get(word, processor.word_to_idx.get('<UNK>', 0)) 
                   for word in words]
    
    if len(text_indices) < Config.MAX_SEQ_LENGTH:
        text_indices += [processor.word_to_idx.get('<PAD>', 1)] * (Config.MAX_SEQ_LENGTH - len(text_indices))
    else:
        text_indices = text_indices[:Config.MAX_SEQ_LENGTH]
    
    text_tensor = torch.LongTensor([text_indices])
    
    with torch.no_grad():
        outputs = model(text_tensor)
        predicted_class = outputs.argmax(dim=1).item()
        probabilities = torch.exp(outputs).numpy()[0]
    
    return probabilities, predicted_class
