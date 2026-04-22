"""
配置文件：定义模型超参数和路径配置
"""
import os

class Config:
    # 数据路径
    DATA_DIR = "data"
    TRAIN_DATA_PATH = os.path.join(DATA_DIR, "train.csv")
    TEST_DATA_PATH = os.path.join(DATA_DIR, "test.csv")
    
    # 模型保存路径
    MODEL_DIR = "models"
    CNN_MULTI_LABEL_MODEL_PATH = os.path.join(MODEL_DIR, "cnn_multi_label.pth")
    CNN_SINGLE_LABEL_MODEL_PATH = os.path.join(MODEL_DIR, "cnn_single_label.pth")
    
    # 数据预处理参数
    MAX_SEQ_LENGTH = 128  # 最大序列长度
    MIN_WORD_FREQ = 2  # 最小词频
    VOCAB_SIZE = 10000  # 词汇表大小
    
    # 模型超参数
    EMBEDDING_DIM = 128  # 词向量维度
    NUM_FILTERS = 100  # 卷积核数量
    FILTER_SIZES = [3, 4, 5]  # 卷积核尺寸
    DROPOUT = 0.5  # Dropout率
    HIDDEN_DIM = 128  # 隐藏层维度
    
    # 训练参数
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 10
    DEVICE = "cpu"  # 如果有GPU可以改为"cuda"
    
    # 评估阈值
    PREDICTION_THRESHOLD = 0.5  # 多标签预测阈值
    
    @staticmethod
    def create_dirs():
        """创建必要的目录"""
        os.makedirs(Config.DATA_DIR, exist_ok=True)
        os.makedirs(Config.MODEL_DIR, exist_ok=True)