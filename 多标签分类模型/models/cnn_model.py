"""
CNN多标签文本分类模型
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNMultiLabelClassifier(nn.Module):
    """基于CNN的多标签文本分类模型"""
    
    def __init__(self, vocab_size, embedding_dim, num_filters, filter_sizes, 
                 num_classes, dropout=0.5, pretrained_embeddings=None):
        super(CNNMultiLabelClassifier, self).__init__()
        
        # 嵌入层
        if pretrained_embeddings is not None:
            self.embedding = nn.Embedding.from_pretrained(pretrained_embeddings, freeze=False)
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=1)
        
        # 多个不同尺寸的卷积层
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (filter_size, embedding_dim))
            for filter_size in filter_sizes
        ])
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        
        # 全连接层（多标签输出）
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)
        
    def forward(self, x):
        # x shape: (batch_size, seq_length)
        # 嵌入层
        x = self.embedding(x)  # (batch_size, seq_length, embedding_dim)
        x = x.unsqueeze(1)  # (batch_size, 1, seq_length, embedding_dim)
        
        # 卷积和池化
        conv_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(x)).squeeze(3)  # (batch_size, num_filters, seq_length - filter_size + 1)
            pooled = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)  # (batch_size, num_filters)
            conv_outputs.append(pooled)
        
        # 拼接所有卷积层的输出
        x = torch.cat(conv_outputs, dim=1)  # (batch_size, len(filter_sizes) * num_filters)
        
        # Dropout
        x = self.dropout(x)
        
        # 全连接层（多标签输出，使用Sigmoid激活）
        x = self.fc(x)  # (batch_size, num_classes)
        x = torch.sigmoid(x)  # 多标签分类使用Sigmoid
        
        return x


class CNNSingleLabelClassifier(nn.Module):
    """单标签CNN分类模型（用于对比）"""
    
    def __init__(self, vocab_size, embedding_dim, num_filters, filter_sizes, 
                 num_classes, dropout=0.5, pretrained_embeddings=None):
        super(CNNSingleLabelClassifier, self).__init__()
        
        # 嵌入层
        if pretrained_embeddings is not None:
            self.embedding = nn.Embedding.from_pretrained(pretrained_embeddings, freeze=False)
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=1)
        
        # 多个不同尺寸的卷积层
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (filter_size, embedding_dim))
            for filter_size in filter_sizes
        ])
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        
        # 全连接层（单标签输出）
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)
        
    def forward(self, x):
        # x shape: (batch_size, seq_length)
        # 嵌入层
        x = self.embedding(x)  # (batch_size, seq_length, embedding_dim)
        x = x.unsqueeze(1)  # (batch_size, 1, seq_length, embedding_dim)
        
        # 卷积和池化
        conv_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(x)).squeeze(3)  # (batch_size, num_filters, seq_length - filter_size + 1)
            pooled = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)  # (batch_size, num_filters)
            conv_outputs.append(pooled)
        
        # 拼接所有卷积层的输出
        x = torch.cat(conv_outputs, dim=1)  # (batch_size, len(filter_sizes) * num_filters)
        
        # Dropout
        x = self.dropout(x)
        
        # 全连接层（单标签输出，使用Softmax激活）
        x = self.fc(x)  # (batch_size, num_classes)
        x = F.log_softmax(x, dim=1)  # 单标签分类使用LogSoftmax
        
        return x