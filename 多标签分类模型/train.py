"""
模型训练脚本
"""
import os
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import config
from utils.data_processor import DataProcessor
from utils.data_cleaner import DataCleaner
from models.cnn_model import CNNMultiLabelClassifier, CNNSingleLabelClassifier
from utils.evaluator import MultiLabelEvaluator
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.multioutput import MultiOutputClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import pandas as pd


def train_cnn_multi_label(model, train_loader, val_loader, num_epochs=10, lr=0.001, device='cpu'):
    """训练CNN多标签分类模型"""
    model = model.to(device)
    criterion = nn.BCELoss()  # 多标签分类使用BCE Loss
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    best_f1 = 0.0
    train_losses = []
    val_metrics_history = []
    
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_predictions = []
        train_labels = []
        
        for texts, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]"):
            texts = texts.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(texts)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_predictions.append(outputs.cpu().detach().numpy())
            train_labels.append(labels.cpu().numpy())
        
        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # 验证阶段
        model.eval()
        val_predictions = []
        val_labels = []
        
        with torch.no_grad():
            for texts, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]"):
                texts = texts.to(device)
                outputs = model(texts)
                val_predictions.append(outputs.cpu().numpy())
                val_labels.append(labels.cpu().numpy())
        
        # 评估
        val_predictions = np.vstack(val_predictions)
        val_labels = np.vstack(val_labels)
        val_metrics = MultiLabelEvaluator.evaluate(val_labels, val_predictions)
        val_metrics_history.append(val_metrics)
        
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Val F1 (macro): {val_metrics['f1_macro']:.4f}")
        print(f"Val F1 (micro): {val_metrics['f1_micro']:.4f}")
        
        # 保存最佳模型
        if val_metrics['f1_macro'] > best_f1:
            best_f1 = val_metrics['f1_macro']
            torch.save(model.state_dict(), config.Config.CNN_MULTI_LABEL_MODEL_PATH)
            print(f"保存最佳模型 (F1: {best_f1:.4f})")
    
    return train_losses, val_metrics_history


def train_cnn_single_label(model, train_loader, val_loader, num_epochs=10, lr=0.001, device='cpu'):
    """训练CNN单标签分类模型（用于对比）"""
    model = model.to(device)
    criterion = nn.NLLLoss()  # 单标签分类使用NLL Loss
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    best_f1 = 0.0
    train_losses = []
    val_metrics_history = []
    
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        
        for texts, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]"):
            texts = texts.to(device)
            # 单标签：取第一个标签的索引
            labels = labels.argmax(dim=1).to(device)
            
            optimizer.zero_grad()
            outputs = model(texts)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # 验证阶段
        model.eval()
        val_predictions = []
        val_labels = []
        
        with torch.no_grad():
            for texts, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]"):
                texts = texts.to(device)
                outputs = model(texts)
                pred_labels = outputs.argmax(dim=1).cpu().numpy()
                true_labels = labels.argmax(dim=1).cpu().numpy()
                val_predictions.append(pred_labels)
                val_labels.append(true_labels)
        
        # 评估
        val_predictions = np.concatenate(val_predictions)
        val_labels = np.concatenate(val_labels)
        val_metrics = MultiLabelEvaluator.evaluate_single_label(val_labels, val_predictions)
        val_metrics_history.append(val_metrics)
        
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Val F1 (macro): {val_metrics['f1_macro']:.4f}")
        
        # 保存最佳模型
        if val_metrics['f1_macro'] > best_f1:
            best_f1 = val_metrics['f1_macro']
            torch.save(model.state_dict(), config.Config.CNN_SINGLE_LABEL_MODEL_PATH)
            print(f"保存最佳模型 (F1: {best_f1:.4f})")
    
    return train_losses, val_metrics_history


def train_traditional_ml(X_train, y_train, X_val, y_val):
    """训练传统机器学习模型（用于对比）"""
    results = {}
    
    # TF-IDF特征提取
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)
    
    # 随机森林
    print("训练随机森林模型...")
    rf = MultiOutputClassifier(RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    rf.fit(X_train_tfidf, y_train)
    rf_pred = rf.predict(X_val_tfidf)
    rf_metrics = MultiLabelEvaluator.evaluate(y_val, rf_pred.astype(float))
    results['RandomForest'] = {'model': rf, 'vectorizer': vectorizer, 'metrics': rf_metrics}
    MultiLabelEvaluator.print_report(rf_metrics, "随机森林")
    
    # SVM（使用较小的样本数以加快训练）
    print("训练SVM模型...")
    # 如果数据量太大，可以采样
    if X_train_tfidf.shape[0] > 1000:
        print("数据量较大，采样1000个样本进行SVM训练...")
        from sklearn.utils import resample
        indices = np.random.choice(X_train_tfidf.shape[0], 1000, replace=False)
        X_train_sample = X_train_tfidf[indices]
        y_train_sample = y_train[indices]
    else:
        X_train_sample = X_train_tfidf
        y_train_sample = y_train
    
    svm = MultiOutputClassifier(SVC(kernel='linear', probability=True, random_state=42))
    svm.fit(X_train_sample, y_train_sample)
    svm_pred = svm.predict(X_val_tfidf)
    svm_metrics = MultiLabelEvaluator.evaluate(y_val, svm_pred.astype(float))
    results['SVM'] = {'model': svm, 'vectorizer': vectorizer, 'metrics': svm_metrics}
    MultiLabelEvaluator.print_report(svm_metrics, "SVM")
    
    # 保存传统机器学习模型
    import pickle
    with open('models/traditional_ml_models.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    return results


def main():
    """主训练函数"""
    print("="*60)
    print("多标签文本分类模型训练")
    print("="*60)
    
    # 创建目录
    config.Config.create_dirs()
    
    # 初始化数据清理器
    cleaner = DataCleaner()
    
    # 初始化数据处理器
    processor = DataProcessor(
        max_seq_length=config.Config.MAX_SEQ_LENGTH,
        min_word_freq=config.Config.MIN_WORD_FREQ,
        vocab_size=config.Config.VOCAB_SIZE
    )
    
    # 加载数据
    dataset_path = os.path.join(config.Config.DATA_DIR, "dataset.csv")
    
    if os.path.exists(dataset_path):
        print("\n从文件加载数据...")
        # 使用quotechar参数确保包含逗号的标签列被正确解析
        df = pd.read_csv(dataset_path, encoding='utf-8-sig', quotechar='"')
        print(f"从文件加载了 {len(df)} 条数据")
        print(f"数据列数: {len(df.columns)}")
        print(f"列名: {df.columns.tolist()}")
        
        # 检查数据格式是否正确
        if len(df.columns) > 2:
            print("\n⚠️ 警告：检测到数据有多个列，可能是标签列中的逗号导致被拆分")
            print("正在修复数据格式...")
            # 合并多余的列为labels列
            text_col = df.columns[0]
            label_cols = df.columns[1:]
            # 将多个标签列合并为一个，用逗号连接
            df['labels'] = df[label_cols].apply(lambda x: ','.join([str(val) for val in x if pd.notna(val)]), axis=1)
            # 只保留text和labels两列
            df = df[[text_col, 'labels']]
            print(f"修复后列数: {len(df.columns)}")
            print(f"修复后列名: {df.columns.tolist()}")
    else:
        print("\n❌ 错误：数据集文件不存在！")
        print(f"请确保 {dataset_path} 文件存在")
        print("数据集文件应包含两列：text（文本内容）和 labels（标签，多个标签用逗号分隔）")
        return
    
    # 数据清理
    print("\n" + "="*60)
    print("数据清理阶段")
    print("="*60)
    
    # 获取有效标签列表（从数据中提取）
    all_labels = set()
    for label_str in df['labels']:
        if pd.notna(label_str):
            all_labels.update([l.strip() for l in str(label_str).split(',')])
    valid_labels = sorted(all_labels)
    print(f"检测到标签类别: {valid_labels}")
    
    # 执行数据清理
    df_cleaned = cleaner.clean_dataset(
        df, 
        min_text_length=5, 
        valid_labels=valid_labels,
        remove_duplicates=True
    )
    
    # 保存清理后的数据
    cleaned_dataset_path = os.path.join(config.Config.DATA_DIR, "dataset_cleaned.csv")
    df_cleaned.to_csv(cleaned_dataset_path, index=False, encoding='utf-8-sig')
    print(f"\n清理后的数据已保存到: {cleaned_dataset_path}")
    
    # 转换为训练格式
    print("\n" + "="*60)
    print("数据预处理阶段")
    print("="*60)
    
    texts = df_cleaned['text'].tolist()
    labels = [[label.strip() for label in str(label_str).split(',')] 
              for label_str in df_cleaned['labels']]
    
    print(f"处理后的数据量: {len(texts)} 条")
    
    # 编码标签
    labels_encoded, label_classes = processor.encode_labels(labels)
    num_classes = len(label_classes)
    print(f"标签类别数: {num_classes}")
    print(f"标签类别: {label_classes}")
    
    # 构建词汇表
    print("\n构建词汇表...")
    processor.build_vocab(texts)
    print(f"词汇表大小: {processor.vocab_size_actual}")
    
    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels_encoded, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    print(f"\n训练集大小: {len(X_train)}")
    print(f"验证集大小: {len(X_val)}")
    print(f"测试集大小: {len(X_test)}")
    
    # 创建数据加载器
    train_loader = processor.create_data_loader(X_train, y_train, 
                                                batch_size=config.Config.BATCH_SIZE)
    val_loader = processor.create_data_loader(X_val, y_val, 
                                              batch_size=config.Config.BATCH_SIZE, shuffle=False)
    
    device = torch.device(config.Config.DEVICE)
    
    # 1. 训练CNN多标签模型
    print("\n" + "="*60)
    print("训练CNN多标签分类模型")
    print("="*60)
    cnn_multi_model = CNNMultiLabelClassifier(
        vocab_size=processor.vocab_size_actual,
        embedding_dim=config.Config.EMBEDDING_DIM,
        num_filters=config.Config.NUM_FILTERS,
        filter_sizes=config.Config.FILTER_SIZES,
        num_classes=num_classes,
        dropout=config.Config.DROPOUT
    )
    train_cnn_multi_label(cnn_multi_model, train_loader, val_loader, 
                         num_epochs=config.Config.NUM_EPOCHS, 
                         lr=config.Config.LEARNING_RATE, device=device)
    
    # 2. 训练CNN单标签模型（对比）
    print("\n" + "="*60)
    print("训练CNN单标签分类模型（对比）")
    print("="*60)
    cnn_single_model = CNNSingleLabelClassifier(
        vocab_size=processor.vocab_size_actual,
        embedding_dim=config.Config.EMBEDDING_DIM,
        num_filters=config.Config.NUM_FILTERS,
        filter_sizes=config.Config.FILTER_SIZES,
        num_classes=num_classes,
        dropout=config.Config.DROPOUT
    )
    train_cnn_single_label(cnn_single_model, train_loader, val_loader, 
                          num_epochs=config.Config.NUM_EPOCHS, 
                          lr=config.Config.LEARNING_RATE, device=device)
    
    # 3. 训练传统机器学习模型（对比）
    print("\n" + "="*60)
    print("训练传统机器学习模型（对比）")
    print("="*60)
    # 将文本转换为字符串（用于TF-IDF）
    X_train_str = [' '.join(processor.tokenize(text)) for text in X_train]
    X_val_str = [' '.join(processor.tokenize(text)) for text in X_val]
    ml_results = train_traditional_ml(X_train_str, y_train, X_val_str, y_val)
    
    # 保存处理器和标签信息
    import pickle
    with open('models/processor.pkl', 'wb') as f:
        pickle.dump(processor, f)
    with open('models/label_classes.pkl', 'wb') as f:
        pickle.dump(label_classes, f)
    
    # 在测试集上统一评估所有模型
    print("\n" + "="*60)
    print("在测试集上评估所有模型（统一对比）")
    print("="*60)
    
    test_loader = processor.create_data_loader(X_test, y_test, 
                                               batch_size=config.Config.BATCH_SIZE, shuffle=False)
    
    # 准备测试集的文本（用于传统机器学习模型）
    X_test_str = [' '.join(processor.tokenize(text)) for text in X_test]
    
    # 保存所有模型的评估结果
    all_metrics = {}
    
    # 1. 评估CNN多标签模型
    print("\n评估CNN多标签模型...")
    cnn_multi_model.load_state_dict(torch.load(config.Config.CNN_MULTI_LABEL_MODEL_PATH, map_location=device))
    cnn_multi_model.eval()
    test_predictions = []
    test_labels = []
    
    with torch.no_grad():
        for texts, labels in test_loader:
            texts = texts.to(device)
            outputs = cnn_multi_model(texts)
            test_predictions.append(outputs.cpu().numpy())
            test_labels.append(labels.cpu().numpy())
    
    test_predictions = np.vstack(test_predictions)
    test_labels = np.vstack(test_labels)
    cnn_multi_metrics = MultiLabelEvaluator.evaluate(test_labels, test_predictions)
    all_metrics['CNN Multi-label'] = cnn_multi_metrics
    MultiLabelEvaluator.print_report(cnn_multi_metrics, "CNN多标签模型（测试集）")
    
    # 2. 评估CNN单标签模型
    print("\n评估CNN单标签模型...")
    cnn_single_model.load_state_dict(torch.load(config.Config.CNN_SINGLE_LABEL_MODEL_PATH, map_location=device))
    cnn_single_model.eval()
    test_predictions_single = []
    test_labels_single = []
    
    with torch.no_grad():
        for texts, labels in test_loader:
            texts = texts.to(device)
            outputs = cnn_single_model(texts)
            pred_labels = outputs.argmax(dim=1).cpu().numpy()
            true_labels = labels.argmax(dim=1).cpu().numpy()
            test_predictions_single.append(pred_labels)
            test_labels_single.append(true_labels)
    
    test_predictions_single = np.concatenate(test_predictions_single)
    test_labels_single = np.concatenate(test_labels_single)
    cnn_single_metrics = MultiLabelEvaluator.evaluate_single_label(test_labels_single, test_predictions_single)
    # 转换为多标签格式（用于统一对比）
    all_metrics['CNN Single-label'] = {
        'precision_macro': cnn_single_metrics['precision_macro'],
        'recall_macro': cnn_single_metrics['recall_macro'],
        'f1_macro': cnn_single_metrics['f1_macro'],
        'f1_micro': cnn_single_metrics['f1_macro'],  # 单标签时micro=macro
        'hamming_loss': 1 - cnn_single_metrics['accuracy']  # 近似值
    }
    MultiLabelEvaluator.print_report(cnn_single_metrics, "CNN单标签模型（测试集）")
    
    # 3. 评估传统机器学习模型（在测试集上）
    print("\n评估传统机器学习模型（测试集）...")
    # 加载之前训练的模型
    if os.path.exists('models/traditional_ml_models.pkl'):
        with open('models/traditional_ml_models.pkl', 'rb') as f:
            ml_results = pickle.load(f)
        
        # 使用保存的vectorizer
        vectorizer = ml_results['RandomForest']['vectorizer']
        X_test_tfidf = vectorizer.transform(X_test_str)
        
        # 评估RandomForest
        if 'RandomForest' in ml_results:
            print("评估RandomForest...")
            rf_model = ml_results['RandomForest']['model']
            rf_pred = rf_model.predict(X_test_tfidf)
            rf_metrics = MultiLabelEvaluator.evaluate(y_test, rf_pred.astype(float))
            all_metrics['Random Forest'] = rf_metrics
            MultiLabelEvaluator.print_report(rf_metrics, "RandomForest（测试集）")
        
        # 评估SVM
        if 'SVM' in ml_results:
            print("评估SVM...")
            svm_model = ml_results['SVM']['model']
            svm_pred = svm_model.predict(X_test_tfidf)
            svm_metrics = MultiLabelEvaluator.evaluate(y_test, svm_pred.astype(float))
            all_metrics['SVM'] = svm_metrics
            MultiLabelEvaluator.print_report(svm_metrics, "SVM（测试集）")
    
    # 保存所有模型的评估结果
    metrics_path = os.path.join(config.Config.MODEL_DIR, 'all_models_metrics.pkl')
    with open(metrics_path, 'wb') as f:
        pickle.dump(all_metrics, f)
    print(f"\n所有模型的评估结果已保存到: {metrics_path}")
    
    # 打印对比总结
    print("\n" + "="*60)
    print("模型性能对比总结（测试集）")
    print("="*60)
    print(f"{'模型':<20} {'Precision(macro)':<18} {'Recall(macro)':<18} {'F1(macro)':<18}")
    print("-" * 60)
    for model_name, metrics in all_metrics.items():
        print(f"{model_name:<20} {metrics.get('precision_macro', 0):<18.4f} "
              f"{metrics.get('recall_macro', 0):<18.4f} {metrics.get('f1_macro', 0):<18.4f}")
    print("="*60)
    
    print("\n训练完成！")
    print(f"模型已保存到 {config.Config.MODEL_DIR} 目录")


if __name__ == "__main__":
    main()