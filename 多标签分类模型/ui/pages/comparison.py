"""
性能对比页面
"""
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os
from ui.utils import load_models


def show_comparison():
    """性能对比页面"""
    st.header("📊 性能对比")
    
    models = load_models()
    
    if models is None:
        st.warning("⚠️ 模型未训练，请先训练模型。")
        return
    
    # 加载所有模型的评估结果（统一在测试集上评估）
    all_metrics = {}
    metrics_path = 'models/all_models_metrics.pkl'
    
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, 'rb') as f:
                all_metrics = pickle.load(f)
            st.success("✅ 已加载真实的模型评估结果（测试集）")
        except Exception as e:
            st.warning(f"⚠️ 加载评估结果失败: {str(e)}")
            all_metrics = {}
    else:
        st.info("""
        💡 **提示**：请先运行 `python train.py` 训练模型，训练完成后会自动生成评估结果。
        当前显示的是示例数据。
        """)
    
    # 构建对比数据
    comparison_data = {
        'Model': [],
        'Precision(macro)': [],
        'Recall(macro)': [],
        'F1(macro)': [],
        'F1(micro)': [],
        'Hamming Loss': []
    }
    
    # 如果有实际评估结果，使用真实数据
    if all_metrics:
        for model_name, metrics in all_metrics.items():
            comparison_data['Model'].append(model_name)
            comparison_data['Precision(macro)'].append(metrics.get('precision_macro', 0))
            comparison_data['Recall(macro)'].append(metrics.get('recall_macro', 0))
            comparison_data['F1(macro)'].append(metrics.get('f1_macro', 0))
            comparison_data['F1(micro)'].append(metrics.get('f1_micro', 0))
            comparison_data['Hamming Loss'].append(metrics.get('hamming_loss', 0))
    else:
        # 使用示例数据
        comparison_data = {
            'Model': ['CNN Multi-label', 'CNN Single-label', 'Random Forest', 'SVM'],
            'Precision(macro)': [0.85, 0.78, 0.72, 0.75],
            'Recall(macro)': [0.83, 0.76, 0.70, 0.73],
            'F1(macro)': [0.84, 0.77, 0.71, 0.74],
            'F1(micro)': [0.86, 0.79, 0.73, 0.76],
            'Hamming Loss': [0.15, 0.22, 0.28, 0.25]
        }
    
    df = pd.DataFrame(comparison_data)
    st.subheader("Model Performance Comparison Table")
    st.dataframe(df, use_container_width=True)
    
    # 可视化对比
    st.subheader("Performance Comparison Charts")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    metrics_list = ['Precision(macro)', 'Recall(macro)', 'F1(macro)', 'F1(micro)', 'Hamming Loss']
    metric_titles = ['Precision (macro)', 'Recall (macro)', 'F1 Score (macro)', 'F1 Score (micro)', 'Hamming Loss']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for idx, (metric, title) in enumerate(zip(metrics_list, metric_titles)):
        row = idx // 3
        col = idx % 3
        ax = axes[row, col]
        
        if metric == 'Hamming Loss':
            # Hamming Loss越小越好
            ax.bar(df['Model'], df[metric], color=colors[:len(df)])
            ax.set_title(f'{title} (Lower is Better)')
        else:
            ax.bar(df['Model'], df[metric], color=colors[:len(df)])
            ax.set_title(title)
            ax.set_ylim(0, 1)
        
        ax.set_ylabel('Score')
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # 添加说明
    st.markdown("""
    ### 指标说明
    
    - **精确率(macro)**：所有标签精确率的宏平均
    - **召回率(macro)**：所有标签召回率的宏平均
    - **F1值(macro)**：所有标签F1值的宏平均
    - **F1值(micro)**：所有标签F1值的微平均
    - **Hamming Loss**：预测错误的标签比例（越小越好）
    """)
