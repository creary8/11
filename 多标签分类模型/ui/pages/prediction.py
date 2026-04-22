"""
文本预测页面
"""
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from ui.utils import load_models, predict_cnn_multi_label, predict_cnn_single_label
from ui.constants import translate_labels


def show_prediction():
    """文本预测页面"""
    st.header("🔮 文本预测")
    
    models = load_models()
    
    if models is None:
        st.warning("⚠️ 模型未训练，请先前往'模型训练'页面训练模型。")
        return
    
    processor = models['processor']
    label_classes = models['label_classes']
    
    # 输入文本
    text_input = st.text_area(
        "请输入要分类的文本：",
        height=150,
        placeholder="例如：人工智能技术在医疗领域的应用越来越广泛，可以帮助医生进行疾病诊断。"
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        threshold = st.slider("预测阈值", 0.0, 1.0, 0.5, 0.05)
    
    with col2:
        model_type = st.selectbox("选择模型", ["CNN多标签模型", "CNN单标签模型"])
    
    if st.button("开始预测", type="primary"):
        if not text_input.strip():
            st.error("请输入文本！")
            return
        
        with st.spinner("预测中..."):
            if model_type == "CNN多标签模型":
                if 'cnn_multi' in models:
                    probabilities, predictions = predict_cnn_multi_label(
                        models['cnn_multi'], processor, text_input, threshold
                    )
                    
                    st.success("预测完成！")
                    
                    # 显示预测结果
                    st.subheader("预测结果")
                    
                    # 获取预测的标签
                    predicted_labels = [label_classes[i] for i, pred in enumerate(predictions) if pred == 1]
                    
                    if predicted_labels:
                        st.markdown(f"**预测标签：** {', '.join(predicted_labels)}")
                    else:
                        st.info("未预测到任何标签（可尝试降低阈值）")
                    
                    # 显示所有标签的概率
                    st.subheader("Label Probability Distribution")
                    prob_df = pd.DataFrame({
                        'Label': label_classes,
                        'Probability': probabilities,
                        'Predicted': ['✓' if p == 1 else '' for p in predictions]
                    })
                    prob_df = prob_df.sort_values('Probability', ascending=False)
                    
                    st.dataframe(prob_df, use_container_width=True)
                    
                    # 可视化概率分布
                    _plot_probability_distribution(label_classes, probabilities, predictions, threshold)
                else:
                    st.error("CNN多标签模型未找到！")
            
            else:  # CNN单标签模型
                if 'cnn_single' in models:
                    probabilities, predicted_class = predict_cnn_single_label(
                        models['cnn_single'], processor, text_input
                    )
                    
                    st.success("预测完成！")
                    
                    # 显示预测结果
                    st.subheader("预测结果")
                    st.markdown(f"**预测标签：** {label_classes[predicted_class]}")
                    
                    # 显示所有标签的概率
                    st.subheader("Label Probability Distribution")
                    prob_df = pd.DataFrame({
                        'Label': label_classes,
                        'Probability': probabilities
                    })
                    prob_df = prob_df.sort_values('Probability', ascending=False)
                    
                    st.dataframe(prob_df, use_container_width=True)
                    
                    # 可视化概率分布
                    _plot_probability_distribution_single(label_classes, probabilities, predicted_class)
                else:
                    st.error("CNN单标签模型未找到！")


def _plot_probability_distribution(label_classes, probabilities, predictions, threshold):
    """绘制多标签概率分布图"""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#1f77b4' if p == 1 else '#d3d3d3' for p in predictions]
    # 将中文标签转换为英文标签用于图表显示
    label_classes_en = translate_labels(label_classes)
    ax.barh(range(len(label_classes)), probabilities, color=colors)
    ax.set_yticks(range(len(label_classes)))
    ax.set_yticklabels(label_classes_en)
    ax.set_xlabel('Probability')
    ax.set_title('Label Probability Distribution')
    ax.axvline(x=threshold, color='r', linestyle='--', label=f'Threshold={threshold}')
    ax.legend()
    st.pyplot(fig)


def _plot_probability_distribution_single(label_classes, probabilities, predicted_class):
    """绘制单标签概率分布图"""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#1f77b4' if i == predicted_class else '#d3d3d3' 
             for i in range(len(label_classes))]
    # 将中文标签转换为英文标签用于图表显示
    label_classes_en = translate_labels(label_classes)
    ax.barh(range(len(label_classes)), probabilities, color=colors)
    ax.set_yticks(range(len(label_classes)))
    ax.set_yticklabels(label_classes_en)
    ax.set_xlabel('Probability')
    ax.set_title('Label Probability Distribution')
    ax.legend()
    st.pyplot(fig)
