"""
UI配置：页面配置和CSS样式
"""
import streamlit as st


def setup_page_config():
    """设置Streamlit页面配置"""
    st.set_page_config(
        page_title="基于CNN的多标签文本分类系统",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )


def get_custom_css():
    """返回自定义CSS样式"""
    return """
    <style>
        .main-header {
            font-size: 2.5rem;
            font-weight: bold;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 2rem;
        }
        .metric-card {
            background-color: #f0f2f6;
            padding: 1rem;
            border-radius: 0.5rem;
            border-left: 4px solid #1f77b4;
        }
        .stButton>button {
            width: 100%;
            background-color: #1f77b4;
            color: white;
            font-weight: bold;
        }
    </style>
    """
