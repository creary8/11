"""
Streamlit Web界面：多标签文本分类系统展示
主入口文件
"""
import streamlit as st
import matplotlib.pyplot as plt

# 设置matplotlib使用英文，避免中文显示问题
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# 导入UI模块
from ui.config import setup_page_config, get_custom_css
from ui.pages import (
    show_introduction,
    show_prediction,
    show_training,
    show_comparison,
    show_about
)

# 设置页面配置
setup_page_config()

# 应用自定义CSS样式
st.markdown(get_custom_css(), unsafe_allow_html=True)


def main():
    """主函数"""
    # 标题
    st.markdown('<h1 class="main-header">基于CNN的多标签文本分类系统</h1>', unsafe_allow_html=True)
    
    # 侧边栏
    st.sidebar.title("导航菜单")
    page = st.sidebar.radio(
        "选择功能",
        ["系统介绍", "文本预测", "模型训练", "性能对比", "关于"]
    )
    
    # 路由到对应页面
    if page == "系统介绍":
        show_introduction()
    elif page == "文本预测":
        show_prediction()
    elif page == "模型训练":
        show_training()
    elif page == "性能对比":
        show_comparison()
    elif page == "关于":
        show_about()


if __name__ == "__main__":
    main()
