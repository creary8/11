"""
模型训练页面
"""
import streamlit as st
import os


def show_training():
    """模型训练页面"""
    st.header("🚀 模型训练")
    
    st.info("""
    💡 **提示**：点击下方按钮开始训练模型。训练过程可能需要几分钟时间。
    训练完成后，模型将自动保存，可以在'文本预测'页面使用。
    
    ⚠️ **注意**：训练过程中请勿关闭浏览器，训练完成后会自动刷新模型。
    """)
    
    # 检查是否已有模型
    if os.path.exists('models/processor.pkl'):
        st.success("✅ 检测到已有训练好的模型")
        if st.button("重新训练模型"):
            st.warning("将覆盖现有模型，是否继续？")
    else:
        st.warning("⚠️ 未检测到训练好的模型，请先训练模型")
    
    # 训练参数配置
    with st.expander("训练参数配置（可选）", expanded=False):
        st.markdown("""
        当前使用默认配置，如需修改请编辑 `config.py` 文件。
        
        - **训练轮数**：10
        - **批次大小**：32
        - **学习率**：0.001
        - **训练样本数**：2000
        """)
    
    if st.button("🚀 开始训练模型", type="primary", use_container_width=True):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        status_text.text("正在启动训练...")
        progress_bar.progress(10)
        
        try:
            # 直接调用训练函数而不是使用subprocess
            # 这样可以更好地显示进度
            st.info("""
            **训练说明**：
            
            由于训练过程较长，建议在命令行中运行：
            
            ```bash
            python train.py
            ```
            
            训练完成后，刷新此页面即可在'文本预测'页面使用模型。
            """)
            
            # 或者提供直接训练的选项
            if st.button("在后台运行训练（推荐）"):
                import subprocess
                import sys
                
                status_text.text("正在启动训练进程...")
                progress_bar.progress(20)
                
                # 在后台运行训练
                process = subprocess.Popen(
                    [sys.executable, "train.py"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True
                )
                
                status_text.text("训练已在后台启动，请查看终端输出获取训练进度...")
                progress_bar.progress(50)
                
                st.success("""
                ✅ 训练进程已启动！
                
                请查看命令行窗口查看训练进度。
                训练完成后，刷新此页面即可使用新训练的模型。
                """)
                
        except Exception as e:
            st.error(f"训练出错：{str(e)}")
            st.info("""
            **建议**：请在命令行中直接运行训练脚本：
            
            ```bash
            python train.py
            ```
            """)
