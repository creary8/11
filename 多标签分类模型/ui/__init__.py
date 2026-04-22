"""
UI模块：Web界面相关功能
"""
from ui.config import setup_page_config, get_custom_css
from ui.constants import LABEL_TRANSLATION, translate_labels
from ui.utils import load_models, predict_cnn_multi_label, predict_cnn_single_label

__all__ = [
    'setup_page_config',
    'get_custom_css',
    'LABEL_TRANSLATION',
    'translate_labels',
    'load_models',
    'predict_cnn_multi_label',
    'predict_cnn_single_label',
]
