"""
页面模块：各个功能页面
"""
from ui.pages.introduction import show_introduction
from ui.pages.prediction import show_prediction
from ui.pages.training import show_training
from ui.pages.comparison import show_comparison
from ui.pages.about import show_about

__all__ = [
    'show_introduction',
    'show_prediction',
    'show_training',
    'show_comparison',
    'show_about',
]
