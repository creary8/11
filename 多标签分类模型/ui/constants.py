"""
UI常量：标签映射等常量定义
"""

# 中文标签到英文标签的映射
LABEL_TRANSLATION = {
    '娱乐': 'Entertainment',
    '医疗': 'Medical',
    '科技': 'Technology',
    '体育': 'Sports',
    '生活': 'Lifestyle',
    '文化': 'Culture',
    '商业': 'Business',
    '教育': 'Education',
    '社会': 'Society',
    '环保': 'Environment',
    '金融': 'Finance',
    '旅游': 'Travel',
    '政治': 'Politics',
    '军事': 'Military',
    '法律': 'Law',
    '艺术': 'Art',
    '历史': 'History',
    '地理': 'Geography',
    '科学': 'Science',
    '健康': 'Health',
    '美食': 'Food',
    '时尚': 'Fashion',
    '汽车': 'Automotive',
    '房产': 'Real Estate',
    '游戏': 'Gaming',
    '音乐': 'Music',
    '电影': 'Movie',
    '新闻': 'News',
    '财经': 'Finance',
    '国际': 'International'
}


def translate_labels(labels):
    """将中文标签转换为英文标签"""
    return [LABEL_TRANSLATION.get(label, label) for label in labels]
