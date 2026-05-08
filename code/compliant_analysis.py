import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import jieba
import re
from wordcloud import WordCloud
import os

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

def clean_complaint(text):
    """清洗主诉文本：去除标点、数字、英文和特殊字符"""
    if not isinstance(text, str):
        return ""
    # 移除标点符号和特殊字符（保留中文字符和常见症状描述符）
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z]+', ' ', text)
    # 移除数字
    text = re.sub(r'\d+', '', text)
    # 转换为小写
    return text.lower().strip()

def analyze_complaints_by_level(file_path, method_name):
    """按预检分级分析主诉分布"""
    # 读取CSV文件
    df = pd.read_csv(file_path)
    
    # 筛选分级成功的案例
    success_df = df[df['预检分级'] == df['预测分级']].copy()
    
    # 清洗主诉文本
    success_df['清洗主诉'] = success_df['主诉/症状'].apply(clean_complaint)
    
    # 按预检分级分组
    grouped = success_df.groupby('预检分级')
    
    results = {}
    
    # 为每个级别创建目录
    os.makedirs(f'results/{method_name}', exist_ok=True)
    
    for level, group in grouped:
        # 分词并统计词频
        all_complaints = ' '.join(group['清洗主诉'].tolist())
        word_list = jieba.cut(all_complaints)
        
        # 过滤停用词和单字词
        stopwords = set(['的', '了', '在', '是', '有', '和', '伴', '后', '于', '患者', '病人', '就诊'])
        filtered_words = [
            word for word in word_list 
            if len(word) > 1 and word not in stopwords
        ]
        
        # 统计高频词
        word_freq = Counter(filtered_words)
        top_words = word_freq.most_common(20)
        
        # 生成词云
        wc = WordCloud(
            font_path='SimHei.ttf',
            background_color='white',
            width=800,
            height=600
        ).generate(' '.join(filtered_words))
        
        # 保存词云
        plt.figure(figsize=(10, 6))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        plt.title(f'{method_name}方法 - {level}级患者主诉关键词云')
        # plt.savefig(f'results/{method_name}/{method_name}_{level}级_wordcloud.png', bbox_inches='tight')
        # plt.close()
        plt.show()
        
        # 保存高频词表格
        top_words_df = pd.DataFrame(top_words, columns=['关键词', '频次'])
        top_words_df.to_csv(f'results/{method_name}/{method_name}_{level}级_高频词.csv', index=False, encoding='utf_8_sig')
        
        # 保存结果
        results[level] = {
            'count': len(group),
            'top_complaints': top_words,
            'word_freq': word_freq
        }
    
    return results

def compare_level_distributions(hospital_results, optimized_results):
    """比较两种方法在不同级别的分布差异"""
    # 创建对比目录
    os.makedirs('results/对比/qwen3', exist_ok=True)
    
    # 获取所有级别
    levels = sorted(set(hospital_results.keys()) | set(optimized_results.keys()))
    
    # 创建汇总表格
    summary_data = []
    
    for level in levels:
        hospital_data = hospital_results.get(level, {'count': 0, 'top_complaints': []})
        optimized_data = optimized_results.get(level, {'count': 0, 'top_complaints': []})
        
        # 记录级别信息
        summary_data.append({
            '级别': level,
            '医院规则成功数': hospital_data['count'],
            '优化规则成功数': optimized_data['count'],
            '成功数差异': optimized_data['count'] - hospital_data['count']
        })
        
        # 比较高频词分布
        hospital_words = dict(hospital_data['top_complaints'])
        optimized_words = dict(optimized_data['top_complaints'])
        
        all_words = set(hospital_words.keys()) | set(optimized_words.keys())
        comparison = []
        
        for word in all_words:
            hospital_count = hospital_words.get(word, 0)
            optimized_count = optimized_words.get(word, 0)
            comparison.append({
                '关键词': word,
                '医院规则': hospital_count,
                '优化规则': optimized_count,
                '差异': optimized_count - hospital_count
            })
        
        # 转换为DataFrame并排序
        comparison_df = pd.DataFrame(comparison)
        comparison_df = comparison_df.sort_values('差异', ascending=False)
        
        # 保存对比结果
        comparison_df.to_csv(f'results/对比/qwen3/{level}级主诉分布对比.csv', index=False, encoding='utf_8_sig')
        
        # 绘制对比条形图（只显示前15个词）
        top_comparison = comparison_df.head(15)
        plt.figure(figsize=(8, 5))
        sns.barplot(
            x='关键词', 
            y='差异',
            data=top_comparison,
            palette=['green' if x > 0 else 'red' for x in top_comparison['差异']]
        )
        plt.title(f'{level}级患者主诉分布差异 - 优化规则 vs 医院规则')
        plt.ylabel('频次差异 (优化 - 医院)')
        plt.xticks(rotation=45)
        plt.tight_layout()
        # plt.savefig(f'results/对比/{level}级主诉分布对比.png')
        # plt.close()
        plt.show()
    
    # 保存汇总表格
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('results/对比/qwen3/分级成功汇总.csv', index=False, encoding='utf_8_sig')
    
    # 绘制成功数对比图
    plt.figure(figsize=(10, 6))
    summary_df.plot.bar(
        x='级别', 
        y=['医院规则成功数', '优化规则成功数'],
        title='各分级成功案例数量对比'
    )
    plt.ylabel('成功案例数量')
    plt.tight_layout()
    # plt.savefig('results/对比/分级成功数量对比.png')
    # plt.close()
    plt.show()
    
    return summary_df


# 1. 分析医院规则
hospital_analysis = analyze_complaints_by_level('/data/sunjing/ed_zju/data/hosp_data/jf03_hosp.csv', '医院规则')

# 2. 分析优化规则
optimized_analysis = analyze_complaints_by_level('/home/zju/sunjing/python/all_3/result/jf_test_pred_qwen3.csv', 'qwen3优化规则')

# 3. 比较两种方法
comparison_results = compare_level_distributions(hospital_analysis, optimized_analysis)

