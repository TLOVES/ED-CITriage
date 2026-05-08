import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv('/home/zju/sunjing/python/all_3/result/llm/test400_pred_qwen3.csv')
# 查看数据列名，确认列名
print("数据列名：")
print(df.columns.tolist())

actual_column = '预检分级'  # 实际标签列
predicted_column = '预测分级'  # 预测标签列

# 提取两列数据
y_true = df[actual_column]
y_pred = df[predicted_column]

# 检查是否有缺失值
print(f"\n实际标签缺失值数量: {y_true.isnull().sum()}")
print(f"预测标签缺失值数量: {y_pred.isnull().sum()}")

# 如果有缺失值，可以选择删除或填充
# 这里选择删除缺失值
if y_true.isnull().any() or y_pred.isnull().any():
    df_clean = df[[actual_column, predicted_column]].dropna()
    y_true = df_clean[actual_column]
    y_pred = df_clean[predicted_column]
    print(f"删除缺失值后数据量: {len(y_true)}")

# 获取所有类别
unique_classes = sorted(set(y_true.unique()) | set(y_pred.unique()))
print(f"\n所有类别: {unique_classes}")

# 1. 计算准确率
accuracy = accuracy_score(y_true, y_pred)
print(f"\n1. 准确率 (Accuracy): {accuracy:.4f}")

# 2. 计算精准度、召回率、F1分数
print("\n2. 分类报告:")
print("=" * 50)
print(classification_report(y_true, y_pred, target_names=[str(c) for c in unique_classes]))

# 3. 计算混淆矩阵
print("\n5. 混淆矩阵:")
print("=" * 50)
cm = confusion_matrix(y_true, y_pred, labels=unique_classes)
print("混淆矩阵 (原始值):")
print(cm)

# 转换为百分比形式
cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
print("\n混淆矩阵 (百分比%):")
for i in range(len(unique_classes)):
    row = [f"{val:.1f}%" for val in cm_percent[i]]
    print(f"类别 {unique_classes[i]}: {row}")

# 计算特异性函数
def calculate_specificity(conf_matrix, class_index):
    """
    计算特定类别的特异性
    :param conf_matrix: 混淆矩阵
    :param class_index: 类别索引
    :return: 特异性
    """
    # 计算真阴性(TN)：所有既不是该类实际值也不是该类预测值的样本
    tn = 0
    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            if i != class_index and j != class_index:
                tn += conf_matrix[i, j]
    
    # 计算假阳性(FP)：实际不是该类但预测为类的样本
    fp = 0
    for i in range(conf_matrix.shape[0]):
        if i != class_index:
            fp += conf_matrix[i, class_index]
    
    # 特异性 = TN / (TN + FP)
    if tn + fp > 0:
        specificity = tn / (tn + fp)
    else:
        specificity = 0.0
    
    return specificity

specificity_per_class = []
for i, cls in enumerate(unique_classes):
    specificity = calculate_specificity(cm, i)
    specificity_per_class.append(specificity)

# 计算各类别的指标
precision_per_class = precision_score(y_true, y_pred, average=None, labels=unique_classes)
recall_per_class = recall_score(y_true, y_pred, average=None, labels=unique_classes)
f1_per_class = f1_score(y_true, y_pred, average=None, labels=unique_classes)

print("\n4. 各类别详细指标:")
print("=" * 50)
for i, cls in enumerate(unique_classes):
    print(f"类别 {cls}:")
    print(f"  精准度 (Precision): {precision_per_class[i]:.4f}")
    print(f"  召回率 (Recall/Sensitivity): {recall_per_class[i]:.4f}")
    print(f"  特异性 (Specificity): {specificity_per_class[i]:.4f}")
    print(f"  F1分数: {f1_per_class[i]:.4f}")
    print("-" * 30)

# 计算平均特异性
specificity_macro = np.mean(specificity_per_class)
# 加权平均特异性
class_counts = np.array([(y_true == cls).sum() for cls in unique_classes])
total_samples = len(y_true)
specificity_weighted = np.sum(specificity_per_class * (total_samples - class_counts) / (total_samples * (len(unique_classes) - 1)))
# 计算宏平均和加权平均
precision_macro = precision_score(y_true, y_pred, average='macro')
recall_macro = recall_score(y_true, y_pred, average='macro')
f1_macro = f1_score(y_true, y_pred, average='macro')

precision_weighted = precision_score(y_true, y_pred, average='weighted')
recall_weighted = recall_score(y_true, y_pred, average='weighted')
f1_weighted = f1_score(y_true, y_pred, average='weighted')

print("\n4. 平均指标:")
print("=" * 50)
print("宏平均 (Macro Average):")
print(f"  精准度: {precision_macro:.4f}")
print(f"  召回率: {recall_macro:.4f}")
print(f"  F1分数: {f1_macro:.4f}")
print("\n加权平均 (Weighted Average):")
print(f"  精准度: {precision_weighted:.4f}")
print(f"  召回率: {recall_weighted:.4f}")
print(f"  F1分数: {f1_weighted:.4f}")

# 计算综合指标
print("\n6. 综合指标:")
print("=" * 50)

# 计算几何平均（G-Mean）：召回率和特异性的几何平均
gmean_per_class = []
for i in range(len(unique_classes)):
    gmean = np.sqrt(recall_per_class[i] * specificity_per_class[i])
    gmean_per_class.append(gmean)
    print(f"类别 {unique_classes[i]} 的G-Mean: {gmean:.4f}")

gmean_macro = np.mean(gmean_per_class)
print(f"\n宏平均G-Mean: {gmean_macro:.4f}")

# 计算平衡准确率
balanced_accuracy = (recall_macro + specificity_macro) / 2
print(f"平衡准确率: {balanced_accuracy:.4f}")

# 可视化混淆矩阵
def plot_confusion_matrix(cm, classes, title='混淆矩阵'):
    """
    绘制混淆矩阵的热力图
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title(title, fontsize=16)
    plt.xlabel('预测标签', fontsize=14)
    plt.ylabel('实际标签', fontsize=14)
    plt.tight_layout()
    plt.show()

# 绘制混淆矩阵
plot_confusion_matrix(cm, [str(c) for c in unique_classes])

def save_results_to_csv(y_true, y_pred, unique_classes, precision_per_class, recall_per_class, 
                        specificity_per_class, f1_per_class, filename='classification_results.csv'):
    """
    将分类结果保存到CSV文件
    """
    # 保存每个样本的预测结果
    sample_results = pd.DataFrame({
        '实际标签': y_true,
        '预测标签': y_pred,
        '预测正确': y_true == y_pred
    })
    
    # 保存指标汇总
    metrics_summary = pd.DataFrame({
        '类别': unique_classes,
        '精准度': precision_per_class,
        '召回率': recall_per_class,
        '特异性': specificity_per_class,
        'F1分数': f1_per_class
    })
    
    # 保存整体指标
    overall_metrics = pd.DataFrame({
        '指标': ['准确率', '宏平均精准度', '宏平均召回率', '宏平均特异性', '宏平均F1',
                '加权平均精准度', '加权平均召回率', '加权平均特异性', '加权平均F1',
                '平衡准确率'],
        '值': [accuracy, precision_macro, recall_macro, specificity_macro, f1_macro,
              precision_weighted, recall_weighted, specificity_weighted, f1_weighted,
              balanced_accuracy]
    })
    
    # 保存混淆矩阵
    cm_df = pd.DataFrame(cm, 
                         index=[f'实际_{c}' for c in unique_classes],
                         columns=[f'预测_{c}' for c in unique_classes])
    
    # 保存到同一个Excel文件的不同sheet
    with pd.ExcelWriter(filename.replace('.csv', '.xlsx')) as writer:
        sample_results.to_excel(writer, sheet_name='样本预测结果', index=False)
        metrics_summary.to_excel(writer, sheet_name='各类别指标', index=False)
        overall_metrics.to_excel(writer, sheet_name='总体指标', index=False)
        cm_df.to_excel(writer, sheet_name='混淆矩阵')
        
    print(f"\n结果已保存到: {filename.replace('.csv', '.xlsx')}")

保存结果
save_results_to_csv(y_true, y_pred, unique_classes, precision_per_class, recall_per_class,
                    specificity_per_class, f1_per_class, 
                    '/home/zju/sunjing/python/all_3/result/llm/eval/400/classification_400_CITqwen3.csv')

print("\n7. 统计分析:")
print("=" * 50)
print("实际标签分布:")
actual_dist = y_true.value_counts().sort_index()
for cls, count in actual_dist.items():
    print(f"  类别 {cls}: {count} 个样本 ({count/len(y_true)*100:.1f}%)")

print("\n预测标签分布:")
pred_dist = y_pred.value_counts().sort_index()
for cls, count in pred_dist.items():
    print(f"  类别 {cls}: {count} 个样本 ({count/len(y_pred)*100:.1f}%)")

# 计算每个类别的准确率
print("\n各类别准确率:")
for cls in unique_classes:
    cls_mask = y_true == cls
    if cls_mask.sum() > 0:
        cls_accuracy = (y_true[cls_mask] == y_pred[cls_mask]).mean()
        print(f"  类别 {cls}: {cls_accuracy:.4f} ({cls_mask.sum()}个样本)")

# 输出混淆矩阵的百分比形式
print("\n8. 混淆矩阵 (百分比%):")
print("=" * 50)
cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
for i in range(len(unique_classes)):
    row = [f"{val:.1f}%" for val in cm_percent[i]]
    print(f"实际类别 {unique_classes[i]}: {row}")