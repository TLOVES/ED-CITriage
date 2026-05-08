import pandas as pd
import numpy as np

# 读取CSV文件
file_path = "/data/sunjing/ed_zju/eval_results/性能评估/model4_汇总结果1.csv"

# 尝试不同编码读取
try:
    df = pd.read_csv(file_path, encoding='gbk')
except:
    try:
        df = pd.read_csv(file_path, encoding='utf-8')
    except:
        df = pd.read_csv(file_path, encoding='utf-8-sig')

print(f"数据形状: {df.shape}")
print(f"列名: {df.columns.tolist()[:20]}")  # 只显示前20个列名

# 根据图片，我们需要这些列：序号、A1-A5、B1-B5、C1-C5、预检分级
# 确保列名正确
if '预检分级' not in df.columns:
    # 尝试查找标签列
    for col in df.columns:
        if '预检' in str(col) or '分级' in str(col):
            df = df.rename(columns={col: '预检分级'})
            print(f"已将列 '{col}' 重命名为 '预检分级'")
            break

# 获取所有模型列（排除序号和预检分级）
model_columns = []
for col in df.columns:
    if col not in ['序号', '预检分级'] and not col.startswith('Unnamed'):
        model_columns.append(col)

print(f"\n识别到 {len(model_columns)} 个模型列:")
print(model_columns)

# 确保数据是数值类型
for col in model_columns + ['预检分级']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# 计算每个模型列的准确率
accuracy_results = {}

print("\n" + "="*60)
print("各列准确率计算:")
print("="*60)

for col in model_columns:
    # 创建有效掩码
    valid_mask = df[col].notna() & df['预检分级'].notna()
    valid_count = valid_mask.sum()
    
    if valid_count > 0:
        # 计算准确率
        correct_count = (df.loc[valid_mask, col] == df.loc[valid_mask, '预检分级']).sum()
        accuracy = correct_count / valid_count
        
        accuracy_results[col] = accuracy
        
        # 输出详细信息
        print(f"{col}:")
        print(f"  有效样本数: {valid_count}/{len(df)}")
        print(f"  正确数: {correct_count}")
        print(f"  准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print("-" * 40)
    else:
        accuracy_results[col] = np.nan
        print(f"{col}: 无有效数据")

# 按A、B、C分组计算统计信息
print("\n" + "="*60)
print("分组统计结果:")
print("="*60)

# 定义分组
groups = {
    'A组': [col for col in model_columns if col.startswith('A')],
    'B组': [col for col in model_columns if col.startswith('B')],
    'C组': [col for col in model_columns if col.startswith('C')]
}

# 计算每个组的统计信息
group_stats = []

for group_name, cols in groups.items():
    if cols:
        # 获取该组所有准确率
        acc_values = [accuracy_results[col] for col in cols if not np.isnan(accuracy_results[col])]
        
        if acc_values:
            arr = np.array(acc_values)
            
            stats = {
                '组别': group_name,
                '列数': len(cols),
                '准确率列表': [round(x, 4) for x in acc_values],
                '均值': round(float(np.mean(arr)), 4),
                '标准差': round(float(np.std(arr, ddof=1)), 4),  # 使用样本标准差
                '最小值': round(float(np.min(arr)), 4),
                '最大值': round(float(np.max(arr)), 4),
                '中位数': round(float(np.median(arr)), 4),
                'Q1': round(float(np.percentile(arr, 25)), 4),
                'Q3': round(float(np.percentile(arr, 75)), 4)
            }
            
            group_stats.append(stats)
            
            # 输出该组统计信息
            print(f"\n{group_name}:")
            print(f"  包含列: {cols}")
            print(f"  准确率列表: {[f'{x:.4f}' for x in acc_values]}")
            print(f"  均值 ± 标准差: {stats['均值']:.4f} ± {stats['标准差']:.4f}")
            print(f"  范围: [{stats['最小值']:.4f}, {stats['最大值']:.4f}]")
            print(f"  中位数: {stats['中位数']:.4f}")
            print(f"  四分位距: [{stats['Q1']:.4f}, {stats['Q3']:.4f}]")
        else:
            print(f"\n{group_name}: 无有效准确率数据")
    else:
        print(f"\n{group_name}: 无相关列")

# 保存详细结果
print("\n" + "="*60)
print("保存结果文件:")
print("="*60)

# 1. 保存各列详细准确率
detailed_df = pd.DataFrame({
    '模型列': list(accuracy_results.keys()),
    '组别': [col[0] + '组' for col in accuracy_results.keys()],
    '准确率': [accuracy_results[col] for col in accuracy_results.keys()]
})
detailed_df = detailed_df.sort_values(['组别', '准确率'], ascending=[True, False])

detailed_file = "/data/sunjing/ed_zju/eval_results/性能评估/结果/model2_准确率详细结果.csv"
detailed_df.to_csv(detailed_file, index=False, encoding='utf-8-sig')
print(f"1. 各列详细准确率已保存至: {detailed_file}")

# 2. 保存分组统计结果
if group_stats:
    group_stats_df = pd.DataFrame(group_stats)
    # group_stats_file = "分组统计结果.csv"
    # group_stats_df.to_csv(group_stats_file, index=False, encoding='utf-8-sig')
    # print(f"2. 分组统计结果已保存至: {group_stats_file}")

# 3. 保存汇总报告
with open("准确率分析报告.txt", "w", encoding="utf-8") as f:
    f.write("准确率分析报告\n")
    f.write("="*50 + "\n")
    f.write(f"分析时间: {pd.Timestamp.now()}\n")
    f.write(f"总样本数: {len(df)}\n")
    f.write(f"模型列数: {len(model_columns)}\n\n")
    
    f.write("各列准确率:\n")
    for col, acc in accuracy_results.items():
        f.write(f"  {col}: {acc:.4f} ({acc*100:.2f}%)\n")
    
    f.write("\n分组统计:\n")
    for stats in group_stats:
        f.write(f"\n{stats['组别']}:\n")
        f.write(f"  列数: {stats['列数']}\n")
        f.write(f"  准确率: {stats['准确率列表']}\n")
        f.write(f"  均值: {stats['均值']:.4f}\n")
        f.write(f"  标准差: {stats['标准差']:.4f}\n")
        f.write(f"  范围: [{stats['最小值']:.4f}, {stats['最大值']:.4f}]\n")

print(f"3. 详细分析报告已保存至: 准确率分析报告.txt")

# 显示前几行数据验证
print("\n" + "="*60)
print("数据验证:")
print("="*60)
print("前5行数据预览:")
print(df[['序号'] + model_columns[:3] + ['预检分级']].head())

print("\n基本统计信息:")
print(f"预检分级 - 唯一值: {sorted(df['预检分级'].dropna().unique())}")
print(f"预检分级 - 值计数:\n{df['预检分级'].value_counts().sort_index()}")

# 计算总体统计
all_acc = [acc for acc in accuracy_results.values() if not np.isnan(acc)]
if all_acc:
    all_acc_arr = np.array(all_acc)
    print("\n" + "="*60)
    print("总体统计:")
    print("="*60)
    print(f"总体准确率均值: {all_acc_arr.mean():.4f}")
    print(f"总体准确率标准差: {all_acc_arr.std(ddof=1):.4f}")
    print(f"总体准确率范围: [{all_acc_arr.min():.4f}, {all_acc_arr.max():.4f}]")
    print(f"总体准确率中位数: {np.median(all_acc_arr):.4f}")