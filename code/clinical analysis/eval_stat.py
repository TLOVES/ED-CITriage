import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 文件路径
file1_path = '/data/sunjing/ed_zju/eval_results/性能评估/hosp_汇总结果1.csv'
file2_path = '/data/sunjing/ed_zju/eval_results/性能评估/model4_汇总结果1.csv'

# 读取CSV文件
df1 = pd.read_csv(file1_path)
df2 = pd.read_csv(file2_path)
print("文件读取成功！")
print(f"文件1形状: {df1.shape}")
print(f"文件2形状: {df2.shape}")
print("\n文件1前几行:")
print(df1.head())
print("\n文件2前几行:")
print(df2.head())

print("\n" + "="*60)
print("文件1列名和数据类型:")
print(df1.dtypes)
print("\n文件2列名和数据类型:")
print(df2.dtypes)
print("="*60)

# 定义执行配对T检验的函数
def perform_paired_ttest(data1, data2, group_name):
    """
    执行配对T检验并返回结果
    
    参数:
    data1: 第一组数据
    data2: 第二组数据
    group_name: 数据组名称
    
    返回:
    dict: 包含检验结果的字典
    """
    # 确保数据是数值类型
    data1 = pd.to_numeric(data1, errors='coerce')
    data2 = pd.to_numeric(data2, errors='coerce')
    
    # 移除NaN值
    valid_indices = ~(np.isnan(data1) | np.isnan(data2))
    data1_clean = data1[valid_indices]
    data2_clean = data2[valid_indices]
    
    if len(data1_clean) == 0 or len(data2_clean) == 0:
        print(f"警告: {group_name} 组无有效数据")
        return None
    
    # 确保数据长度相同
    if len(data1_clean) != len(data2_clean):
        print(f"警告: {group_name} 组数据长度不一致 ({len(data1_clean)} vs {len(data2_clean)})")
        return None
    
    # 计算描述性统计
    mean1 = np.mean(data1_clean)
    mean2 = np.mean(data2_clean)
    std1 = np.std(data1_clean, ddof=1)  # 样本标准差
    std2 = np.std(data2_clean, ddof=1)
    
    # 执行配对T检验
    t_stat, p_value = stats.ttest_rel(data1_clean, data2_clean)
    
    # 计算差异
    diff = [d1 - d2 for d1, d2 in zip(data1_clean, data2_clean)]
    mean_diff = np.mean(diff)
    std_diff = np.std(diff, ddof=1)
    
    # 计算95%置信区间
    n = len(diff)
    se = std_diff / np.sqrt(n)  # 标准误
    ci_low = mean_diff - 1.96 * se
    ci_high = mean_diff + 1.96 * se
    
    # 判断是否有显著性差异
    alpha = 0.05
    significant = p_value < alpha
    
    return {
        'group': group_name,
        'n_pairs': n,
        'mean1': mean1,
        'mean2': mean2,
        'std1': std1,
        'std2': std2,
        'mean_diff': mean_diff,
        'std_diff': std_diff,
        't_statistic': t_stat,
        'p_value': p_value,
        'significant': significant,
        'ci_low': ci_low,
        'ci_high': ci_high
    }

# 提取各组数据并执行检验
results = []

# 先定义列名
a_cols = [f'A{i}' for i in range(1, 6)]
b_cols = [f'B{i}' for i in range(1, 6)]
c_cols = [f'C{i}' for i in range(1, 6)]

# 检查列是否存在
print("\n检查列名...")
all_cols = a_cols + b_cols + c_cols
missing_in_df1 = [col for col in all_cols if col not in df1.columns]
missing_in_df2 = [col for col in all_cols if col not in df2.columns]

if missing_in_df1:
    print(f"文件1中缺少的列: {missing_in_df1}")
    print(f"文件1实际列名: {list(df1.columns)}")

if missing_in_df2:
    print(f"文件2中缺少的列: {missing_in_df2}")
    print(f"文件2实际列名: {list(df2.columns)}")

# 如果列名不存在，尝试查看实际列名模式
if missing_in_df1 or missing_in_df2:
    print("\n尝试查找可能的列名...")
    print("文件1中以'A'开头的列:", [col for col in df1.columns if col.startswith('A')])
    print("文件1中以'B'开头的列:", [col for col in df1.columns if col.startswith('B')])
    print("文件1中以'C'开头的列:", [col for col in df1.columns if col.startswith('C')])
    print("文件2中以'A'开头的列:", [col for col in df2.columns if col.startswith('A')])
    print("文件2中以'B'开头的列:", [col for col in df2.columns if col.startswith('B')])
    print("文件2中以'C'开头的列:", [col for col in df2.columns if col.startswith('C')])
    
    # 尝试自动识别列名
    def find_column_pattern(df, prefix):
        pattern_cols = []
        for i in range(1, 6):
            col_name = f"{prefix}{i}"
            if col_name in df.columns:
                pattern_cols.append(col_name)
            else:
                # 尝试其他可能的格式
                possible_names = [f"{prefix}_{i}", f"{prefix}.{i}", f"{prefix} {i}", f"{prefix}({i})"]
                for name in possible_names:
                    if name in df.columns:
                        pattern_cols.append(name)
                        break
        return pattern_cols
    
    a_cols = find_column_pattern(df1, 'A')
    b_cols = find_column_pattern(df1, 'B')
    c_cols = find_column_pattern(df1, 'C')
    
    print(f"\n使用自动识别的列名:")
    print(f"A列: {a_cols}")
    print(f"B列: {b_cols}")
    print(f"C列: {c_cols}")

# A组数据
print("\n" + "="*60)
print("A组数据配对T检验结果")
print("="*60)

try:
    # 提取A1-A5列
    a1_data = []
    a2_data = []
    
    for col in a_cols:
        if col in df1.columns and col in df2.columns:
            a1_data.extend(df1[col].values)
            a2_data.extend(df2[col].values)
        else:
            print(f"警告: 列 {col} 在其中一个文件中不存在")
    
    print(f"文件1 A组数据: {a1_data}")
    print(f"文件2 A组数据: {a2_data}")
    
    a_result = perform_paired_ttest(a1_data, a2_data, 'A组')
    if a_result:
        results.append(a_result)
        print(f"样本对数: {a_result['n_pairs']}")
        print(f"均值 (文件1): {a_result['mean1']:.4f}")
        print(f"均值 (文件2): {a_result['mean2']:.4f}")
        print(f"均值差异: {a_result['mean_diff']:.4f}")
        print(f"t统计量: {a_result['t_statistic']:.4f}")
        print(f"p值: {a_result['p_value']:.4f}")
        print(f"是否显著 (p<0.05): {'是' if a_result['significant'] else '否'}")
        print(f"差异的95%置信区间: [{a_result['ci_low']:.4f}, {a_result['ci_high']:.4f}]")
    else:
        print("A组数据配对T检验失败")
        
except Exception as e:
    print(f"A组数据处理出错: {e}")

# B组数据
print("\n" + "="*60)
print("B组数据配对T检验结果")
print("="*60)

try:
    # 提取B1-B5列
    b1_data = []
    b2_data = []
    
    for col in b_cols:
        if col in df1.columns and col in df2.columns:
            b1_data.extend(df1[col].values)
            b2_data.extend(df2[col].values)
        else:
            print(f"警告: 列 {col} 在其中一个文件中不存在")
    
    print(f"文件1 B组数据: {b1_data}")
    print(f"文件2 B组数据: {b2_data}")
    
    b_result = perform_paired_ttest(b1_data, b2_data, 'B组')
    if b_result:
        results.append(b_result)
        print(f"样本对数: {b_result['n_pairs']}")
        print(f"均值 (文件1): {b_result['mean1']:.4f}")
        print(f"均值 (文件2): {b_result['mean2']:.4f}")
        print(f"均值差异: {b_result['mean_diff']:.4f}")
        print(f"t统计量: {b_result['t_statistic']:.4f}")
        print(f"p值: {b_result['p_value']:.4f}")
        print(f"是否显著 (p<0.05): {'是' if b_result['significant'] else '否'}")
        print(f"差异的95%置信区间: [{b_result['ci_low']:.4f}, {b_result['ci_high']:.4f}]")
    else:
        print("B组数据配对T检验失败")
        
except Exception as e:
    print(f"B组数据处理出错: {e}")

# C组数据
print("\n" + "="*60)
print("C组数据配对T检验结果")
print("="*60)

try:
    # 提取C1-C5列
    c1_data = []
    c2_data = []
    
    for col in c_cols:
        if col in df1.columns and col in df2.columns:
            c1_data.extend(df1[col].values)
            c2_data.extend(df2[col].values)
        else:
            print(f"警告: 列 {col} 在其中一个文件中不存在")
    
    print(f"文件1 C组数据: {c1_data}")
    print(f"文件2 C组数据: {c2_data}")
    
    c_result = perform_paired_ttest(c1_data, c2_data, 'C组')
    if c_result:
        results.append(c_result)
        print(f"样本对数: {c_result['n_pairs']}")
        print(f"均值 (文件1): {c_result['mean1']:.4f}")
        print(f"均值 (文件2): {c_result['mean2']:.4f}")
        print(f"均值差异: {c_result['mean_diff']:.4f}")
        print(f"t统计量: {c_result['t_statistic']:.4f}")
        print(f"p值: {c_result['p_value']:.4f}")
        print(f"是否显著 (p<0.05): {'是' if c_result['significant'] else '否'}")
        print(f"差异的95%置信区间: [{c_result['ci_low']:.4f}, {c_result['ci_high']:.4f}]")
    else:
        print("C组数据配对T检验失败")
        
except Exception as e:
    print(f"C组数据处理出错: {e}")

# 创建结果汇总表
if results:
    print("\n" + "="*60)
    print("配对T检验结果汇总")
    print("="*60)
    
    summary_df = pd.DataFrame(results)
    
    # 选择要显示的列
    display_cols = ['group', 'n_pairs', 'mean1', 'mean2', 'mean_diff', 't_statistic', 'p_value', 'significant', 'ci_low', 'ci_high']
    display_cols = [col for col in display_cols if col in summary_df.columns]
    
    summary_display = summary_df[display_cols].copy()
    
    # 格式化数值显示
    for col in ['mean1', 'mean2', 'mean_diff', 't_statistic', 'p_value', 'ci_low', 'ci_high']:
        if col in summary_display.columns:
            if col == 'p_value':
                # p值使用科学计数法或保留4位小数
                summary_display[col] = summary_display[col].apply(lambda x: f"{x:.4e}" if x < 0.0001 else f"{x:.4f}")
            else:
                summary_display[col] = summary_display[col].apply(lambda x: f"{x:.4f}")
    
    print(summary_display.to_string(index=False))
    
    # 输出统计结论
    print("\n" + "="*60)
    print("统计结论")
    print("="*60)
    
    for result in results:
        if result['p_value'] < 0.001:
            sig_str = "p < 0.001"
        elif result['p_value'] < 0.01:
            sig_str = "p < 0.01"
        elif result['p_value'] < 0.05:
            sig_str = "p < 0.05"
        else:
            sig_str = f"p = {result['p_value']:.4f}"
        
        if result['significant']:
            conclusion = f"{result['group']}: 存在显著性差异 ({sig_str})，文件2与文件1的差异为 {result['mean_diff']:.4f} (95% CI: [{result['ci_low']:.4f}, {result['ci_high']:.4f}])"
        else:
            conclusion = f"{result['group']}: 无显著性差异 ({sig_str})，文件2与文件1的差异为 {result['mean_diff']:.4f} (95% CI: [{result['ci_low']:.4f}, {result['ci_high']:.4f}])"
        
        print(conclusion)
    
    # 将结果保存到CSV文件
    try:
        output_path = '/data/sunjing/ed_zju/eval_results/性能评估/model4配对T检验结果.csv'
        summary_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"\n详细结果已保存到: {output_path}")
    except Exception as e:
        print(f"保存结果文件时出错: {e}")
else:
    print("\n没有可用的检验结果。")