import pandas as pd
import numpy as np
import os

def calculate_scores_statistics():
    """
    计算每个评估者在每个模型、每个分级、每个指标上的均值和标准差
    每个评估者在一个模型的一个分级的一个指标上有10个分数
    """
    # 设置文件路径
    file_path = "/data/sunjing/ed_zju/eval_results/规则评估/processed_results/raw_data.csv"
    
    # 检查文件是否存在
    if not os.path.exists(file_path):
        print(f"错误：文件 {file_path} 不存在")
        return None
    
    try:
        # 读取CSV文件
        df = pd.read_csv(file_path, encoding='utf-8')
        
        # 打印数据基本信息
        print(f"数据形状: {df.shape}")
        print(f"列名: {list(df.columns)}")
        print(f"数据预览:\n{df.head()}")
        
        # 根据图片中的列名，定义相关列
        # 注意：需要根据实际CSV文件的列名进行调整
        # 假设列名如下：
        # 'model', 'file_index', 'grade', 'group', '准确性', '安全性', '可解释性', '可操作性'
        
        # 检查必要的列是否存在
        required_columns = ['model', 'file_index', 'grade', 'Group', '准确性', '安全性', '可解释性', '可操作性']
        
        # 如果列名不同，可能需要根据实际情况调整
        # 这里尝试查找相似的列名
        actual_columns = list(df.columns)
        column_mapping = {}
        
        for req_col in required_columns:
            found = False
            for actual_col in actual_columns:
                if req_col in actual_col:
                    column_mapping[req_col] = actual_col
                    found = True
                    break
            
            if not found:
                print(f"警告：未找到列 '{req_col}'，请检查数据列名")
                print(f"实际列名: {actual_columns}")
                # 如果找不到，使用默认值
                column_mapping[req_col] = req_col
        
        # 重命名列，使用标准化的名称
        df_renamed = df.rename(columns={v: k for k, v in column_mapping.items()})
        
        # 确保数据类型正确
        df_renamed['model'] = df_renamed['model'].astype(str)
        df_renamed['file_index'] = df_renamed['file_index'].astype(int)
        df_renamed['grade'] = df_renamed['grade'].astype(int)
        df_renamed['Group'] = df_renamed['Group'].astype(str)
        
        # 定义指标列
        metrics = ['准确性', '安全性', '可解释性', '可操作性']
        
        # 确保指标列是数值类型
        for metric in metrics:
            if metric in df_renamed.columns:
                df_renamed[metric] = pd.to_numeric(df_renamed[metric], errors='coerce')
            else:
                print(f"警告：指标列 '{metric}' 不存在")
        
        # 检查每个评估者每个模型每个分级每个指标的分数数量
        print("\n检查每个分组的记录数量:")
        group_counts = df_renamed.groupby(['model', 'file_index', 'Group', 'grade']).size().reset_index(name='count')
        print(group_counts.head(10))
        
        # 计算每个评估者在每个模型每个分级每个指标的均值和标准差
        results = []
        
        # 获取唯一的模型、评估者、组别和分级
        models = df_renamed['model'].unique()
        file_indices = df_renamed['file_index'].unique()
        groups = df_renamed['Group'].unique()
        grades = df_renamed['grade'].unique()
        
        print(f"\n唯一模型: {models}")
        print(f"唯一评估者ID: {sorted(file_indices)}")
        print(f"唯一组别: {groups}")
        print(f"唯一分级: {sorted(grades)}")
        
        for model in models:
            for file_idx in file_indices:
                for group in groups:
                    for grade in grades:
                        # 筛选当前分组的数据
                        mask = (
                            (df_renamed['model'] == model) &
                            (df_renamed['file_index'] == file_idx) &
                            (df_renamed['Group'] == group) &
                            (df_renamed['grade'] == grade)
                        )
                        
                        subset = df_renamed[mask]
                        
                        if len(subset) > 0:
                            for metric in metrics:
                                if metric in subset.columns:
                                    scores = subset[metric].dropna().values
                                    
                                    if len(scores) > 0:
                                        # 计算均值和标准差
                                        mean_val = np.mean(scores)
                                        std_val = np.std(scores, ddof=1)  # 使用样本标准差
                                        
                                        # 获取分数数量
                                        score_count = len(scores)
                                        
                                        results.append({
                                            '模型': model,
                                            '评估者ID': file_idx,
                                            '组别': group,
                                            '规则分级': f'Grade {grade}',
                                            '指标': metric,
                                            '分数数量': score_count,
                                            '均值': round(mean_val, 2),
                                            '标准差': round(std_val, 2),
                                            '均值±标准差': f'{round(mean_val, 2)} ± {round(std_val, 2)}'
                                        })
        
        # 创建结果DataFrame
        results_df = pd.DataFrame(results)
        
        if len(results_df) == 0:
            print("错误：未找到任何数据，请检查数据格式和列名")
            return None
        
        # 重新排列列顺序
        column_order = ['模型', '评估者ID', '组别', '规则分级', '指标', '分数数量', '均值', '标准差', '均值±标准差']
        results_df = results_df[column_order]
        
        # 按照模型、组别、评估者ID、规则分级、指标排序
        results_df = results_df.sort_values(['模型', '组别', '评估者ID', '规则分级', '指标'])
        
        # 打印结果摘要
        print(f"\n计算结果摘要:")
        print(f"总记录数: {len(results_df)}")
        
        # 检查每个评估者每个指标是否有10个分数
        print("\n检查每个评估者每个指标的平均分数数量:")
        score_counts_summary = results_df.groupby(['模型', '组别', '评估者ID', '指标'])['分数数量'].mean().reset_index()
        print(score_counts_summary.head(20))
        
        # 保存结果到CSV文件
        output_path = "/data/sunjing/ed_zju/eval_results/规则评估/processed_results/scores_statistics.csv"
        results_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"\n结果已保存到: {output_path}")
        
        # 创建一个更易读的表格，类似于第二张图的格式
        # 将指标作为列，每个指标有均值和标准差两列
        pivot_df = results_df.pivot_table(
            index=['模型', '评估者ID', '组别', '规则分级'],
            columns='指标',
            values=['均值', '标准差'],
            aggfunc='first'
        )
        
        # 扁平化多级列索引
        pivot_df = pivot_df.reset_index()
        
        # 重命名列，使其更易读
        new_columns = ['模型', '评估者ID', '组别', '规则分级']
        for col in pivot_df.columns:
            if col[0] in ['均值', '标准差'] and col[1] in metrics:
                new_columns.append(f'{col[1]}_{col[0]}')
        
        pivot_df.columns = new_columns
        
        # 保存扁平化的结果
        pivot_output_path = "/data/sunjing/ed_zju/eval_results/规则评估/processed_results/scores_summary_table.csv"
        pivot_df.to_csv(pivot_output_path, index=False, encoding='utf-8-sig')
        print(f"扁平化表格已保存到: {pivot_output_path}")
        
        # 显示前20行结果作为示例
        print("\n结果预览（前20行）:")
        print(results_df.head(20).to_string())
        
        print("\n扁平化表格预览（前20行）:")
        print(pivot_df.head(20).to_string())
        
        return results_df, pivot_df
        
    except Exception as e:
        print(f"处理数据时出错: {e}")
        import traceback
        traceback.print_exc()
        return None

def calculate_group_summary():
    """
    计算每个组的汇总统计（所有评估者合并）
    """
    try:
        file_path = "/data/sunjing/ed_zju/eval_results/规则评估/processed_results/raw_data.csv"
        df = pd.read_csv(file_path, encoding='utf-8')
        
        # 重命名列（假设列名与上面相同）
        actual_columns = list(df.columns)
        column_mapping = {}
        required_columns = ['model', 'file_index', 'grade', 'Group', '准确性', '安全性', '可解释性', '可操作性']
        
        for req_col in required_columns:
            found = False
            for actual_col in actual_columns:
                if req_col in actual_col:
                    column_mapping[req_col] = actual_col
                    found = True
                    break
            if not found:
                column_mapping[req_col] = req_col
        
        df_renamed = df.rename(columns={v: k for k, v in column_mapping.items()})
        
        # 计算每个组在每个模型每个分级每个指标的均值和标准差
        group_results = []
        metrics = ['准确性', '安全性', '可解释性', '可操作性']
        
        for metric in metrics:
            if metric in df_renamed.columns:
                df_renamed[metric] = pd.to_numeric(df_renamed[metric], errors='coerce')
        
        # 按组、模型、分级分组计算
        grouped = df_renamed.groupby(['Group', 'model', 'grade'])
        
        for (group, model, grade), group_data in grouped:
            group_stats = {
                '组别': group,
                '模型': model,
                '规则分级': f'Grade {grade}',
            }
            
            for metric in metrics:
                if metric in group_data.columns:
                    scores = group_data[metric].dropna().values
                    if len(scores) > 0:
                        group_stats[f'{metric}_均值'] = round(np.mean(scores), 2)
                        group_stats[f'{metric}_标准差'] = round(np.std(scores, ddof=1), 2)
                        group_stats[f'{metric}_数量'] = len(scores)
            
            group_results.append(group_stats)
        
        group_results_df = pd.DataFrame(group_results)
        
        # 保存组汇总结果
        group_output_path = "/data/sunjing/ed_zju/eval_results/规则评估/processed_results/group_summary.csv"
        group_results_df.to_csv(group_output_path, index=False, encoding='utf-8-sig')
        print(f"\n组汇总结果已保存到: {group_output_path}")
        
        print("\n组汇总结果预览:")
        print(group_results_df.head(20).to_string())
        
        return group_results_df
        
    except Exception as e:
        print(f"计算组汇总时出错: {e}")
        return None

# 主执行部分
if __name__ == "__main__":
    print("开始计算评估者分数统计...")
    results = calculate_scores_statistics()
    
    print("\n" + "="*50)
    print("开始计算组汇总统计...")
    group_results = calculate_group_summary()
    
    print("\n计算完成！")