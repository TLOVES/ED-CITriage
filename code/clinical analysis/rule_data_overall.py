import pandas as pd
import numpy as np
import os
import glob
from pathlib import Path

def extract_evaluator_id(filename):
    """从文件名中提取评估者ID"""
    # 例如：规则评估_3_结果2.xlsx -> 提取 3
    import re
    match = re.search(r'规则评估_(\d+)_结果2\.xlsx', filename)
    if match:
        return match.group(1)
    return "unknown"

def clean_single_grade_data(df):
    """
    清理单个分级的数据：只保留每个分级的第一行有评分的数据
    
    参数：
    df: 包含一个评估者对一个模型所有数据的DataFrame
    
    返回：
    清理后的DataFrame，每个分级只保留一行
    """
    if df.empty:
        return df
    
    # 识别评分列
    score_columns = ['完整性', '安全性', '解释性', '可操作性', '综合得分']
    available_score_cols = [col for col in score_columns if col in df.columns]
    
    if not available_score_cols:
        return df
    
    # 按规则分级分组
    cleaned_data = []
    
    for grade, group in df.groupby('规则分级'):
        # 找出该分组中有评分的行（任一评分列不为空）
        scored_rows = group.dropna(subset=available_score_cols, how='all')
        
        if not scored_rows.empty:
            # 取第一行有评分的行
            first_scored_row = scored_rows.iloc[0:1]
            cleaned_data.append(first_scored_row)
        else:
            # 如果没有有评分的行，取第一行
            first_row = group.iloc[0:1]
            cleaned_data.append(first_row)
    
    if cleaned_data:
        result_df = pd.concat(cleaned_data, ignore_index=True)
    else:
        result_df = df.copy()
    
    return result_df

def process_single_evaluator_file(file_path, evaluator_id, group):
    """
    处理单个评估者的Excel文件，读取所有4个模型的数据
    
    参数：
    file_path: Excel文件路径
    evaluator_id: 评估者ID
    group: 组别（医生/护士）
    
    返回：
    字典：{模型名称: 处理后的DataFrame}
    """
    models_data = {}
    model_names = ['模型1', '模型2', '模型3', '模型4']
    
    for model_name in model_names:
        try:
            # 读取Excel表单
            df = pd.read_excel(file_path, sheet_name=model_name, header=None)
            
            # 查找表头行（假设在第3行，0-indexed为2）
            header_row = 2  # 第3行
            header = df.iloc[header_row].tolist()
            
            # 清理列名
            header = [str(col).strip() if pd.notna(col) else f'col_{i}' for i, col in enumerate(header)]
            
            # 查找所有表头行（每个分级开始的地方）
            header_indices = []
            first_header_value = header[0] if len(header) > 0 else ""
            
            # 从表头行下一行开始查找
            for idx in range(header_row + 1, len(df)):
                if idx < len(df) and len(df.iloc[idx]) > 0:
                    cell_value = str(df.iloc[idx, 0]) if pd.notna(df.iloc[idx, 0]) else ""
                    if cell_value.strip() == first_header_value.strip():
                        header_indices.append(idx)
            
            # 分割数据为不同分级
            data_chunks = []
            grade_number = 1
            
            # 第一个数据块：从表头行下一行开始
            start_idx = header_row + 1
            
            for next_header_idx in header_indices:
                if start_idx < next_header_idx:
                    chunk = df.iloc[start_idx:next_header_idx].copy()
                    chunk.columns = header
                    chunk['规则分级'] = f'Grade {grade_number}'
                    data_chunks.append(chunk)
                    grade_number += 1
                
                start_idx = next_header_idx + 1
            
            # 最后一个数据块
            if start_idx < len(df):
                chunk = df.iloc[start_idx:].copy()
                chunk.columns = header
                if not chunk.empty:
                    chunk['规则分级'] = f'Grade {grade_number}'
                    data_chunks.append(chunk)
            
            # 合并所有分级的数据
            if data_chunks:
                combined_df = pd.concat(data_chunks, ignore_index=True)
            else:
                # 如果没有找到多个表头，处理整个数据框为一个分级
                combined_df = df.iloc[header_row+1:].copy()
                combined_df.columns = header
                combined_df['规则分级'] = 'Grade 1'
            
            # 重命名列，确保列名一致
            column_mapping = {}
            for col in combined_df.columns:
                col_str = str(col)
                if '完整性' in col_str:
                    column_mapping[col] = '完整性'
                elif '安全性' in col_str:
                    column_mapping[col] = '安全性'
                elif '可解释性' in col_str or '解释性' in col_str:
                    column_mapping[col] = '解释性'
                elif '可操作性' in col_str:
                    column_mapping[col] = '可操作性'
            
            # 应用列名映射
            combined_df = combined_df.rename(columns=column_mapping)
            
            # 添加必要的列
            combined_df['模型'] = model_name
            combined_df['评估者ID'] = evaluator_id
            combined_df['组别'] = group
            
            # 清理每个分级的数据，只保留第一行有评分的数据
            cleaned_df = clean_single_grade_data(combined_df)
            
            # 重新排列列顺序
            desired_columns = ['模型', '评估者ID', '组别', '规则分级', 
                              '完整性', '安全性', '解释性', '可操作性']
            
            # 只保留存在的列
            existing_columns = [col for col in desired_columns if col in cleaned_df.columns]
            cleaned_df = cleaned_df[existing_columns]
            
            # 计算综合得分（如果四个指标列都存在）
            score_cols = ['完整性', '安全性', '解释性', '可操作性']
            if all(col in cleaned_df.columns for col in score_cols):
                # 确保这些列是数值类型
                for col in score_cols:
                    cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors='coerce')
                
                cleaned_df['综合得分'] = cleaned_df[score_cols].mean(axis=1)
            
            models_data[model_name] = cleaned_df
            
        except Exception as e:
            print(f"处理文件 {file_path} 的表单 {model_name} 时出错: {e}")
            models_data[model_name] = pd.DataFrame()  # 返回空DataFrame
    
    return models_data

def batch_process_all_evaluators(base_path, output_dir):
    """
    批量处理所有评估者的数据
    
    参数：
    base_path: 基础路径，如 "/data/sunjing/ed_zju/eval_results/规则评估"
    output_dir: 输出目录
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 初始化数据结构：按模型和组别存储数据
    # data_by_model_group[模型][组别] = 该模型该组别的所有评估者数据列表
    data_by_model_group = {
        '模型1': {'医生': [], '护士': []},
        '模型2': {'医生': [], '护士': []},
        '模型3': {'医生': [], '护士': []},
        '模型4': {'医生': [], '护士': []}
    }
    
    # 处理医生组 (ID 1-6)
    doctor_group_path = os.path.join(base_path, "医生组")
    print(f"处理医生组数据，路径: {doctor_group_path}")
    
    if os.path.exists(doctor_group_path):
        # 查找所有医生组Excel文件
        doctor_files = glob.glob(os.path.join(doctor_group_path, "规则评估_*_结果2.xlsx"))
        doctor_files.sort()  # 按文件名排序
        
        for file_path in doctor_files:
            evaluator_id = extract_evaluator_id(os.path.basename(file_path))
            print(f"  处理医生 {evaluator_id}: {os.path.basename(file_path)}")
            
            try:
                # 处理单个评估者文件
                models_data = process_single_evaluator_file(file_path, evaluator_id, "医生")
                
                # 将数据按模型和组别存储
                for model_name, df in models_data.items():
                    if not df.empty and model_name in data_by_model_group:
                        data_by_model_group[model_name]["医生"].append(df)
                        
            except Exception as e:
                print(f"  处理文件 {file_path} 时出错: {e}")
    else:
        print(f"警告: 医生组路径不存在: {doctor_group_path}")
    
    # 处理护士组 (假设ID 7-12)
    nurse_group_path = os.path.join(base_path, "护士组")
    print(f"\n处理护士组数据，路径: {nurse_group_path}")
    
    if os.path.exists(nurse_group_path):
        # 查找所有护士组Excel文件
        nurse_files = glob.glob(os.path.join(nurse_group_path, "规则评估_*_结果2.xlsx"))
        nurse_files.sort()  # 按文件名排序
        
        for file_path in nurse_files:
            evaluator_id = extract_evaluator_id(os.path.basename(file_path))
            print(f"  处理护士 {evaluator_id}: {os.path.basename(file_path)}")
            
            try:
                # 处理单个评估者文件
                models_data = process_single_evaluator_file(file_path, evaluator_id, "护士")
                
                # 将数据按模型和组别存储
                for model_name, df in models_data.items():
                    if not df.empty and model_name in data_by_model_group:
                        data_by_model_group[model_name]["护士"].append(df)
                        
            except Exception as e:
                print(f"  处理文件 {file_path} 时出错: {e}")
    else:
        print(f"警告: 护士组路径不存在: {nurse_group_path}")
    
    # 合并数据并保存到Excel文件
    print("\n开始合并数据并保存...")
    
    for model_name in ['模型1', '模型2', '模型3', '模型4']:
        for group in ['医生', '护士']:
            data_list = data_by_model_group[model_name][group]
            
            if data_list:
                # 合并该模型该组别的所有评估者数据
                combined_df = pd.concat(data_list, ignore_index=True)
                
                # 按评估者ID和规则分级排序
                if '评估者ID' in combined_df.columns:
                    combined_df['评估者ID'] = pd.to_numeric(combined_df['评估者ID'], errors='coerce')
                    combined_df = combined_df.sort_values(['评估者ID', '规则分级'])
                
                # 保存到Excel文件
                output_filename = f"{model_name}_{group}所有分级处理后.xlsx"
                output_path = os.path.join(output_dir, output_filename)
                
                combined_df.to_excel(output_path, index=False)
                print(f"  已保存: {output_filename} ({len(combined_df)} 行数据)")
                
                # 同时保存CSV格式以便查看
                csv_path = os.path.join(output_dir, f"{model_name}_{group}所有分级处理后.csv")
                combined_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            else:
                print(f"  警告: {model_name} - {group} 没有数据")
    
    print(f"\n处理完成！所有文件已保存到: {output_dir}")
    
    # 生成汇总报告
    generate_summary_report(data_by_model_group, output_dir)

def generate_summary_report(data_by_model_group, output_dir):
    """生成处理结果的汇总报告"""
    report_lines = ["评估数据处理汇总报告", "="*50]
    
    for model_name in ['模型1', '模型2', '模型3', '模型4']:
        report_lines.append(f"\n{model_name}:")
        
        for group in ['医生', '护士']:
            data_list = data_by_model_group[model_name][group]
            
            if data_list:
                combined_df = pd.concat(data_list, ignore_index=True)
                num_evaluators = combined_df['评估者ID'].nunique() if '评估者ID' in combined_df.columns else 0
                num_records = len(combined_df)
                
                report_lines.append(f"  {group}组: {num_evaluators} 位评估者, {num_records} 条记录")
                
                # 统计每个分级的记录数
                if '规则分级' in combined_df.columns:
                    grade_counts = combined_df['规则分级'].value_counts().sort_index()
                    for grade, count in grade_counts.items():
                        report_lines.append(f"    {grade}: {count} 条记录")
            else:
                report_lines.append(f"  {group}组: 无数据")
    
    # 将报告保存到文件
    report_path = os.path.join(output_dir, "处理报告.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    print(f"汇总报告已保存到: {report_path}")

# 主程序
if __name__ == "__main__":
    # 设置路径
    base_path = "/data/sunjing/ed_zju/eval_results/规则评估"
    output_dir = "/data/sunjing/ed_zju/eval_results/处理结果"
    
    print("开始批量处理评估数据...")
    print(f"数据路径: {base_path}")
    print(f"输出路径: {output_dir}")
    print("-" * 50)
    
    # 执行批量处理
    batch_process_all_evaluators(base_path, output_dir)
    
    print("\n处理完成！")
    print("生成了以下文件：")
    for model in ['模型1', '模型2', '模型3', '模型4']:
        for group in ['医生', '护士']:
            print(f"  - {model}_{group}所有分级处理后.xlsx")
            print(f"  - {model}_{group}所有分级处理后.csv")
    print("  - 处理报告.txt")