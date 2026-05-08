import os
import re
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class ExcelBatchProcessor:
    def __init__(self, root_path: str):
        """
        初始化批处理程序
        
        Args:
            root_path: 根目录路径，如 '/data/sunjing/ed_zju/eval_results/性能评估'
        """
        self.root_path = Path(root_path)
        self.groups = ['A组', 'B组', 'C组']
        self.numbers = ['1', '2', '3', '4', '5']
        self.file_types = ['all', 'hosp', 'model1', 'model2', 'model3', 'model4']
        
        # 文件类型到子表名称的映射
        self.sheet_name_mapping = {
            'model1': '400_pred_model1',
            'model2': '400_pred_model2',
            'model3': '400_pred_model3',
            'model4': '400_pred_model4',
            'hosp': '400_test_hosp',
            'all': 'test_400_all'
        }
        
        # 预编译正则表达式，用于匹配文件名中的分隔符（中英文短横线）
        self.pattern = re.compile(r'[-－]')
        
        # 预定义的列顺序（根据图片中的表头）
        self.column_order = ['序号', 'A1', 'A2', 'A3', 'A4', 'A5', 
                           'B1', 'B2', 'B3', 'B4', 'B5', 
                           'C1', 'C2', 'C3', 'C4', 'C5', '预检分级']  # 修改这里：'TRUE'改为'预检分级'
        
        # 标签数据
        self.true_labels = None
        self.load_true_labels()
    
    def load_true_labels(self):
        """
        加载标签文件中的预检分级数据
        """
        label_path = self.root_path / "预检标签.csv"
        
        if not label_path.exists():
            print(f"警告: 标签文件 {label_path} 不存在")
            return
        
        try:
            # 读取标签文件
            label_df = pd.read_csv(label_path)
            
            # 查找包含"预检分级"的列
            label_col = None
            for col in label_df.columns:
                if '预检分级' in str(col) or '标签' in str(col) or 'true' in str(col).lower():
                    label_col = col
                    break
            
            if label_col is None:
                # 尝试其他可能的列名
                possible_columns = ['预检分级', '标签', 'true', 'label', '分级', '分级标签']
                for col_name in possible_columns:
                    for col in label_df.columns:
                        if col_name in str(col).lower():
                            label_col = col
                            break
                    if label_col:
                        break
            
            if label_col is None:
                print(f"警告: 标签文件中未找到预检分级列，可用列: {list(label_df.columns)}")
                return
            
            # 提取预检分级列
            self.true_labels = label_df[label_col].reset_index(drop=True)
            print(f"成功加载标签文件: 共 {len(self.true_labels)} 条标签数据")
            
        except Exception as e:
            print(f"读取标签文件失败: {e}")
    
    def normalize_filename(self, filename: str) -> Tuple[str, str, str]:
        """
        标准化文件名，提取组名、编号和文件类型
        
        Args:
            filename: 文件名
            
        Returns:
            (group_name, number, file_type)
        """
        # 使用正则表达式分割文件名
        parts = self.pattern.split(filename.replace('.xlsx', '').replace('结果', ''))
        
        if len(parts) >= 3:
            group_name = parts[0]  # 如 'A组'
            number = parts[1]      # 如 '1'
            file_type = parts[2]   # 如 'all'
            return group_name, number, file_type
        return None, None, None
    
    def extract_data_from_file(self, file_path: Path, file_type: str) -> pd.Series:
        """
        从单个Excel文件中提取分级结果列
        
        Args:
            file_path: Excel文件路径
            file_type: 文件类型
            
        Returns:
            包含分级结果的Series
        """
        try:
            # 根据文件类型获取对应的子表名称
            sheet_name = self.sheet_name_mapping.get(file_type)
            if not sheet_name:
                print(f"错误: 文件类型 '{file_type}' 没有对应的子表名称映射")
                return pd.Series()
            
            print(f"正在读取文件: {file_path}，子表: {sheet_name}")
            
            # 尝试读取指定子表，表头在第二行（索引1）
            df = pd.read_excel(file_path, sheet_name=sheet_name, header=1)
            
            if df.empty:
                print(f"警告: {file_path} 的子表 {sheet_name} 为空或不存在")
                return pd.Series()
            
            # 查找包含"分级结果"的列（可能有空格或其他字符）
            result_col = None
            for col in df.columns:
                if '分级结果' in str(col):
                    result_col = col
                    break
            
            if result_col is None:
                # 尝试其他可能的列名
                possible_columns = ['分级结果', '结果', 'pred', 'prediction', '预测结果']
                for col_name in possible_columns:
                    for col in df.columns:
                        if col_name in str(col):
                            result_col = col
                            break
                    if result_col:
                        break
            
            if result_col is None:
                print(f"警告: {file_path} 中未找到分级结果相关列，可用列: {list(df.columns)}")
                return pd.Series()
            
            # 提取分级结果列
            return df[result_col].reset_index(drop=True)
            
        except Exception as e:
            print(f"读取文件 {file_path} 失败: {e}")
            # 尝试备选方案：如果不指定header=1，自动检测表头
            try:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
                # 自动查找可能的表头行
                for i in range(min(5, len(df))):  # 检查前5行
                    row_vals = df.iloc[i].astype(str).tolist()
                    if any('分级结果' in str(val) for val in row_vals):
                        df = pd.read_excel(file_path, sheet_name=sheet_name, header=i)
                        break
                
                # 查找包含"分级结果"的列
                result_col = None
                for col in df.columns:
                    if '分级结果' in str(col):
                        result_col = col
                        break
                
                if result_col:
                    return df[result_col].reset_index(drop=True)
                else:
                    print(f"警告: {file_path} 中未找到'分级结果'列")
                    return pd.Series()
                    
            except Exception as e2:
                print(f"备选方案也失败: {e2}")
                return pd.Series()
    
    def process_all_files(self) -> Dict[str, pd.DataFrame]:
        """
        处理所有文件并生成6个DataFrame
        
        Returns:
            字典，key为文件类型，value为对应的DataFrame
        """
        # 初始化数据结构：6个文件类型，每个类型对应一个DataFrame
        results = {file_type: pd.DataFrame() for file_type in self.file_types}
        
        # 记录每个文件类型的数据行数
        row_counts = {}
        
        # 遍历所有目录和文件
        for group in self.groups:
            group_path = self.root_path / group
            
            if not group_path.exists():
                print(f"警告: 组文件夹 {group_path} 不存在")
                continue
            
            for number in self.numbers:
                # 构建结果文件夹路径，如 'A组1结果'
                result_folder_name = f"{group}{number}结果"
                result_folder_path = group_path / result_folder_name
                
                if not result_folder_path.exists():
                    print(f"警告: 结果文件夹 {result_folder_path} 不存在")
                    continue
                
                print(f"\n处理文件夹: {result_folder_path}")
                
                # 遍历结果文件夹中的所有Excel文件
                for excel_file in result_folder_path.glob('*.xlsx'):
                    # 标准化文件名
                    group_name, num, file_type = self.normalize_filename(excel_file.name)
                    
                    if file_type and file_type in self.file_types:
                        print(f"  处理文件: {excel_file.name}, 类型: {file_type}")
                        # 提取数据
                        series_data = self.extract_data_from_file(excel_file, file_type)
                        
                        if not series_data.empty:
                            # 生成列名，如 'A1'（从'A组'中提取A，从'1'中提取1）
                            col_name = f"{group_name[0]}{num}"
                            
                            # 记录最大行数
                            row_counts[file_type] = max(row_counts.get(file_type, 0), len(series_data))
                            
                            # 将数据添加到对应的DataFrame中
                            if col_name not in results[file_type].columns:
                                results[file_type][col_name] = series_data
                                print(f"    添加列: {col_name}, 数据长度: {len(series_data)}")
                            else:
                                # 如果列已存在，确保数据对齐
                                max_len = max(len(results[file_type]), len(series_data))
                                results[file_type] = results[file_type].reindex(range(max_len))
                                series_data = series_data.reindex(range(max_len))
                                results[file_type][col_name] = series_data
                                print(f"    更新列: {col_name}, 数据长度: {len(series_data)}")
                        else:
                            print(f"    警告: 文件 {excel_file.name} 没有提取到数据")
        
        # 对每个文件类型的数据进行处理
        for file_type in self.file_types:
            df = results[file_type]
            
            if not df.empty:
                print(f"\n处理 {file_type} 类型数据...")
                
                # 1. 确保所有数据长度一致
                if file_type in row_counts:
                    target_rows = row_counts[file_type]
                    df = df.reindex(range(target_rows))
                
                # 2. 添加序号列
                df.insert(0, '序号', range(1, len(df) + 1))
                
                # 3. 添加"预检分级"列（从标签文件读取）
                if self.true_labels is not None and not self.true_labels.empty:
                    # 如果标签数据长度小于当前DataFrame，用NaN填充
                    if len(self.true_labels) >= len(df):
                        df['预检分级'] = self.true_labels.iloc[:len(df)].values
                    else:
                        # 标签数据不足，用NaN填充剩余部分
                        true_series = pd.Series([pd.NA] * len(df))
                        true_series.iloc[:len(self.true_labels)] = self.true_labels.values
                        df['预检分级'] = true_series.values
                    print(f"  已添加'预检分级'列（标签数据），长度: {len(df['预检分级'].dropna())}/{len(df)}")
                else:
                    df['预检分级'] = pd.NA
                    print(f"  警告: 标签数据未加载，'预检分级'列为空")
                
                # 4. 确保所有需要的列都存在，缺失的列用NaN填充
                # 跳过'序号'和'预检分级'，因为它们已经添加
                for col in self.column_order[1:-1]:
                    if col not in df.columns:
                        df[col] = pd.NA
                        print(f"  添加缺失列: {col}")
                
                # 5. 检查是否所有需要的列都已经存在
                missing_cols = [col for col in self.column_order if col not in df.columns]
                if missing_cols:
                    print(f"  警告: 以下列仍然缺失: {missing_cols}")
                    for col in missing_cols:
                        df[col] = pd.NA
                
                # 6. 按照预定义的列顺序重新排列
                # 只保留需要的列，并按指定顺序排列
                df = df[self.column_order]
                
                # 7. 重置索引
                df = df.reset_index(drop=True)
                results[file_type] = df
                
                print(f"  {file_type} 数据整理完成: {len(df)} 行 × {len(df.columns)} 列")
                print(f"  列顺序: {list(df.columns)}")
                print(f"  '预检分级'列前5个值: {df['预检分级'].head().tolist()}")
            else:
                print(f"\n警告: {file_type} 类型没有数据")
        
        return results
    
    def save_results(self, results: Dict[str, pd.DataFrame], output_dir: str = None):
        """
        保存结果到CSV文件
        
        Args:
            results: 处理结果字典
            output_dir: 输出目录，默认为当前目录
        """
        if output_dir is None:
            output_dir = self.root_path.parent / "processed_results"
        else:
            output_dir = Path(output_dir)
        
        # 创建输出目录
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存每个文件类型的结果为CSV文件
        for file_type, df in results.items():
            if not df.empty:
                # 修改输出文件名，添加"_汇总结果1.csv"后缀
                output_path = output_dir / f"{file_type}_汇总结果1.csv"
                # 保存为CSV，不保存索引，使用UTF-8编码
                df.to_csv(output_path, index=False, encoding='utf-8-sig')
                print(f"已保存CSV文件: {output_path}，共{len(df)}行{len(df.columns)}列数据")
            else:
                print(f"警告: {file_type} 类型没有数据，跳过保存")
    
    def print_summary(self, results: Dict[str, pd.DataFrame]):
        """打印处理结果摘要"""
        print("\n" + "="*60)
        print("处理结果摘要")
        print("="*60)
        
        total_rows = 0
        for file_type, df in results.items():
            if not df.empty:
                total_rows = max(total_rows, len(df))
                print(f"\n{file_type}: {len(df)} 行 × {len(df.columns)} 列")
                print(f"  列名: {list(df.columns)}")
                print(f"  前3行数据预览:")
                print(df.head(3).to_string(index=False))
                print(f"  '预检分级'列统计 - 非空值: {df['预检分级'].notna().sum()}/{len(df)} ({df['预检分级'].notna().sum()/len(df)*100:.1f}%)")
                print(f"  '预检分级'列唯一值: {df['预检分级'].dropna().unique()[:10]}")  # 显示前10个唯一值
            else:
                print(f"\n{file_type}: 无数据")
        
        print("\n" + "="*60)
        print(f"总计: 6个文件类型，最大数据量: {total_rows} 行")
        print("="*60)

def main():
    # 配置路径
    root_path = "/data/sunjing/ed_zju/eval_results/性能评估"
    
    # 创建处理器实例
    processor = ExcelBatchProcessor(root_path)
    
    try:
        # 处理所有文件
        print("开始处理文件...")
        print(f"根目录: {root_path}")
        print("-"*60)
        
        results = processor.process_all_files()
        
        # 打印摘要
        processor.print_summary(results)
        
        # 保存结果
        output_dir = "/data/sunjing/ed_zju/eval_results/性能评估"
        processor.save_results(results, output_dir)
        
        print(f"\n处理完成！6个CSV文件已保存到: {output_dir}")
        print("生成的文件列表:")
        for file_type in processor.file_types:
            file_path = Path(output_dir) / f"{file_type}_汇总结果1.csv"
            if file_path.exists():
                print(f"  ✓ {file_type}_汇总结果1.csv")
            else:
                print(f"  ✗ {file_type}_汇总结果1.csv (未生成)")
        
    except Exception as e:
        print(f"处理过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()