import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle, Patch
import matplotlib.gridspec as gridspec
from scipy import stats
import warnings
warnings.filterwarnings('ignore')
import os

# 设置英文字体和样式
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# 设置保存路径
SAVE_PATH = '/data/sunjing/ed_zju/eval_results/规则评估/'

def load_all_data():
    """
    Load evaluation data for all models and groups
    """
    all_data = []
    
    # Define model and group lists
    models = ['Model1', 'Model2', 'Model3', 'Model4']
    groups = ['Doctor', 'Nurse']
    
    for group in groups:
        for model in models:
            # Build file path
            if group == 'Doctor':
                file_path = f'{SAVE_PATH}医生组/{model}_detailed_data.csv'
            else:
                file_path = f'{SAVE_PATH}护士组/{model}_detailed_data.csv'
            
            try:
                # Read data
                df = pd.read_csv(file_path)
                
                # Add model and group information
                df['Model'] = model
                df['Group'] = group
                
                # Standardize column names
                df.columns = df.columns.str.strip()
                
                # Ensure required columns exist
                required_cols = ['file_index', 'grade', 'rule', 'rationale', '准确性', '安全性', '可解释性', '可操作性']
                for col in required_cols:
                    if col not in df.columns:
                        print(f"Warning: File {file_path} missing column {col}")
                
                all_data.append(df)
                print(f"Successfully loaded: {group} - {model}")
                
            except FileNotFoundError:
                print(f"File not found: {file_path}")
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
    
    if not all_data:
        raise ValueError("No data files were successfully read")
    
    # Merge all data
    combined_df = pd.concat(all_data, ignore_index=True)
    
    # Convert score columns to numeric type
    score_columns = ['准确性', '安全性', '可解释性', '可操作性']
    for col in score_columns:
        if col in combined_df.columns:
            combined_df[col] = pd.to_numeric(combined_df[col], errors='coerce')
    
    return combined_df

def calculate_statistics(df):
    """
    Calculate various statistics for plotting
    """
    metrics = ['准确性', '安全性', '可解释性', '可操作性']
    metric_names = ['Accuracy', 'Safety', 'Interpretability', 'Operability']
    metric_dict = dict(zip(metrics, metric_names))
    
    groups = df['Group'].unique()
    models = df['Model'].unique()
    
    # 1. Calculate mean and standard deviation for each model, group, and metric
    summary_stats = df.groupby(['Model', 'Group', 'file_index'])[metrics].mean().reset_index()
    model_group_stats = summary_stats.groupby(['Model', 'Group'])[metrics].agg(['mean', 'std']).round(3)
    
    # 2. Calculate intraclass correlation coefficient (ICC) - simplified ICC(2,1) version
    def calculate_icc(data):
        """Calculate ICC(2,1)"""
        n = len(data)  # Number of raters
        k = len(data.columns)  # Number of items
        
        if n < 2:
            return np.nan
            
        # Calculate variance components
        data_array = data.values
        mean_raters = np.mean(data_array, axis=1)
        mean_targets = np.mean(data_array, axis=0)
        mean_total = np.mean(data_array)
        
        # Calculate sum of squares
        SS_total = np.sum((data_array - mean_total) ** 2)
        SS_rater = k * np.sum((mean_raters - mean_total) ** 2)
        SS_target = n * np.sum((mean_targets - mean_total) ** 2)
        SS_error = SS_total - SS_rater - SS_target
        
        # Calculate mean squares
        MS_rater = SS_rater / (n - 1)
        MS_target = SS_target / (k - 1)
        MS_error = SS_error / ((n - 1) * (k - 1))
        
        # Calculate ICC(2,1)
        icc = (MS_target - MS_error) / (MS_target + (n - 1) * MS_error + (n * (MS_rater - MS_error)) / k)
        
        return max(0, icc)  # ICC cannot be negative
    
    # Calculate ICC for each model, group, and metric
    icc_results = {}
    for model in models:
        for group in groups:
            for metric in metrics:
                # Get all rater data for this model, group, and metric
                subset = df[(df['Model'] == model) & (df['Group'] == group)]
                
                if len(subset) > 0:
                    # Reshape data: raters × rules
                    pivot_data = subset.pivot_table(
                        index='file_index', 
                        columns='rule', 
                        values=metric,
                        aggfunc='mean'
                    ).fillna(0)
                    
                    if len(pivot_data) >= 2:
                        icc = calculate_icc(pivot_data)
                        icc_results[(model, group, metric_dict[metric])] = icc
    
    # Convert to DataFrame
    icc_df = pd.DataFrame.from_dict(icc_results, orient='index', columns=['ICC']).reset_index()
    icc_df[['Model', 'Group', 'Metric']] = pd.DataFrame(icc_df['index'].tolist(), index=icc_df.index)
    icc_df = icc_df.drop('index', axis=1)
    
    # 3. Calculate correlation between Doctor and Nurse groups
    correlation_results = []
    for model in models:
        for metric in metrics:
            # Get mean scores for Doctor and Nurse groups
            doctor_scores = df[(df['Model'] == model) & (df['Group'] == 'Doctor')].groupby('rule')[metric].mean()
            nurse_scores = df[(df['Model'] == model) & (df['Group'] == 'Nurse')].groupby('rule')[metric].mean()
            
            # Align data
            aligned_scores = pd.concat([doctor_scores, nurse_scores], axis=1).dropna()
            aligned_scores.columns = ['Doctor', 'Nurse']
            
            if len(aligned_scores) >= 2:
                corr, p_value = stats.pearsonr(aligned_scores['Doctor'], aligned_scores['Nurse'])
                correlation_results.append({
                    'Model': model,
                    'Metric': metric_dict[metric],
                    'Correlation': corr,
                    'p_value': p_value
                })
    
    corr_df = pd.DataFrame(correlation_results)
    
    # 4. Additional statistics for visualization
    # Calculate mean scores for each model, group, and metric
    mean_scores = df.groupby(['Model', 'Group'])[metrics].mean().reset_index()
    mean_scores_melted = pd.melt(mean_scores, id_vars=['Model', 'Group'], 
                                  value_vars=metrics, var_name='Metric_CN', value_name='Mean_Score')
    mean_scores_melted['Metric'] = mean_scores_melted['Metric_CN'].map(metric_dict)
    
    # Calculate standard deviations
    std_scores = df.groupby(['Model', 'Group'])[metrics].std().reset_index()
    std_scores_melted = pd.melt(std_scores, id_vars=['Model', 'Group'], 
                                value_vars=metrics, var_name='Metric_CN', value_name='Std_Dev')
    std_scores_melted['Metric'] = std_scores_melted['Metric_CN'].map(metric_dict)
    
    # Merge mean and std
    score_stats = pd.merge(mean_scores_melted, std_scores_melted[['Model', 'Group', 'Metric', 'Std_Dev']], 
                           on=['Model', 'Group', 'Metric'])
    
    return {
        'summary_stats': model_group_stats,
        'icc_df': icc_df,
        'corr_df': corr_df,
        'score_stats': score_stats,
        'metric_dict': metric_dict,
        'raw_data': df
    }

def create_main_figure(stats_dict, figsize=(24, 20)):
    """
    Create main figure with multiple subplots
    返回：(fig, plot_data_dict) 元组，其中plot_data_dict包含每个子图的绘图数据
    """
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    
    # 创建子图数据字典
    plot_data = {}
    
    # Create complex subplot layout using GridSpec
    # 使用3行4列，但调整每个子图的位置
    gs = gridspec.GridSpec(5, 4, figure=fig, hspace=0.4, wspace=0.4, height_ratios=[1, 1, 1, 1, 1])
    
    # 子图(a): 所有等级的分组箱线图
    ax1 = fig.add_subplot(gs[0, 0:2])
    boxplot_all_data = create_grouped_boxplot_all_grades(ax1, stats_dict)
    plot_data['boxplot_all_data'] = boxplot_all_data
    
    # 子图(b)-(d): 按等级1,2,3的分组箱线图
    ax2 = fig.add_subplot(gs[0, 2:])
    boxplot_grade1_data = create_grouped_boxplot_by_grade(ax2, stats_dict, grade=1)
    plot_data['boxplot_grade1_data'] = boxplot_grade1_data
    
    ax3 = fig.add_subplot(gs[1, 0:2])
    boxplot_grade2_data = create_grouped_boxplot_by_grade(ax3, stats_dict, grade=2)
    plot_data['boxplot_grade2_data'] = boxplot_grade2_data
    
    ax4 = fig.add_subplot(gs[1, 2:])
    boxplot_grade3_data = create_grouped_boxplot_by_grade(ax4, stats_dict, grade=3)
    plot_data['boxplot_grade3_data'] = boxplot_grade3_data
    
    # 子图(e): ICC comparison bar chart
    ax5 = fig.add_subplot(gs[2, 0:2])
    icc_barchart_data = create_icc_barchart(ax5, stats_dict)
    plot_data['icc_barchart_data'] = icc_barchart_data
    
    # 子图(f): Rule grade trend plot
    ax6 = fig.add_subplot(gs[2, 2:])
    trend_data = create_grade_trend_plot(ax6, stats_dict)
    plot_data['trend_data'] = trend_data
    
    # 子图(g): Doctor-Nurse correlation scatter matrix
    ax7 = fig.add_subplot(gs[3, 0:2])
    scatter_data = create_correlation_scatter_matrix(ax7, stats_dict)
    plot_data['scatter_data'] = scatter_data
    
    # 子图(h): Best vs most controversial model radar chart
    ax8 = fig.add_subplot(gs[3, 2:], projection='polar')
    radar_data = create_radar_comparison(ax8, stats_dict)
    plot_data['radar_data'] = radar_data
    
    # 子图(i): 添加一个新的子图，显示各组之间的差异统计
    ax9 = fig.add_subplot(gs[4, :])
    group_diff_data = create_group_difference_plot(ax9, stats_dict)
    plot_data['group_diff_data'] = group_diff_data
    
    # Add subplot labels (a)-(i)
    labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)', '(g)', '(h)', '(i)']
    axes = [ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8, ax9]
    
    for ax, label in zip(axes, labels):
        ax.text(-0.1, 1.05, label, transform=ax.transAxes, 
                fontsize=16, fontweight='bold', va='top')
    
    # Add overall title
    fig.suptitle('Comprehensive Analysis of Multi-Model Evaluation Results with Grade-based Comparison', 
                 fontsize=20, fontweight='bold', y=1.02)
    
    return fig, plot_data

def create_grouped_boxplot_all_grades(ax, stats_dict):
    """
    创建所有等级的分组箱线图
    """
    df = stats_dict['raw_data']
    
    # 准备数据 - 将多个指标合并为一个综合分数
    # 计算每个评估的平均分
    df['overall_score'] = df[['准确性', '安全性', '可解释性', '可操作性']].mean(axis=1)
    
    # 为每个模型和组收集数据
    models = sorted(df['Model'].unique())
    groups = ['Doctor', 'Nurse']
    
    # 准备绘图数据
    plot_data_list = []
    
    for i, model in enumerate(models):
        for group in groups:
            model_group_data = df[(df['Model'] == model) & (df['Group'] == group)]['overall_score'].dropna()
            
            # 计算统计数据
            stats_values = {
                'mean': model_group_data.mean(),
                'median': model_group_data.median(),
                'q1': model_group_data.quantile(0.25),
                'q3': model_group_data.quantile(0.75),
                'min': model_group_data.min(),
                'max': model_group_data.max(),
                'std': model_group_data.std()
            }
            
            # 存储数据
            for value in model_group_data:
                plot_data_list.append({
                    'Model': model,
                    'Group': group,
                    'Score': value,
                    'Position': i + (0.3 if group == 'Doctor' else -0.3),
                    'Color_Index': 0 if group == 'Doctor' else 1
                })
    
    plot_df = pd.DataFrame(plot_data_list)
    
    # 创建箱线图
    positions = []
    box_data = []
    box_colors = []
    labels = []
    
    for i, model in enumerate(models):
        for j, group in enumerate(groups):
            pos = i + (0.3 if group == 'Doctor' else -0.3)
            positions.append(pos)
            
            group_data = plot_df[(plot_df['Model'] == model) & (plot_df['Group'] == group)]['Score'].values
            box_data.append(group_data)
            
            # 设置颜色
            color = 'lightblue' if group == 'Doctor' else 'lightcoral'
            box_colors.append(color)
            
            labels.append(f"{model}\n({group[0]})")
    
    # 绘制箱线图
    boxes = ax.boxplot(box_data, positions=positions, widths=0.5, 
                       patch_artist=True, showfliers=True, whis=1.5)
    
    # 设置颜色
    for box, color in zip(boxes['boxes'], box_colors):
        box.set_facecolor(color)
        box.set_alpha(0.7)
        box.set_edgecolor('black')
    
    # 设置箱线图的其他属性
    for whisker in boxes['whiskers']:
        whisker.set(color='black', linewidth=1.5, linestyle='-')
    
    for cap in boxes['caps']:
        cap.set(color='black', linewidth=1.5)
    
    for median in boxes['medians']:
        median.set(color='red', linewidth=2)
    
    # 添加散点显示数据点
    for i, model in enumerate(models):
        for group in groups:
            pos = i + (0.3 if group == 'Doctor' else -0.3)
            group_data = plot_df[(plot_df['Model'] == model) & (plot_df['Group'] == group)]['Score'].values
            
            # 添加抖动以防止重叠
            jitter = np.random.normal(0, 0.02, len(group_data))
            ax.scatter(np.full(len(group_data), pos) + jitter, group_data, 
                      alpha=0.5, s=20, color='gray', edgecolor='black', linewidth=0.5)
    
    # 设置x轴标签
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models)
    ax.set_xlabel('Model')
    ax.set_ylabel('Overall Score (1-5)')
    ax.set_title('Score Distribution by Model and Group (All Grades)', fontsize=12, fontweight='bold')
    ax.set_ylim(0.5, 5.5)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    
    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='lightblue', alpha=0.7, edgecolor='black', label='Doctor'),
        Patch(facecolor='lightcoral', alpha=0.7, edgecolor='black', label='Nurse')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    # 添加平均分标记
    for i, model in enumerate(models):
        doctor_mean = plot_df[(plot_df['Model'] == model) & (plot_df['Group'] == 'Doctor')]['Score'].mean()
        nurse_mean = plot_df[(plot_df['Model'] == model) & (plot_df['Group'] == 'Nurse')]['Score'].mean()
        
        doctor_pos = i + 0.3
        nurse_pos = i - 0.3
        
        ax.scatter(doctor_pos, doctor_mean, marker='*', s=100, color='gold', edgecolor='black', zorder=5)
        ax.scatter(nurse_pos, nurse_mean, marker='*', s=100, color='gold', edgecolor='black', zorder=5)
    
    return plot_df

def create_grouped_boxplot_by_grade(ax, stats_dict, grade):
    """
    创建指定等级的分组箱线图
    """
    df = stats_dict['raw_data']
    
    # 筛选指定等级的数据
    grade_df = df[df['grade'] == grade].copy()
    
    if grade_df.empty:
        ax.text(0.5, 0.5, f'No data for Grade {grade}', ha='center', va='center')
        ax.set_title(f'Grade {grade} Score Distribution', fontsize=12, fontweight='bold')
        return pd.DataFrame()
    
    # 计算每个评估的平均分
    grade_df['overall_score'] = grade_df[['准确性', '安全性', '可解释性', '可操作性']].mean(axis=1)
    
    # 为每个模型和组收集数据
    models = sorted(grade_df['Model'].unique())
    groups = ['Doctor', 'Nurse']
    
    # 准备绘图数据
    plot_data_list = []
    
    for i, model in enumerate(models):
        for group in groups:
            model_group_data = grade_df[(grade_df['Model'] == model) & (grade_df['Group'] == group)]['overall_score'].dropna()
            
            if len(model_group_data) > 0:
                # 计算统计数据
                stats_values = {
                    'mean': model_group_data.mean(),
                    'median': model_group_data.median(),
                    'q1': model_group_data.quantile(0.25),
                    'q3': model_group_data.quantile(0.75),
                    'min': model_group_data.min(),
                    'max': model_group_data.max(),
                    'std': model_group_data.std(),
                    'count': len(model_group_data)
                }
                
                # 存储数据
                for value in model_group_data:
                    plot_data_list.append({
                        'Grade': grade,
                        'Model': model,
                        'Group': group,
                        'Score': value,
                        'Position': i + (0.3 if group == 'Doctor' else -0.3)
                    })
            else:
                # 如果没有数据，添加占位符
                plot_data_list.append({
                    'Grade': grade,
                    'Model': model,
                    'Group': group,
                    'Score': np.nan,
                    'Position': i + (0.3 if group == 'Doctor' else -0.3)
                })
    
    plot_df = pd.DataFrame(plot_data_list)
    
    # 创建箱线图
    positions = []
    box_data = []
    box_colors = []
    labels = []
    
    for i, model in enumerate(models):
        for j, group in enumerate(groups):
            pos = i + (0.3 if group == 'Doctor' else -0.3)
            positions.append(pos)
            
            group_data = plot_df[(plot_df['Model'] == model) & (plot_df['Group'] == group)]['Score'].dropna().values
            box_data.append(group_data)
            
            # 设置颜色
            color = 'lightblue' if group == 'Doctor' else 'lightcoral'
            box_colors.append(color)
    
    # 绘制箱线图
    if box_data:
        boxes = ax.boxplot(box_data, positions=positions, widths=0.5, 
                           patch_artist=True, showfliers=True, whis=1.5)
        
        # 设置颜色
        for box, color in zip(boxes['boxes'], box_colors):
            box.set_facecolor(color)
            box.set_alpha(0.7)
            box.set_edgecolor('black')
        
        # 设置箱线图的其他属性
        for whisker in boxes['whiskers']:
            whisker.set(color='black', linewidth=1.5, linestyle='-')
        
        for cap in boxes['caps']:
            cap.set(color='black', linewidth=1.5)
        
        for median in boxes['medians']:
            median.set(color='red', linewidth=2)
        
        # 添加散点显示数据点
        for i, model in enumerate(models):
            for group in groups:
                pos = i + (0.3 if group == 'Doctor' else -0.3)
                group_data = plot_df[(plot_df['Model'] == model) & (plot_df['Group'] == group)]['Score'].dropna().values
                
                if len(group_data) > 0:
                    # 添加抖动以防止重叠
                    jitter = np.random.normal(0, 0.02, len(group_data))
                    ax.scatter(np.full(len(group_data), pos) + jitter, group_data, 
                              alpha=0.5, s=20, color='gray', edgecolor='black', linewidth=0.5)
    
    # 设置x轴标签
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models)
    ax.set_xlabel('Model')
    ax.set_ylabel('Overall Score (1-5)')
    ax.set_title(f'Grade {grade} Score Distribution by Model and Group', fontsize=12, fontweight='bold')
    ax.set_ylim(0.5, 5.5)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    
    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='lightblue', alpha=0.7, edgecolor='black', label='Doctor'),
        Patch(facecolor='lightcoral', alpha=0.7, edgecolor='black', label='Nurse')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    # 添加平均分标记
    for i, model in enumerate(models):
        doctor_mean = plot_df[(plot_df['Model'] == model) & (plot_df['Group'] == 'Doctor')]['Score'].mean()
        nurse_mean = plot_df[(plot_df['Model'] == model) & (plot_df['Group'] == 'Nurse')]['Score'].mean()
        
        doctor_pos = i + 0.3
        nurse_pos = i - 0.3
        
        if not np.isnan(doctor_mean):
            ax.scatter(doctor_pos, doctor_mean, marker='*', s=100, color='gold', edgecolor='black', zorder=5)
        if not np.isnan(nurse_mean):
            ax.scatter(nurse_pos, nurse_mean, marker='*', s=100, color='gold', edgecolor='black', zorder=5)
    
    return plot_df

def create_group_difference_plot(ax, stats_dict):
    """
    创建组间差异统计图
    """
    df = stats_dict['raw_data']
    metric_dict = stats_dict['metric_dict']
    
    # 计算每个模型的医生和护士组之间的差异
    models = sorted(df['Model'].unique())
    metrics = ['准确性', '安全性', '可解释性', '可操作性']
    metric_names = [metric_dict[m] for m in metrics]
    
    diff_data_list = []
    
    for model in models:
        for metric_cn, metric_en in zip(metrics, metric_names):
            doctor_scores = df[(df['Model'] == model) & (df['Group'] == 'Doctor')][metric_cn].dropna()
            nurse_scores = df[(df['Model'] == model) & (df['Group'] == 'Nurse')][metric_cn].dropna()
            
            if len(doctor_scores) > 0 and len(nurse_scores) > 0:
                doctor_mean = doctor_scores.mean()
                nurse_mean = nurse_scores.mean()
                diff = doctor_mean - nurse_mean
                
                # 计算t检验
                t_stat, p_value = stats.ttest_ind(doctor_scores, nurse_scores, equal_var=False)
                
                diff_data_list.append({
                    'Model': model,
                    'Metric_CN': metric_cn,
                    'Metric_EN': metric_en,
                    'Doctor_Mean': doctor_mean,
                    'Nurse_Mean': nurse_mean,
                    'Difference': diff,
                    'Abs_Difference': abs(diff),
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'Significant': p_value < 0.05
                })
    
    diff_df = pd.DataFrame(diff_data_list)
    
    if diff_df.empty:
        ax.text(0.5, 0.5, 'No data for group difference analysis', ha='center', va='center')
        ax.set_title('Group Differences (Doctor - Nurse)', fontsize=12, fontweight='bold')
        return pd.DataFrame()
    
    # 创建分组柱状图
    x = np.arange(len(models))
    width = 0.2
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(metric_names)))
    
    for i, metric_en in enumerate(metric_names):
        metric_diffs = diff_df[diff_df['Metric_EN'] == metric_en]['Difference'].values
        
        bars = ax.bar(x + i*width - (len(metric_names)-1)*width/2, metric_diffs, 
                     width, label=metric_en, color=colors[i], alpha=0.8)
        
        # 添加数值标签
        for bar, diff in zip(bars, metric_diffs):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., 
                   height + (0.01 if height >= 0 else -0.03),
                   f'{diff:.2f}', ha='center', va='bottom' if height >= 0 else 'top', 
                   fontsize=8, rotation=90)
    
    ax.set_xlabel('Model')
    ax.set_ylabel('Difference (Doctor - Nurse)')
    ax.set_title('Group Differences by Model and Metric', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax.legend(title='Metrics', fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    
    # 添加显著性标记
    for i, model in enumerate(models):
        for j, metric_en in enumerate(metric_names):
            row = diff_df[(diff_df['Model'] == model) & (diff_df['Metric_EN'] == metric_en)]
            if not row.empty and row['Significant'].values[0]:
                x_pos = i + j*width - (len(metric_names)-1)*width/2
                y_pos = row['Difference'].values[0]
                offset = 0.05 if y_pos >= 0 else -0.05
                ax.text(x_pos, y_pos + offset, '*', ha='center', va='center', 
                       fontsize=12, fontweight='bold', color='red')
    
    return diff_df

def create_icc_barchart(ax, stats_dict):
    """Subplot (e): Intra-rater reliability (ICC) comparison bar chart
    返回：包含ICC数据及其在图表中使用的格式化数据的DataFrame
    """
    icc_df = stats_dict['icc_df']
    
    if icc_df.empty:
        ax.text(0.5, 0.5, 'Insufficient ICC data', ha='center', va='center')
        ax.set_title('Intra-rater Reliability (ICC)', fontsize=12, fontweight='bold')
        return pd.DataFrame()
    
    # Prepare data for plotting
    models = sorted(icc_df['Model'].unique())
    metrics = sorted(icc_df['Metric'].unique())
    
    # Create a DataFrame with organized ICC data for plotting
    plot_data_list = []
    
    # Set bar chart positions
    x = np.arange(len(models))
    width = 0.2
    
    # Prepare data for bar chart
    for i, metric in enumerate(metrics):
        # Get ICC for Doctor and Nurse groups
        doctor_icc = []
        nurse_icc = []
        
        for model in models:
            doctor_val = icc_df[(icc_df['Model'] == model) & 
                                (icc_df['Group'] == 'Doctor') & 
                                (icc_df['Metric'] == metric)]['ICC']
            nurse_val = icc_df[(icc_df['Model'] == model) & 
                               (icc_df['Group'] == 'Nurse') & 
                               (icc_df['Metric'] == metric)]['ICC']
            
            doctor_icc.append(doctor_val.values[0] if not doctor_val.empty else 0)
            nurse_icc.append(nurse_val.values[0] if not nurse_val.empty else 0)
        
        # Store data for this metric
        for j, model in enumerate(models):
            plot_data_list.append({
                'Model': model,
                'Metric': metric,
                'Group': 'Doctor',
                'ICC': doctor_icc[j],
                'X_Position': x[j] + (i - len(metrics)/2 + 0.5) * width - width/2
            })
            plot_data_list.append({
                'Model': model,
                'Metric': metric,
                'Group': 'Nurse',
                'ICC': nurse_icc[j],
                'X_Position': x[j] + (i - len(metrics)/2 + 0.5) * width + width/2
            })
    
    plot_data_df = pd.DataFrame(plot_data_list)
    
    # Create grouped bar chart for each metric
    for i, metric in enumerate(metrics):
        metric_data = plot_data_df[plot_data_df['Metric'] == metric]
        doctor_data = metric_data[metric_data['Group'] == 'Doctor']
        nurse_data = metric_data[metric_data['Group'] == 'Nurse']
        
        # Plot Doctor group bars
        ax.bar(doctor_data['X_Position'], doctor_data['ICC'], width, 
                      label=f'{metric}-Doctor' if i == 0 else "", 
                      alpha=0.7, color=f'C{i}', edgecolor='black')
        
        # Plot Nurse group bars
        ax.bar(nurse_data['X_Position'], nurse_data['ICC'], width, 
                      label=f'{metric}-Nurse' if i == 0 else "", 
                      alpha=0.7, color=f'C{i}', edgecolor='black', hatch='//')
    
    ax.set_xlabel('Model')
    ax.set_ylabel('ICC Value')
    ax.set_title('Intra-rater Reliability (ICC) Comparison', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='Acceptable threshold (0.5)')
    ax.axhline(y=0.75, color='g', linestyle='--', alpha=0.5, label='Good threshold (0.75)')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    return plot_data_df

def create_grade_trend_plot(ax, stats_dict):
    """Subplot (f): Model performance trend by rule grade
    返回：包含趋势图数据的DataFrame
    """
    df = stats_dict['raw_data']
    metric_dict = stats_dict['metric_dict']
    
    # Select the most representative model (highest mean score)
    model_scores = df.groupby('Model')[['准确性', '安全性', '可解释性', '可操作性']].mean().mean(axis=1)
    best_model = model_scores.idxmax()
    
    # Prepare data
    trend_data = df[df['Model'] == best_model].copy()
    
    # Ensure grade is numeric
    trend_data['grade'] = pd.to_numeric(trend_data['grade'], errors='coerce')
    
    # Calculate mean score for each rule grade, group, and metric
    trend_stats = trend_data.groupby(['grade', 'Group'])[['准确性', '安全性', '可解释性', '可操作性']].mean().reset_index()
    
    # Create trend plot data
    trend_plot_data = []
    grades = sorted(trend_stats['grade'].dropna().unique())
    
    colors = plt.cm.Set2(np.linspace(0, 1, 4))
    line_styles = {'Doctor': '-', 'Nurse': '--'}
    markers = {'Doctor': 'o', 'Nurse': 's'}
    
    for i, (metric_cn, metric_en) in enumerate(zip(['准确性', '安全性', '可解释性', '可操作性'], 
                                                  ['Accuracy', 'Safety', 'Interpretability', 'Operability'])):
        for group in ['Doctor', 'Nurse']:
            group_data = trend_stats[trend_stats['Group'] == group]
            if not group_data.empty:
                # Plot line
                ax.plot(grades, group_data[metric_cn], 
                       label=f'{metric_en} ({group[0]})',
                       color=colors[i],
                       linestyle=line_styles[group],
                       marker=markers[group],
                       linewidth=2,
                       markersize=8)
                
                # Store data
                for grade, score in zip(grades, group_data[metric_cn]):
                    trend_plot_data.append({
                        'Model': best_model,
                        'Metric_EN': metric_en,
                        'Metric_CN': metric_cn,
                        'Group': group,
                        'Grade': grade,
                        'Mean_Score': score
                    })
    
    ax.set_xlabel('Rule Grade')
    ax.set_ylabel('Mean Score')
    ax.set_title(f'Model Performance Trend by Rule Grade ({best_model})', fontsize=12, fontweight='bold')
    ax.set_xticks(grades)
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Add background color to distinguish grades
    for grade in grades:
        ax.axvspan(grade-0.4, grade+0.4, alpha=0.1, color='gray')
    
    # Create DataFrame for return
    trend_plot_df = pd.DataFrame(trend_plot_data)
    return trend_plot_df

def create_correlation_scatter_matrix(ax, stats_dict):
    """Subplot (g): Doctor-Nurse correlation scatter matrix (for one model)
    返回：包含散点图数据的DataFrame
    """
    df = stats_dict['raw_data']
    corr_df = stats_dict['corr_df']
    metric_dict = stats_dict['metric_dict']
    
    # Select the most representative model (highest mean score)
    model_scores = df.groupby('Model')[['准确性', '安全性', '可解释性', '可操作性']].mean().mean(axis=1)
    best_model = model_scores.idxmax()
    
    # Get data for this model
    model_data = df[df['Model'] == best_model]
    
    # Calculate mean scores for Doctor and Nurse groups
    doctor_means = model_data[model_data['Group'] == 'Doctor'].groupby('rule')[['准确性', '安全性', '可解释性', '可操作性']].mean()
    nurse_means = model_data[model_data['Group'] == 'Nurse'].groupby('rule')[['准确性', '安全性', '可解释性', '可操作性']].mean()
    
    # Merge data
    scatter_data = pd.merge(doctor_means, nurse_means, 
                           left_index=True, right_index=True, 
                           suffixes=('_Doctor', '_Nurse'))
    
    # Add correlation information
    correlation_info = {}
    metrics_cn = ['准确性', '安全性', '可解释性', '可操作性']
    metrics_en = [metric_dict[m] for m in metrics_cn]
    
    for metric_cn, metric_en in zip(metrics_cn, metrics_en):
        corr_row = corr_df[(corr_df['Model'] == best_model) & (corr_df['Metric'] == metric_en)]
        if not corr_row.empty:
            correlation_info[metric_en] = {
                'Correlation': corr_row['Correlation'].values[0],
                'p_value': corr_row['p_value'].values[0]
            }
    
    # Create scatter plot matrix
    colors = plt.cm.tab10(np.arange(len(metrics_cn)))
    
    for i, (metric_cn, metric_en) in enumerate(zip(metrics_cn, metrics_en)):
        x = scatter_data[f'{metric_cn}_Doctor']
        y = scatter_data[f'{metric_cn}_Nurse']
        
        # Plot scatter points
        ax.scatter(x, y, alpha=0.6, s=50, color=colors[i], label=metric_en, edgecolor='white')
        
        # Add regression line
        if len(x) > 1:
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            ax.plot(x, p(x), color=colors[i], alpha=0.8, linewidth=1.5, linestyle='--')
            
            # Store regression line parameters
            correlation_info[metric_en]['Regression_Slope'] = z[0]
            correlation_info[metric_en]['Regression_Intercept'] = z[1]
    
    # Add diagonal line
    lim_min = min(ax.get_xlim()[0], ax.get_ylim()[0])
    lim_max = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([lim_min, lim_max], [lim_min, lim_max], 'k--', alpha=0.5, linewidth=1, label='Perfect agreement')
    
    ax.set_xlabel('Mean Score (Doctor Group)')
    ax.set_ylabel('Mean Score (Nurse Group)')
    ax.set_title(f'Doctor-Nurse Correlation ({best_model})', fontsize=12, fontweight='bold')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Add correlation coefficient annotations
    for i, (metric_cn, metric_en) in enumerate(zip(metrics_cn, metrics_en)):
        if metric_en in correlation_info:
            r = correlation_info[metric_en]['Correlation']
            ax.text(0.05, 0.95 - i*0.05, f'{metric_en}: r={r:.3f}', 
                   transform=ax.transAxes, fontsize=9, color=colors[i])
    
    # Add correlation info to scatter data
    scatter_data['Model'] = best_model
    
    return scatter_data, correlation_info

def create_radar_comparison(ax, stats_dict):
    """Subplot (h): Best vs most controversial model radar chart
    返回：包含雷达图数据的DataFrame
    """
    df = stats_dict['raw_data']
    corr_df = stats_dict['corr_df']
    metric_dict = stats_dict['metric_dict']
    
    # 1. Find the best performing model
    model_avg_scores = df.groupby('Model')[['准确性', '安全性', '可解释性', '可操作性']].mean()
    best_model = model_avg_scores.mean(axis=1).idxmax()
    
    # 2. Find the most controversial model (largest Doctor-Nurse difference)
    # Calculate average correlation between Doctor and Nurse groups for each model
    model_corr_avg = corr_df.groupby('Model')['Correlation'].mean()
    most_controversial = model_corr_avg.idxmin()  # Model with lowest correlation
    
    # Prepare radar chart data
    metrics_cn = ['准确性', '安全性', '可解释性', '可操作性']
    metrics_en = [metric_dict[m] for m in metrics_cn]
    N = len(metrics_en)
    
    # Calculate angle positions
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Close the plot
    
    # Get data for best model
    best_model_doctor = df[(df['Model'] == best_model) & (df['Group'] == 'Doctor')][metrics_cn].mean().values
    best_model_nurse = df[(df['Model'] == best_model) & (df['Group'] == 'Nurse')][metrics_cn].mean().values
    
    # Get data for most controversial model
    contra_doctor = df[(df['Model'] == most_controversial) & (df['Group'] == 'Doctor')][metrics_cn].mean().values
    contra_nurse = df[(df['Model'] == most_controversial) & (df['Group'] == 'Nurse')][metrics_cn].mean().values
    
    # Normalize data for radar chart
    def normalize_scores(scores):
        return (scores - 1) / 4  # Normalize from 1-5 to 0-1
    
    # Plot radar chart
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    
    # Plot best model
    best_doctor_values = np.concatenate((normalize_scores(best_model_doctor), 
                                        [normalize_scores(best_model_doctor)[0]]))
    best_nurse_values = np.concatenate((normalize_scores(best_model_nurse), 
                                       [normalize_scores(best_model_nurse)[0]]))
    
    ax.plot(angles, best_doctor_values, 'o-', linewidth=2, 
            label=f'{best_model}-Doctor', color='green', alpha=0.7)
    ax.fill(angles, best_doctor_values, alpha=0.1, color='green')
    
    ax.plot(angles, best_nurse_values, 'o-', linewidth=2, 
            label=f'{best_model}-Nurse', color='lightgreen', alpha=0.7)
    ax.fill(angles, best_nurse_values, alpha=0.1, color='lightgreen')
    
    # Plot most controversial model
    contra_doctor_values = np.concatenate((normalize_scores(contra_doctor), 
                                         [normalize_scores(contra_doctor)[0]]))
    contra_nurse_values = np.concatenate((normalize_scores(contra_nurse), 
                                        [normalize_scores(contra_nurse)[0]])
    )
    
    ax.plot(angles, contra_doctor_values, 's-', linewidth=2, 
            label=f'{most_controversial}-Doctor', color='red', alpha=0.7)
    ax.fill(angles, contra_doctor_values, alpha=0.1, color='red')
    
    ax.plot(angles, contra_nurse_values, 's-', linewidth=2, 
            label=f'{most_controversial}-Nurse', color='lightcoral', alpha=0.7)
    ax.fill(angles, contra_nurse_values, alpha=0.1, color='lightcoral')
    
    # Set radar chart labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics_en)
    
    # Set radial labels
    ax.set_rlabel_position(0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['2.0', '3.0', '4.0', '5.0'])
    ax.set_ylim(0, 1)
    
    ax.set_title('Best vs Most Controversial Model Comparison', fontsize=12, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
    
    # Create radar chart data DataFrame
    radar_data_list = []
    
    # Add best model data
    for i, (metric_cn, metric_en) in enumerate(zip(metrics_cn, metrics_en)):
        radar_data_list.append({
            'Model': best_model,
            'Group': 'Doctor',
            'Metric_EN': metric_en,
            'Metric_CN': metric_cn,
            'Raw_Score': best_model_doctor[i],
            'Normalized_Score': normalize_scores(best_model_doctor)[i],
            'Model_Type': 'Best'
        })
        radar_data_list.append({
            'Model': best_model,
            'Group': 'Nurse',
            'Metric_EN': metric_en,
            'Metric_CN': metric_cn,
            'Raw_Score': best_model_nurse[i],
            'Normalized_Score': normalize_scores(best_model_nurse)[i],
            'Model_Type': 'Best'
        })
    
    # Add controversial model data
    for i, (metric_cn, metric_en) in enumerate(zip(metrics_cn, metrics_en)):
        radar_data_list.append({
            'Model': most_controversial,
            'Group': 'Doctor',
            'Metric_EN': metric_en,
            'Metric_CN': metric_cn,
            'Raw_Score': contra_doctor[i],
            'Normalized_Score': normalize_scores(contra_doctor)[i],
            'Model_Type': 'Most_Controversial'
        })
        radar_data_list.append({
            'Model': most_controversial,
            'Group': 'Nurse',
            'Metric_EN': metric_en,
            'Metric_CN': metric_cn,
            'Raw_Score': contra_nurse[i],
            'Normalized_Score': normalize_scores(contra_nurse)[i],
            'Model_Type': 'Most_Controversial'
        })
    
    radar_df = pd.DataFrame(radar_data_list)
    
    return radar_df

def save_statistical_results(stats_dict):
    """Save all statistical results to Excel files"""
    
    # Create a timestamp for file names
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create results directory if it doesn't exist
    results_dir = f'{SAVE_PATH}plot_data/'
    os.makedirs(results_dir, exist_ok=True)
    
    # Save summary statistics
    summary_df = stats_dict['summary_stats']
    summary_path = f'{results_dir}evaluation_summary_stats_{timestamp}.xlsx'
    summary_df.to_excel(summary_path)
    print(f"Summary statistics saved to: {summary_path}")
    
    # Save ICC results
    if not stats_dict['icc_df'].empty:
        icc_path = f'{results_dir}evaluation_icc_results_{timestamp}.xlsx'
        stats_dict['icc_df'].to_excel(icc_path, index=False)
        print(f"ICC results saved to: {icc_path}")
    
    # Save correlation results
    if not stats_dict['corr_df'].empty:
        corr_path = f'{results_dir}evaluation_correlation_results_{timestamp}.xlsx'
        stats_dict['corr_df'].to_excel(corr_path, index=False)
        print(f"Correlation results saved to: {corr_path}")
    
    # Save score statistics
    score_stats = stats_dict['score_stats']
    score_stats_path = f'{results_dir}evaluation_score_statistics_{timestamp}.xlsx'
    score_stats.to_excel(score_stats_path, index=False)
    print(f"Score statistics saved to: {score_stats_path}")
    
    # Also save comprehensive results in a single Excel file with multiple sheets
    comprehensive_path = f'{results_dir}evaluation_comprehensive_results_{timestamp}.xlsx'
    with pd.ExcelWriter(comprehensive_path, engine='openpyxl') as writer:
        # Summary stats
        summary_df.to_excel(writer, sheet_name='Summary_Stats')
        
        # ICC results
        if not stats_dict['icc_df'].empty:
            stats_dict['icc_df'].to_excel(writer, sheet_name='ICC_Analysis', index=False)
        
        # Correlation results
        if not stats_dict['corr_df'].empty:
            stats_dict['corr_df'].to_excel(writer, sheet_name='Group_Correlation', index=False)
        
        # Score statistics
        score_stats.to_excel(writer, sheet_name='Score_Statistics', index=False)
    
    print(f"Comprehensive results saved to: {comprehensive_path}")
    
    return {
        'summary_path': summary_path,
        'icc_path': icc_path if not stats_dict['icc_df'].empty else None,
        'corr_path': corr_path if not stats_dict['corr_df'].empty else None,
        'score_stats_path': score_stats_path,
        'comprehensive_path': comprehensive_path
    }

def save_plot_data(plot_data_dict, stats_dict):
    """Save all plot data to Excel files"""
    
    # Create a timestamp for file names
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create plot data directory
    plot_data_dir = f'{SAVE_PATH}plot_data/'
    os.makedirs(plot_data_dir, exist_ok=True)
    
    # Save individual plot data
    saved_files = {}
    
    # 1. Boxplot data (all grades)
    if 'boxplot_all_data' in plot_data_dict and not plot_data_dict['boxplot_all_data'].empty:
        boxplot_all_path = f'{plot_data_dir}boxplot_all_grades_data_{timestamp}.xlsx'
        plot_data_dict['boxplot_all_data'].to_excel(boxplot_all_path, index=False)
        saved_files['boxplot_all'] = boxplot_all_path
        print(f"Boxplot (all grades) data saved to: {boxplot_all_path}")
    
    # 2. Boxplot data (grade 1)
    if 'boxplot_grade1_data' in plot_data_dict and not plot_data_dict['boxplot_grade1_data'].empty:
        boxplot_grade1_path = f'{plot_data_dir}boxplot_grade1_data_{timestamp}.xlsx'
        plot_data_dict['boxplot_grade1_data'].to_excel(boxplot_grade1_path, index=False)
        saved_files['boxplot_grade1'] = boxplot_grade1_path
        print(f"Boxplot (grade 1) data saved to: {boxplot_grade1_path}")
    
    # 3. Boxplot data (grade 2)
    if 'boxplot_grade2_data' in plot_data_dict and not plot_data_dict['boxplot_grade2_data'].empty:
        boxplot_grade2_path = f'{plot_data_dir}boxplot_grade2_data_{timestamp}.xlsx'
        plot_data_dict['boxplot_grade2_data'].to_excel(boxplot_grade2_path, index=False)
        saved_files['boxplot_grade2'] = boxplot_grade2_path
        print(f"Boxplot (grade 2) data saved to: {boxplot_grade2_path}")
    
    # 4. Boxplot data (grade 3)
    if 'boxplot_grade3_data' in plot_data_dict and not plot_data_dict['boxplot_grade3_data'].empty:
        boxplot_grade3_path = f'{plot_data_dir}boxplot_grade3_data_{timestamp}.xlsx'
        plot_data_dict['boxplot_grade3_data'].to_excel(boxplot_grade3_path, index=False)
        saved_files['boxplot_grade3'] = boxplot_grade3_path
        print(f"Boxplot (grade 3) data saved to: {boxplot_grade3_path}")
    
    # 5. Group difference data
    if 'group_diff_data' in plot_data_dict and not plot_data_dict['group_diff_data'].empty:
        group_diff_path = f'{plot_data_dir}group_difference_data_{timestamp}.xlsx'
        plot_data_dict['group_diff_data'].to_excel(group_diff_path, index=False)
        saved_files['group_diff'] = group_diff_path
        print(f"Group difference data saved to: {group_diff_path}")
    
    # 6. ICC barchart data
    if 'icc_barchart_data' in plot_data_dict and not plot_data_dict['icc_barchart_data'].empty:
        icc_barchart_path = f'{plot_data_dir}icc_barchart_data_{timestamp}.xlsx'
        plot_data_dict['icc_barchart_data'].to_excel(icc_barchart_path, index=False)
        saved_files['icc_barchart'] = icc_barchart_path
        print(f"ICC barchart data saved to: {icc_barchart_path}")
    
    # 7. Trend plot data
    if 'trend_data' in plot_data_dict and not plot_data_dict['trend_data'].empty:
        trend_path = f'{plot_data_dir}trend_data_{timestamp}.xlsx'
        plot_data_dict['trend_data'].to_excel(trend_path, index=False)
        saved_files['trend'] = trend_path
        print(f"Trend plot data saved to: {trend_path}")
    
    # 8. Scatter plot data
    if 'scatter_data' in plot_data_dict:
        scatter_data, correlation_info = plot_data_dict['scatter_data']
        if not scatter_data.empty:
            # Save scatter data
            scatter_path = f'{plot_data_dir}scatter_data_{timestamp}.xlsx'
            scatter_data.to_excel(scatter_path, index=True)
            saved_files['scatter'] = scatter_path
            print(f"Scatter plot data saved to: {scatter_path}")
            
            # Save correlation info
            corr_info_path = f'{plot_data_dir}correlation_info_{timestamp}.xlsx'
            corr_info_df = pd.DataFrame.from_dict(correlation_info, orient='index')
            corr_info_df.to_excel(corr_info_path, index=True)
            saved_files['correlation_info'] = corr_info_path
            print(f"Correlation info saved to: {corr_info_path}")
    
    # 9. Radar plot data
    if 'radar_data' in plot_data_dict and not plot_data_dict['radar_data'].empty:
        radar_path = f'{plot_data_dir}radar_data_{timestamp}.xlsx'
        plot_data_dict['radar_data'].to_excel(radar_path, index=False)
        saved_files['radar'] = radar_path
        print(f"Radar plot data saved to: {radar_path}")
    
    # Save all plot data to a single Excel file with multiple sheets
    all_plots_path = f'{plot_data_dir}all_plot_data_{timestamp}.xlsx'
    with pd.ExcelWriter(all_plots_path, engine='openpyxl') as writer:
        # Boxplot data
        if 'boxplot_all_data' in plot_data_dict and not plot_data_dict['boxplot_all_data'].empty:
            plot_data_dict['boxplot_all_data'].to_excel(writer, sheet_name='Boxplot_All_Grades', index=False)
        
        if 'boxplot_grade1_data' in plot_data_dict and not plot_data_dict['boxplot_grade1_data'].empty:
            plot_data_dict['boxplot_grade1_data'].to_excel(writer, sheet_name='Boxplot_Grade1', index=False)
        
        if 'boxplot_grade2_data' in plot_data_dict and not plot_data_dict['boxplot_grade2_data'].empty:
            plot_data_dict['boxplot_grade2_data'].to_excel(writer, sheet_name='Boxplot_Grade2', index=False)
        
        if 'boxplot_grade3_data' in plot_data_dict and not plot_data_dict['boxplot_grade3_data'].empty:
            plot_data_dict['boxplot_grade3_data'].to_excel(writer, sheet_name='Boxplot_Grade3', index=False)
        
        # Group difference data
        if 'group_diff_data' in plot_data_dict and not plot_data_dict['group_diff_data'].empty:
            plot_data_dict['group_diff_data'].to_excel(writer, sheet_name='Group_Differences', index=False)
        
        # ICC barchart data
        if 'icc_barchart_data' in plot_data_dict and not plot_data_dict['icc_barchart_data'].empty:
            plot_data_dict['icc_barchart_data'].to_excel(writer, sheet_name='ICC_Barchart_Data', index=False)
        
        # Trend plot data
        if 'trend_data' in plot_data_dict and not plot_data_dict['trend_data'].empty:
            plot_data_dict['trend_data'].to_excel(writer, sheet_name='Trend_Plot_Data', index=False)
        
        # Scatter plot data
        if 'scatter_data' in plot_data_dict:
            scatter_data, correlation_info = plot_data_dict['scatter_data']
            if not scatter_data.empty:
                scatter_data.to_excel(writer, sheet_name='Scatter_Plot_Data', index=True)
                pd.DataFrame.from_dict(correlation_info, orient='index').to_excel(
                    writer, sheet_name='Correlation_Info', index=True
                )
        
        # Radar plot data
        if 'radar_data' in plot_data_dict and not plot_data_dict['radar_data'].empty:
            plot_data_dict['radar_data'].to_excel(writer, sheet_name='Radar_Plot_Data', index=False)
        
        # Add model rankings
        df = stats_dict['raw_data']
        model_ranking = df.groupby('Model')[['准确性', '安全性', '可解释性', '可操作性']].mean().mean(axis=1).sort_values(ascending=False)
        model_ranking_df = pd.DataFrame({'Model': model_ranking.index, 'Overall_Score': model_ranking.values})

def main():
    """
    Main program: Execute complete data analysis and visualization
    """
    print("=" * 60)
    print("Multi-Model Evaluation Results Visualization Analysis")
    print("=" * 60)
    
    # 1. Load data
    print("\n1. Loading data...")
    df = load_all_data()
    print(f"   Loading completed, total rows: {len(df)}")
    print(f"   Number of models: {df['Model'].nunique()}")
    print(f"   Number of evaluators: Doctor {df[df['Group']=='Doctor']['file_index'].nunique()}, "
          f"Nurse {df[df['Group']=='Nurse']['file_index'].nunique()}")
    
    # 2. Calculate statistics
    print("\n2. Calculating statistics...")
    stats_dict = calculate_statistics(df)
    
    # 3. Save statistical results
    print("\n3. Saving statistical results...")
    file_paths = save_statistical_results(stats_dict)
    
    # 4. Create main figure and get plot data
    print("\n4. Creating main figure and collecting plot data...")
    fig_main, plot_data_dict = create_main_figure(stats_dict, figsize=(24, 20))
    
    # 5. Save plot data
    print("\n5. Saving plot data...")
    plot_files = save_plot_data(plot_data_dict, stats_dict)
    
    # Save main figure
    main_fig_path = f'{SAVE_PATH}evaluation_main_figure.png'
    plt.savefig(main_fig_path, dpi=300, bbox_inches='tight')
    print(f"   Main figure saved to: {main_fig_path}")
    
    # 6. Display key findings
    print("\n6. Key Findings Summary:")
    print("-" * 40)
    
    # Model ranking
    model_ranking = df.groupby('Model')[['准确性', '安全性', '可解释性', '可操作性']].mean().mean(axis=1).sort_values(ascending=False)
    print("Model Overall Ranking:")
    for i, (model, score) in enumerate(model_ranking.items(), 1):
        print(f"  {i}. {model}: {score:.3f}")
    
    # Group differences
    group_diffs = df.groupby('Group')[['准确性', '安全性', '可解释性', '可操作性']].mean()
    print(f"\nGroup Mean Score Differences:")
    for metric_cn, metric_en in stats_dict['metric_dict'].items():
        diff = group_diffs.loc['Doctor', metric_cn] - group_diffs.loc['Nurse', metric_cn]
        print(f"  {metric_en}: Doctor - Nurse = {diff:+.3f}")
    
    # Grade distribution
    print(f"\nData Distribution by Grade:")
    for grade in sorted(df['grade'].dropna().unique()):
        count = len(df[df['grade'] == grade])
        print(f"  Grade {grade}: {count} evaluations")
    
    # ICC summary
    if not stats_dict['icc_df'].empty:
        print(f"\nAverage ICC Values:")
        avg_icc = stats_dict['icc_df'].groupby(['Model', 'Group'])['ICC'].mean().unstack()
        print(avg_icc.round(3))
    
    # Correlation summary
    if not stats_dict['corr_df'].empty:
        print(f"\nAverage Doctor-Nurse Correlations by Model:")
        avg_corr = stats_dict['corr_df'].groupby('Model')['Correlation'].mean()
        for model, corr in avg_corr.items():
            print(f"  {model}: r = {corr:.3f}")
    
    # Boxplot statistics summary
    if 'boxplot_all_data' in plot_data_dict and not plot_data_dict['boxplot_all_data'].empty:
        print(f"\nBoxplot Statistics Summary (All Grades):")
        boxplot_stats = plot_data_dict['boxplot_all_data'].groupby(['Model', 'Group'])['Score'].agg(['mean', 'std', 'min', 'max', 'count']).round(3)
        print(boxplot_stats)
    
    # Show figures
    print("\n7. Displaying figure...")
    plt.show()
    
    print("\n" + "=" * 60)
    print("Analysis completed successfully!")
    print("=" * 60)
    
    return fig_main, stats_dict, plot_data_dict, file_paths, plot_files

# Execute main program
if __name__ == "__main__":
    try:
        # Check if save path exists
        if not os.path.exists(SAVE_PATH):
            print(f"Warning: Save path {SAVE_PATH} does not exist. Creating it...")
            os.makedirs(SAVE_PATH, exist_ok=True)
        
        # Run main analysis
        main_fig, stats, plot_data, file_paths, plot_files = main()
        
        # Print summary of saved files
        print("\n" + "=" * 60)
        print("Files Created Summary:")
        print("-" * 60)
        print("Statistical Results:")
        for key, path in file_paths.items():
            if path:
                print(f"  - {key}: {path}")
        
        print("\nPlot Data Files:")
        for key, path in plot_files.items():
            print(f"  - {key}: {path}")
        
        # Print additional information
        print("\n" + "=" * 60)
        print("Plot Data Available in plot_data_dict:")
        print("-" * 60)
        for plot_name in plot_data.keys():
            if isinstance(plot_data[plot_name], (pd.DataFrame, tuple)):
                if isinstance(plot_data[plot_name], tuple):
                    print(f"  - {plot_name}: tuple with {len(plot_data[plot_name])} elements")
                else:
                    df_shape = plot_data[plot_name].shape
                    print(f"  - {plot_name}: DataFrame with shape {df_shape}")
        
    except FileNotFoundError as e:
        print(f"\nError: File not found - {e}")
        print("Please check if the data files exist in the specified path.")
    except Exception as e:
        print(f"\nProgram execution error: {e}")
        print("\nDebug information:")
        import traceback
        traceback.print_exc()