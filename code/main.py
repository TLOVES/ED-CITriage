import pandas as pd
import numpy as np
import os
import json
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from openai import OpenAI
import function.Functions as fun
import function.RuleFunctions as rfun
import function.ModelFunctions as mfun
from function.RuleLoader import RuleLoader
import pickle

def main_experiment(experiment_id, random_seed):
    """
    执行单次完整实验流程
    :param experiment_id: 实验ID（用于保存结果）
    :param random_seed: 随机种子
    """
    print(f"===== 开始实验 #{experiment_id} (种子: {random_seed}) =====")
    
    # # 1. 配置参数
    data_path = "/data/sunjing/ed_zju/data/2024/2024ed_jf_processed2.csv"
    label_col = '预检分级'
    feature_cols = ['年龄', '性别', '体温', '脉搏', '呼吸', '血氧饱和度','意识',
                     'MEWS评分', '疼痛评分', '收缩压', '舒张压']
    
    # 2. 读取数据并做特征工程
    df = pd.read_csv(data_path)
    df = fun.feature_engineering(df)
    
    # 3. 划分数据 (使用不同的随机种子)
    X_train, X_val, X_test1, y_train, y_val, y_test1 = fun.split_and_combine_data(
        df, label_col, feature_cols, random_state=random_seed
    )
    
    # 4. 训练随机森林模型
    rf_model = RandomForestClassifier(
        n_estimators=100, 
        max_depth=20, 
        random_state=random_seed, 
        n_jobs=-1
    )
    
    rf_val_acc, rf_test1_acc, y_val_pred_rf, y_test1_pred_rf = fun.train_and_evaluate(
        rf_model, X_train, X_val, X_test1, y_train, y_val, y_test1
    )
    
    print(f"随机森林验证集准确率: {rf_val_acc:.4f}, 测试集准确率: {rf_test1_acc:.4f}")
    
    # 5. 收集误判样本
    miscases_by_true_label = fun.collect_misclassified_cases(
        model=rf_model,
        X_val=X_val,
        y_val=y_val,
        feature_cols=feature_cols,
        label_col=label_col,
        top_k_per_case=200
    )
    
    # # # # # # 6. 保存结果
    exp_dir = f"./experiments/2024/gemini/2/exp_{experiment_id}"
    os.makedirs(exp_dir, exist_ok=True)
    
    # 保存误判样本
    mis_dir = os.path.join(exp_dir, "misclassified_cases")
    os.makedirs(mis_dir, exist_ok=True)
    for true_label, df_err in miscases_by_true_label.items():
        out_path = os.path.join(mis_dir, f"misclassified_true_{true_label}.csv")
        df_err.to_csv(out_path, encoding='utf-8-sig')
    
    # 保存数据集
    data_dir = os.path.join(exp_dir, "datasets")
    os.makedirs(data_dir, exist_ok=True)
    train_df = pd.concat([X_train, y_train], axis=1)
    val_df = pd.concat([X_val, y_val], axis=1)
    test1_df = pd.concat([X_test1, y_test1], axis=1)
    
    train_df.to_csv(os.path.join(data_dir, "train_data.csv"), encoding='utf-8-sig')
    val_df.to_csv(os.path.join(data_dir, "val_data.csv"), encoding='utf-8-sig')
    test1_df.to_csv(os.path.join(data_dir, "test1_data.csv"), encoding='utf-8-sig')
    
    # # 7. 提取初始规则
    rf_model.fit(X_train, y_train)  # 确保在完整训练集上训练
    rules_v1 = fun.extract_rules(rf_model, feature_cols)
    
    # 保存初始规则
    rules_dir = os.path.join(exp_dir, "initial_rules")
    os.makedirs(rules_dir, exist_ok=True)
    for level in [1, 2, 3, 4]:
        level_rules = [r for r in rules_v1 if r['level'] == level]
        level_rules.sort(key=lambda r: r['confidence'], reverse=True)
        
        filename = os.path.join(rules_dir, f"rules_level_{level}.json")
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(
                {
                    "level": level,
                    "count": len(level_rules),
                    "rules": level_rules
                },
                f,
                ensure_ascii=False,
                indent=2
            )
    ##分别对提取的规则按类别得到候选规则类别1，2，3，4
    rfun.extract_rules(rules_dir)

    # # 8. 规则精炼流程
    def predict_with_api(prompt):
        """通过API进行推理"""
        # client = OpenAI(
        #     api_key="sk-5c349b358a4e4807becf55e8a72287af",
        #     base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        # )
        client = OpenAI(api_key="sk-CptSqAYluT6IV8vq199892F3C3914f679c084c6a2c46356a", 
                        base_url="https://kfcv50.link/v1")

        for attempt in range(3):
            try:
                completion = client.chat.completions.create(
                    model="gemini-3-pro-preview",
                    messages=[{"role": "user", "content": prompt}],
                    stream=True,
                    temperature=0.1,
                    top_p=0.0
            )
                response = ""
                for chunk in completion:
                    if chunk.choices and chunk.choices[0].delta.content:
                        response += chunk.choices[0].delta.content
                return response.strip()
                # response = completion.choices[0].message
                # return response
            except Exception as e:
                print(f"API调用失败(尝试{attempt+1}): {str(e)}")
                time.sleep(2)
        return "API_ERROR"
    
    # # # # 对每个类别进行规则精炼
    refined_rules_dir = os.path.join(exp_dir, "refined_rules")
    os.makedirs(refined_rules_dir, exist_ok=True)
    
    for level in [1, 2, 3]:
        print(f"\n===== 精炼 {level} 级规则 =====")
        
        # 读取误判样本
        error_path = os.path.join(mis_dir, f"misclassified_true_{level}.csv")
        error_cases_df = pd.read_csv(error_path)
        
        # 读取候选规则
        rule_path = os.path.join(rules_dir, f"rules_candidate_level_{level}.json")
        with open(rule_path, 'r') as f:
            candidate_rules = json.load(f)["rules"]
        
        # 构建并发送Prompt
        prompt = mfun.build_enhanced_prompt(candidate_rules, error_cases_df, feature_cols, level)
        llm_output = predict_with_api(prompt)
        
        # 解析输出并保存
        refined_rules = mfun.parse_llm_output(llm_output)
        
        result = {
            "category": level,
            "refined_rules": refined_rules,
            "llm_output": llm_output
        }
        
        out_path = os.path.join(refined_rules_dir, f"level_{level}_refined_rules.json")
        with open(out_path, 'w') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
    
    # 9. 合并精炼规则
    loader = RuleLoader(refined_rules_dir)
    all_refined_rules = loader.load_all_rules()
    
    combined_path = os.path.join(refined_rules_dir, "combined_rules.json")
    with open(combined_path, 'w', encoding='utf-8') as f:
        json.dump(all_refined_rules, f, ensure_ascii=False, indent=2)

    # 10. 在多个测试集上评估规则
    test_sets = {
        "test1": test1_df,
        # "test1": pd.read_csv("/home/zju/sunjing/python/all_3/exp_bj/exp_3/datasets/test1_data.csv"),
        "bj_test": pd.read_csv("./data/test/bj_03.csv"),
        "jf_test": pd.read_csv("./data/test/jf_testset.csv")
    }
    
    # 加载专家规则
    expert_rules = fun.get_expert_rules()

    # 创建规则集
    rules_set1 = expert_rules[0:10] + [obj for obj in all_refined_rules if obj['target_class'] == 1]
    rules_set2 = expert_rules[10:16] + [obj for obj in all_refined_rules if obj['target_class'] == 2]
    rules_set3 = expert_rules[16:18] + [obj for obj in all_refined_rules if obj['target_class'] == 3]
    rules_set4 = [expert_rules[18]]
    
    # 评估每个测试集
    results = {}
    for test_name, test_df in test_sets.items():
        print(f"\n===== 在 {test_name} 上评估规则 =====")
        
        # 特征工程
        test_data = fun.feature_engineering(test_df[feature_cols + [label_col]])
        
        # 计算分类指标
        class_best_counts, confusion_matrix = fun.calculate_classification_metrics_from_rules(
            test_data, [rules_set1, rules_set2, rules_set3, rules_set4]
        )
        
        # 保存结果
        results[test_name] = {
            "class_best_counts": class_best_counts,
            "confusion_matrix": confusion_matrix
        }
    
    # 保存评估结果
    eval_path = os.path.join(exp_dir, "evaluation_results.pkl")
    with open(eval_path, 'wb') as f:
        pickle.dump(results, f)
    
    print(f"===== 实验 #{experiment_id} 完成 =====")

# random_seed = np.random.randint(2, 10000)
# main_experiment(1, random_seed)

def run_multiple_experiments(n_experiments=20):
    """运行多次实验"""
    for i in range(1, n_experiments + 1):
        # 使用不同的随机种子
        random_seed = np.random.randint(1, 10000)
        main_experiment(i, random_seed)
        print(f"\n{'='*50}\n")

run_multiple_experiments(30)

