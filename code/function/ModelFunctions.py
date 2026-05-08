import json
import time
import pandas as pd

def format_case(case, feature_cols):
    """格式化案例展示"""
    features = ", ".join(f"{col}: {case[col]}" for col in feature_cols)
    return (f"{features} | "
            f"真实: {case['true_level']}, 预测: {case['predicted_level']}")

def build_enhanced_prompt(candidate_rules, error_cases, feature_cols, target_level):
    """构建增强版提示"""
    # 精选规则展示
    rules_str = "\n".join([
        f"{i+1}. {rule.get('condition')} [覆盖: {rule.get('covered_rules', 0)}条, 置信度: {rule.get('avg_confidence', 0):.2f}]"
        for i, rule in enumerate(candidate_rules)
    ]) if candidate_rules else "无可用候选规则"
    
    # 错误案例展示 - 修复：使用 DataFrame 的 iterrows() 方法
    case_str = "### 预测过高的案例（模型评估比实际更严重）:\n"
    case_str += "\n".join(
        f"- {format_case(row, feature_cols)}"
        for _, row in error_cases.iterrows() 
        if row['predicted_level'] < target_level
    )
    
    case_str += "\n\n### 预测过低的案例（模型评估比实际更轻微）:\n"
    case_str += "\n".join(
        f"- {format_case(row, feature_cols)}"
        for _, row in error_cases.iterrows() 
        if row['predicted_level'] > target_level
    )
    
    # 特征词典
    feature_dict = {
        "意识 (AVPU评分)": "0: 清醒(Alert), 1: 对声音有反应(React to Voice), 2: 对疼痛有反应(React to Pain), 3: 无反应(Unresponsive)",
        "MEWS评分": "分数越高代表病情越严重",
        "疼痛评分": "分数越高代表疼痛越剧烈",
        "性别": "1: 男性, 0: 女性",
        "生命体征参考范围": "体温(36-37°C), 脉搏(60-100次/分), 呼吸(12-20次/分), 血压(90/60-140/90mmHg), 血氧饱和度(>95%)",
        "预检分级": "1级：最严重危急, 2级：其次严重, 3级：较危急，4级：不危急"
    }
    
    # 构建完整提示
    prompt = f"""
您是一位临床决策支持系统专家，正在优化病情分级模型。当前聚焦优化对 **{target_level}级**患者的识别。

## 临床背景知识:
{feature_dict['生命体征参考范围']}
{feature_dict['预检分级']}

## 特征定义说明:
{feature_dict['意识 (AVPU评分)']}
{feature_dict['MEWS评分']}
{feature_dict['疼痛评分']}
{feature_dict['性别']}


## 当前问题分析:
我们观察到模型在识别{target_level}级患者时存在两类错误：
1. **预测过高**：实际为{target_level}级但被预测为更严重级别 
1. **预测过低**：实际为{target_level}级但被预测为更轻微级别

## 候选规则摘要:
{rules_str}

## 代表性错误案例:
{case_str}

## 您的任务：
基于以上分析，开发**10条**精确的新规则来改善{target_level}级识别,如果是1级患者，则只有预测过低的情况，其他会有预测过高和预测过低两种情况：

### 改进策略：

1. 对于**预测过高**案例：添加阻止过早升级的条件
    - 寻找"看似严重实为中度"的特征组合
    - 示例：当患者有[单一异常指标]但[其他指标正常]时 
2.对于**预测过低**案例：添加捕捉中度风险的条件
   - 寻找"看似正常实为中度风险"的特征组合
   - 示例：当患者[多项指标临界异常]或[有基础疾病风险]时

### 规则要求：
- 每项条件必须具有临床合理性
- 使用特征定义中的正确语义（特别注意意识评分）
- 规则格式：用AND连接原子条件，例如：`(意识 = 3) AND (年龄 > 65) AND (收缩压 > 140)`

### 输出格式：
<新规则>
规则: [精确的条件表达式]
理由: [50字内说明临床依据及针对的错误类型]
</新规则>
"""
    return prompt


def predict_with_api(client, model, prompt):
    """通过DeepSeek-R1 API进行推理"""
    for attempt in range(3):  # 重试机制
        try:
            completion = client.chat.completions.create(
                model=model,  # 使用正确的模型名称
                messages=[
                    {"role": "user", "content": prompt}
                ],
                stream=True,
            )
            
            reasoning_content = ""  # 用于存储推理过程
            response = ""  # 用于存储最终回复内容
            is_answering = False  # 用于标记是否开始回答
            
            for chunk in completion:
                if chunk.choices:
                    delta = chunk.choices[0].delta
                    if hasattr(delta, 'reasoning_content') and delta.reasoning_content is not None:
                        reasoning_content += delta.reasoning_content
                    elif hasattr(delta, 'content') and delta.content is not None:
                        if delta.content != "" and not is_answering:
                            is_answering = True
                        response += delta.content
            
            # 返回完整的响应内容
            # print(reasoning_content.strip())
            # print(response.strip())
            return reasoning_content.strip(), response.strip()
        except Exception as e:
            print(f"API调用失败(尝试{attempt+1}): {str(e)}")
            time.sleep(2)
    return "API_ERROR"


def parse_llm_output(output):
    """解析大模型输出"""
    refined_rules = []
    current_rule = {}
    capture_next_line = False  # 用于捕获规则描述
    
    for line in output.split('\n'):
        line = line.strip()
        
        # 识别规则开始
        if line.lower().startswith(('<rule index>', 'rule', '规则')):
            # 完成上一个规则的收集
            if current_rule:
                refined_rules.append(current_rule)
                current_rule = {}
                
            # 如果是简写形式
            if ':' in line:
                parts = line.split(':', 1)
                if len(parts) > 1:
                    current_rule['rule'] = parts[1].strip()
        
        # 捕获规则描述
        elif line.lower().startswith('理由') or line.lower().startswith('rationale'):
            if ':' in line:
                parts = line.split(':', 1)
                if len(parts) > 1:
                    current_rule['rationale'] = parts[1].strip()
            else:
                capture_next_line = True  # 如果理由在下一行
        
        # 捕获规则
        elif not current_rule.get('rule') and ('<' in line or '>' in line or 'AND' in line or '且' in line):
            # 尝试识别规则行
            if line.startswith('(') or ' AND ' in line:
                current_rule['rule'] = line
            elif capture_next_line:  # 如果预期是理由
                current_rule['rationale'] = line
                capture_next_line = False
    
    # 添加最后一个规则
    if current_rule:
        refined_rules.append(current_rule)
    
    return refined_rules


def run_model_api(client, model, level):
    feature_names = ['年龄', '性别', '体温', '脉搏','呼吸','血氧饱和度',
                     '意识', 'MEWS评分','疼痛评分','收缩压', '舒张压']

    error_cases_df = pd.read_csv(f'./data/misclassified_true_{level}.csv')
    with open(f'./rule/rules_candidate_level_{level}.json', 'r') as f:
            candidate_rules = json.load(f)["rules"]

    print("\n===== 构造Prompt =====")
    prompt = build_enhanced_prompt(candidate_rules, error_cases_df, feature_names, level)

    reasoning_content, llm_output = predict_with_api(client, model, prompt)

    refined_rules = parse_llm_output(llm_output)

    result = {
        "category": f"level{level}",
        "refined_rules": refined_rules,
        "llm_output": reasoning_content  # 保存原始模型思考过程
    }

    with open(f'./rule/rules_model_level_{level}.json', 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)