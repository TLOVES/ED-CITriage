import json
import os
from collections import defaultdict

class RuleLoader:
    def __init__(self, rules_dir):
        self.rules_dir = rules_dir
        self.combined_rules = []
        self.category_stats = defaultdict(int)
        
    def load_all_rules(self):
        """加载并合并所有类别的规则"""
        for filename in os.listdir(self.rules_dir):
            if not filename.endswith('.json'):
                continue
                
            filepath = os.path.join(self.rules_dir, filename)
            
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    file_data = json.load(f)
                
                # 处理新的文件格式
                category = file_data.get('category', 'unknown')
                refined_rules = file_data.get('refined_rules', [])
                
                processed_rules = self._process_rules(refined_rules, category)
                self.combined_rules.extend(processed_rules)
                self.category_stats[category] += len(processed_rules)
                
                print(f"已加载 {filename}: {len(processed_rules)} 条规则")
                
            except Exception as e:
                print(f"加载文件 {filename} 时出错: {str(e)}")
                continue
                
        return self.combined_rules
    
    def _process_rules(self, rules_data, category):
        """处理规则数据"""
        processed_rules = []
        
        for rule_item in rules_data:
            # 提取规则文本
            rule_text = rule_item.get('rule', '')
            
            # 跳过描述性文本，只处理实际规则
            if not rule_text.startswith('(') or not (')' in rule_text):
                continue
                
            # 创建规则对象
            rule_obj = {
                'rule': rule_text,
                'target_class': category
            }
            
            # 添加额外信息（如果有）
            if 'rationale' in rule_item:
                rule_obj['rationale'] = rule_item['rationale']
                
            processed_rules.append(rule_obj)
            
        return processed_rules