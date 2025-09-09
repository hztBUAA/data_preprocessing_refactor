"""
Semantic text processor for descriptive text data.

This module handles the processing of descriptive text columns using semantic similarity,
extracted and modularized from the original script's process_description_column function.
"""

import os
import gc
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple, List
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from processors.base_processor import BaseProcessor
from config.settings import PROCESSING_CONFIG, SLASH_CATEGORIES, get_temp_file_path, get_output_file_path
from utils.logging_manager import LoggingManager
from utils.checkpoint_manager import CheckpointManager
from utils.resource_monitor import ResourceMonitor


class SemanticTextProcessor(BaseProcessor):
    """
    Processor for semantic text classification and encoding.
    
    Extracts functionality from the original script's process_description_column function
    (lines 390-557) while maintaining the exact same processing logic.
    """
    
    def __init__(self, logger: LoggingManager, resource_monitor: ResourceMonitor, 
                 checkpoint_manager: CheckpointManager):
        """Initialize the semantic text processor."""
        super().__init__(logger, checkpoint_manager, resource_monitor, "SemanticText")
        
        self.model = None
        self._model_loaded = False
        
        # Qwen模型相关属性
        self.qwen_model = None
        self.qwen_tokenizer = None
        self._qwen_model_loaded = False
        
        self.category_mappings: Dict[str, Dict[str, Dict[str, str]]] = {}
        self.encoding_maps: Dict[str, Dict[str, int]] = {}
        self.encoding_info: Dict[str, Dict[str, Any]] = {}
        
        self.similarity_threshold = PROCESSING_CONFIG['similarity_threshold']
    
    def _load_model(self):
        """Load the sentence transformer model if not already loaded."""
        if not self._model_loaded:
            try:
                from config.settings import SEMANTIC_CONFIG
                model_name = SEMANTIC_CONFIG['model_name']
                self.logger.log_info(f"{self.processor_name}: 加载语义模型: {model_name}")
                self.model = SentenceTransformer(model_name)
                self._model_loaded = True
                self.logger.log_info(f"{self.processor_name}: 语义模型加载完成")
            except Exception as e:
                self.logger.log_error(f"{self.processor_name}: 语义模型加载失败: {e}", exc_info=True)
                self.model = None
    
    def _load_qwen_model(self):
        """Load the Qwen model if not already loaded."""
        if not self._qwen_model_loaded:
            try:
                from config.settings import SEMANTIC_CONFIG
                
                if not SEMANTIC_CONFIG.get('use_qwen_model', False):
                    self.logger.log_info(f"{self.processor_name}: Qwen模型未启用")
                    return
                
                model_path = SEMANTIC_CONFIG.get('qwen_model_path', '/path/to/qwen-7b-chat')
                device = SEMANTIC_CONFIG.get('qwen_device', 'cuda')
                
                if not os.path.exists(model_path):
                    self.logger.log_error(f"{self.processor_name}: Qwen模型路径不存在: {model_path}")
                    return
                
                self.logger.log_info(f"{self.processor_name}: 加载Qwen模型: {model_path}")
                
                # 加载tokenizer
                self.qwen_tokenizer = AutoTokenizer.from_pretrained(
                    model_path, 
                    trust_remote_code=True
                )
                
                # 加载模型
                self.qwen_model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype=torch.float16 if device == 'cuda' else torch.float32,
                    device_map=device if device == 'cuda' else None,
                    trust_remote_code=True
                )
                
                if device == 'cpu':
                    self.qwen_model = self.qwen_model.to(device)
                
                self._qwen_model_loaded = True
                self.logger.log_info(f"{self.processor_name}: Qwen模型加载完成")
                
            except Exception as e:
                self.logger.log_error(f"{self.processor_name}: Qwen模型加载失败: {e}", exc_info=True)
                self.qwen_model = None
                self.qwen_tokenizer = None
    
    def _create_classification_prompt(self, text: str, category_descriptions: Dict[str, str]) -> str:
        """
        创建用于Qwen模型的分类提示词
        
        Args:
            text: 待分类的文本
            category_descriptions: 类别描述字典
            
        Returns:
            格式化的提示词
        """
        categories_list = []
        for category, description in category_descriptions.items():
            categories_list.append(f"- {category}: {description}")
        
        categories_text = "\n".join(categories_list)
        
        prompt = f"""你是一个专业的医学文本分类专家。请根据给定的医学检查报告文本，从以下类别中选择最匹配的类别。

待分类的医学文本：
{text}

可选择的类别及其描述：
{categories_text}

请仔细分析文本内容，选择最符合的类别。你的回答应该严格按照以下格式：
类别: [选择的类别名称]
置信度: [0.0-1.0之间的数字，表示你对这个分类的置信程度]
理由: [简要说明选择这个类别的理由]

请确保：
1. 类别名称必须完全匹配上述列表中的某个类别
2. 置信度是一个0.0到1.0之间的数字
3. 理由要简洁明了"""
        
        return prompt
    
    def _parse_qwen_response(self, response: str, category_descriptions: Dict[str, str]) -> Tuple[str, float, Dict[str, float]]:
        """
        解析Qwen模型的响应
        
        Args:
            response: Qwen模型的原始响应
            category_descriptions: 类别描述字典
            
        Returns:
            tuple: (最佳匹配的类别, 置信度, 所有类别的置信度字典)
        """
        try:
            # 提取类别
            category = ""
            confidence = 0.0
            
            lines = response.strip().split('\n')
            for line in lines:
                line = line.strip()
                if line.startswith('类别:'):
                    category = line.replace('类别:', '').strip()
                elif line.startswith('置信度:'):
                    try:
                        confidence = float(line.replace('置信度:', '').strip())
                    except ValueError:
                        confidence = 0.0
            
            # 验证类别是否在有效列表中
            if category not in category_descriptions:
                self.logger.log_warning(f"{self.processor_name}: Qwen返回的类别 '{category}' 不在有效列表中")
                return "", 0.0, {}
            
            # 创建所有类别的置信度字典（这里简化处理，只返回最佳匹配的置信度）
            similarities = {cat: 0.0 for cat in category_descriptions.keys()}
            similarities[category] = confidence
            
            return category, confidence, similarities
            
        except Exception as e:
            self.logger.log_error(f"{self.processor_name}: 解析Qwen响应失败: {e}")
            return "", 0.0, {}
    
    def _classify_with_qwen(self, text: str, category_descriptions: Dict[str, str]) -> Tuple[str, float, Dict[str, float]]:
        """
        使用Qwen模型进行文本分类
        
        Args:
            text: 待分类的文本
            category_descriptions: 类别描述字典
            
        Returns:
            tuple: (最佳匹配的类别, 置信度, 所有类别的置信度字典)
        """
        if not self._qwen_model_loaded:
            self._load_qwen_model()
        
        if self.qwen_model is None or self.qwen_tokenizer is None:
            self.logger.log_error(f"{self.processor_name}: Qwen模型未正确加载")
            return "", 0.0, {}
        
        try:
            from config.settings import SEMANTIC_CONFIG
            
            # 创建提示词
            prompt = self._create_classification_prompt(text, category_descriptions)
            
            # 编码输入
            inputs = self.qwen_tokenizer.encode(prompt, return_tensors="pt")
            if torch.cuda.is_available() and SEMANTIC_CONFIG.get('qwen_device', 'cuda') == 'cuda':
                inputs = inputs.cuda()
            
            # 生成响应
            with torch.no_grad():
                outputs = self.qwen_model.generate(
                    inputs,
                    max_length=SEMANTIC_CONFIG.get('qwen_max_length', 2048),
                    temperature=SEMANTIC_CONFIG.get('qwen_temperature', 0.1),
                    top_p=SEMANTIC_CONFIG.get('qwen_top_p', 0.9),
                    do_sample=True,
                    pad_token_id=self.qwen_tokenizer.eos_token_id
                )
            
            # 解码响应
            response = self.qwen_tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # 提取新生成的部分（去掉原始提示词）
            if prompt in response:
                response = response.split(prompt)[-1].strip()
            
            self.logger.log_info(f"{self.processor_name}: Qwen原始响应: {response}")
            
            # 解析响应
            return self._parse_qwen_response(response, category_descriptions)
            
        except Exception as e:
            self.logger.log_error(f"{self.processor_name}: Qwen模型推理失败: {e}", exc_info=True)
            return "", 0.0, {}
    
    def get_processor_config(self) -> Dict[str, Any]:
        """Get processor-specific configuration."""
        from config.settings import SEMANTIC_CONFIG
        
        return {
            'processor_type': 'semantic_text',
            'similarity_threshold': self.similarity_threshold,
            'model_loaded': self._model_loaded,
            'qwen_model_loaded': self._qwen_model_loaded,
            'use_qwen_model': SEMANTIC_CONFIG.get('use_qwen_model', False),
            'qwen_model_path': SEMANTIC_CONFIG.get('qwen_model_path', ''),
            'fallback_enabled': SEMANTIC_CONFIG.get('fallback_to_sentence_transformer', True),
            'slash_categories': SLASH_CATEGORIES
        }
    
    def preprocess_text(self, text: str) -> str:
        """预处理文本 (from original script lines 296-304)"""
        if pd.isna(text) or text is None:
            return ""
        
        text = str(text).strip()
        # 移除多余的空格
        text = ' '.join(text.split())
        return text
    
    def get_embedding_similarity(self, text1: str, text2: str) -> float:
        """计算两段文本的余弦相似度 (from original script lines 306-321)"""
        if not self._model_loaded:
            self._load_model()
        
        if self.model is None:
            return 0.0
        
        # 预处理文本
        text1 = self.preprocess_text(text1)
        text2 = self.preprocess_text(text2)
        
        if not text1 or not text2:
            return 0.0
        
        try:
            # 获取文本嵌入
            embedding1 = self.model.encode(text1, convert_to_tensor=True)
            embedding2 = self.model.encode(text2, convert_to_tensor=True)
            
            # 计算余弦相似度
            similarity = np.dot(embedding1, embedding2) / (np.linalg.norm(embedding1) * np.linalg.norm(embedding2))
            return float(similarity)
        except Exception as e:
            self.logger.log_error(f"{self.processor_name}: 计算相似度失败: {e}")
            return 0.0
    
    def classify_text_by_similarity(self, text: str, category_descriptions: Dict[str, str]) -> Tuple[str, float, Dict[str, float]]:
        """
        根据相似度对文本进行分类 (from original script lines 323-348)
        
        现在支持两种模式：
        1. Qwen模型模式：使用大语言模型进行智能分类
        2. Sentence-Transformer模式：使用传统的语义相似度计算
        
        Args:
            text: 待分类的文本
            category_descriptions: {category: description} 格式的字典，
                                 category是类别名，description是该类别的描述文本
        
        Returns:
            tuple: (最佳匹配的类别, 最佳匹配的相似度/置信度, 所有类别的相似度/置信度字典)
        """
        if not category_descriptions:
            return "", 0.0, {}
        
        try:
            from config.settings import SEMANTIC_CONFIG
            
            # 检查是否使用Qwen模型
            if SEMANTIC_CONFIG.get('use_qwen_model', False):
                self.logger.log_info(f"{self.processor_name}: 使用Qwen模型进行分类")
                
                # 使用Qwen模型进行分类
                category, confidence, similarities = self._classify_with_qwen(text, category_descriptions)
                
                # 如果Qwen模型失败且配置了回退，则使用sentence-transformer
                if not category and SEMANTIC_CONFIG.get('fallback_to_sentence_transformer', True):
                    self.logger.log_warning(f"{self.processor_name}: Qwen模型分类失败，回退到sentence-transformer")
                    return self._classify_with_sentence_transformer(text, category_descriptions)
                
                return category, confidence, similarities
            else:
                # 使用传统的sentence-transformer方法
                return self._classify_with_sentence_transformer(text, category_descriptions)
                
        except Exception as e:
            self.logger.log_error(f"{self.processor_name}: 分类过程中出现错误: {e}", exc_info=True)
            
            # 如果出现错误且配置了回退，则使用sentence-transformer
            if SEMANTIC_CONFIG.get('fallback_to_sentence_transformer', True):
                self.logger.log_warning(f"{self.processor_name}: 发生错误，回退到sentence-transformer")
                return self._classify_with_sentence_transformer(text, category_descriptions)
            
            return "", 0.0, {}
    
    def _classify_with_sentence_transformer(self, text: str, category_descriptions: Dict[str, str]) -> Tuple[str, float, Dict[str, float]]:
        """
        使用sentence-transformer进行传统语义相似度分类
        
        Args:
            text: 待分类的文本
            category_descriptions: 类别描述字典
            
        Returns:
            tuple: (最佳匹配的类别, 最佳匹配的相似度, 所有类别的相似度字典)
        """
        #TODO: text是比较杂乱的 可能包含很多句话  需要进行一次双向映射针对这里的description的每一个 找到text里面的以逗号分隔的一句话 来正确得出这个text相对于这个category description的真正分数
        
        # 计算每个类别的相似度
        similarities = {}
        for category, description in category_descriptions.items():
            similarity = self.get_embedding_similarity(text, description)
            similarities[category] = similarity
        
        # 找出相似度最高的类别
        if similarities:
            best_category = max(similarities.items(), key=lambda x: x[1])
            return best_category[0], best_category[1], similarities
        
        return "", 0.0, similarities
    
    def process_category_text(self, text: str, use_slash_format: bool = False) -> Dict[str, str]:
        """
        统一处理分类文本 (from original script lines 235-258)
        
        Args:
            text: 分类文本
            use_slash_format: 是否使用斜杠分隔格式
        
        Returns:
            dict: 对于斜杠格式返回 {value: value}
                 对于分号格式返回 {category: description}
        """
        if use_slash_format:
            values = [v.strip() for v in text.split('/')]
            return {value: value for value in values}
        
        categories = {}
        for part in text.split('；'):
            if '（' in part:
                category, descriptions = part.split('（')
                descriptions = descriptions.rstrip('）')
                category = category.strip()
                # 将所有描述作为一个整体与类别对应
                categories[category] = descriptions.replace('、', '，')
        return categories
    
    def split_main_category(self, df_vars_plain_text: pd.DataFrame, main_category: str) -> Dict[str, Dict[str, str]]:
        """
        拆分大类别变量 (from original script lines 260-287)
        
        Returns:
            dict: {
                var_name: {
                    category1: description1,
                    category2: description2,
                    ...
                }
            }
        """
        try:
            main_var_row = df_vars_plain_text[df_vars_plain_text['原变量'] == main_category].iloc[0]
            
            category_start_idx = main_var_row.name
            next_main_var_idx = df_vars_plain_text[df_vars_plain_text['原变量'].notna()][df_vars_plain_text[df_vars_plain_text['原变量'].notna()].index > category_start_idx].index
            category_end_idx = next_main_var_idx[0] if len(next_main_var_idx) > 0 else len(df_vars_plain_text)
            
            sub_vars = df_vars_plain_text.iloc[category_start_idx:category_end_idx]
            
            result_dict = {}
            for _, row in sub_vars.iterrows():
                var_name = row['变量名']
                if pd.notna(var_name):
                    use_slash_format = main_category in SLASH_CATEGORIES
                    result_dict[var_name] = self.process_category_text(row['分类'], use_slash_format)
            
            return result_dict
            
        except Exception as e:
            self.logger.log_error(f"{self.processor_name}: 拆分主类别 {main_category} 失败: {e}", exc_info=True)
            return {}
    
    def _convert_to_serializable(self, obj: Any) -> Any:
        """Convert objects to JSON serializable format."""
        if isinstance(obj, dict):
            return {k: self._convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._convert_to_serializable(x) for x in obj]
        elif hasattr(obj, 'item'):  # numpy types
            return obj.item()
        elif hasattr(obj, 'tolist'):  # numpy arrays
            return obj.tolist()
        elif pd.isna(obj):
            return None
        return obj
    
    def process_description_column(self, df: pd.DataFrame, df_vars_plain_text: pd.DataFrame, 
                                 main_category: str, threshold: float = None) -> pd.DataFrame:
        """
        处理数据集中的描述文本列，并进行数字编码 (from original script lines 390-557)
        
        Args:
            df: Input DataFrame
            df_vars_plain_text: Plain text variables definition DataFrame
            main_category: Main category to process
            threshold: Similarity threshold (uses config default if None)
            
        Returns:
            DataFrame with encoded semantic variables
        """
        if threshold is None:
            threshold = self.similarity_threshold
        
        self.logger.log_info(f"{self.processor_name}: 开始处理 {main_category}")
        
        # 检查是否存在临时文件
        temp_file = get_temp_file_path(f'{main_category}_processed.csv')
        start_idx = 0
        
        if temp_file.exists():
            self.logger.log_info(f"{self.processor_name}: 发现临时文件: {temp_file}")
            try:
                df_temp = pd.read_csv(temp_file, encoding='gbk')
                start_idx = len(df_temp)
                self.logger.log_info(f"{self.processor_name}: 将从索引 {start_idx} 继续处理（总数据量：{len(df)}）")
            except Exception as e:
                self.logger.log_error(f"{self.processor_name}: 读取临时文件失败: {e}")
                start_idx = 0
        
        category_mappings = self.split_main_category(df_vars_plain_text, main_category)
        if not category_mappings:
            self.logger.log_warning(f"{self.processor_name}: 未找到 {main_category} 的映射信息")
            return df
        
        self.logger.log_info(f"{self.processor_name}: 类别映射信息:")
        for var_name, mapping in category_mappings.items():
            self.logger.log_info(f"{self.processor_name}: {var_name}: {len(mapping)} 个类别")
            for category, description in mapping.items():
                self.logger.log_info(f"{self.processor_name}: 类别: {category} -> 描述: {description}")
        
        # 创建编码映射和编码信息
        encoding_maps = {}
        encoding_info = {}
        
        # 为每个变量创建编码映射
        for var_name, mapping in category_mappings.items():
            categories = list(mapping.keys())
            encoding_maps[var_name] = {category: i+1 for i, category in enumerate(categories)}
            
            # 记录编码映射信息
            encoding_info[var_name] = {
                'mapping': self._convert_to_serializable(encoding_maps[var_name]),
                'categories': categories,
                'descriptions': mapping
            }
        
        # 初始化结果字典，使用None填充整个长度
        results = {var_name: [None] * len(df) for var_name in category_mappings.keys()}
        
        # 如果有临时文件，加载已处理的结果
        if start_idx > 0:
            try:
                df_temp = pd.read_csv(temp_file, encoding='gbk')
                for var_name in category_mappings.keys():
                    if var_name in df_temp.columns:
                        results[var_name][:start_idx] = df_temp[var_name].tolist()
                        self.logger.log_info(f"{self.processor_name}: 已加载 {var_name} 的历史处理结果：{start_idx} 条记录")
            except Exception as e:
                self.logger.log_error(f"{self.processor_name}: 加载历史结果失败: {e}")
        
        processing_info = {var_name: {
            'total_processed': start_idx,
            'successful_mappings': 0,
            'null_values': 0,
            'value_counts': {}
        } for var_name in category_mappings.keys()}
        
        try:
            # 从上次处理的位置继续
            for idx, row in tqdm(df.iloc[start_idx:].iterrows(), total=len(df)-start_idx, desc=f"Processing {main_category}"):
                text = row[main_category]
                code_date = row.get('code_date', '')
                
                self.logger.log_info(f"{self.processor_name}: 处理第 {idx+1}/{len(df)} 条记录")
                self.logger.log_info(f"{self.processor_name}: 原始文本: {text}")
                
                if self.resource_monitor.check_shutdown_requested():
                    self.logger.log_info(f"{self.processor_name}: 检测到关闭请求，停止处理")
                    break
                
                self.check_resources_and_checkpoint()
                
                for var_name, mapping in category_mappings.items():
                    processing_info[var_name]['total_processed'] += 1
                    
                    if pd.isna(text):
                        results[var_name][idx] = None
                        processing_info[var_name]['null_values'] += 1
                        self.logger.log_info(f"{self.processor_name}: {var_name}: 空值")
                        continue
                    
                    # 使用classify_text_by_similarity进行分类
                    category_result, similarity, similarities = self.classify_text_by_similarity(text, mapping)
                    
                    if similarity < threshold:
                        encoded_value = None
                        self.logger.log_info(f"{self.processor_name}: {var_name}: 未找到匹配（相似度 {similarity:.4f} < {threshold}）")
                    else:
                        # 将分类结果转换为数字编码
                        encoded_value = encoding_maps[var_name][category_result]
                        processing_info[var_name]['successful_mappings'] += 1
                        processing_info[var_name]['value_counts'][category_result] = \
                            processing_info[var_name]['value_counts'].get(category_result, 0) + 1
                        self.logger.log_info(f"{self.processor_name}: {var_name}: 匹配到类别 '{category_result}'（相似度: {similarity:.4f}）")
                        self.logger.log_info(f"{self.processor_name}: 对应描述: {mapping[category_result]}")
                        self.logger.log_info(f"{self.processor_name}: 编码值: {encoded_value}")
                    
                    results[var_name][idx] = encoded_value
                    
                    self.logger.add_semantic_log(
                        code_date=str(code_date),
                        text=str(text),
                        var_name=var_name,
                        result=category_result,
                        similarity=similarity,
                        all_similarities=similarities,
                        category_descriptions=mapping
                    )
                
                self.update_processing_statistics(success=True)
                
                # 每处理100条记录保存一次临时结果
                if (idx - start_idx + 1) % 100 == 0:
                    try:
                        df_temp = df.copy()
                        for var_name, values in results.items():
                            df_temp[var_name] = values
                        df_temp.to_csv(temp_file, index=False, encoding='gbk')
                        self.logger.log_info(f"{self.processor_name}: 已保存临时结果到：{temp_file}")
                        
                        for var_name in category_mappings.keys():
                            success_rate = (processing_info[var_name]['successful_mappings'] / 
                                          max(processing_info[var_name]['total_processed'], 1) * 100)
                            self.logger.log_info(f"{self.processor_name}: {var_name}: 成功率 {success_rate:.2f}%")
                        
                        # 强制执行垃圾回收
                        gc.collect()
                    except Exception as e:
                        self.logger.log_error(f"{self.processor_name}: 保存临时结果失败: {e}")
        
        except Exception as e:
            self.logger.log_error(f"{self.processor_name}: 处理过程中出现错误: {e}", exc_info=True)
            # 保存当前进度
            try:
                df_temp = df.copy()
                for var_name, values in results.items():
                    df_temp[var_name] = values
                df_temp.to_csv(temp_file, index=False, encoding='gbk')
                self.logger.log_info(f"{self.processor_name}: 已保存临时结果到：{temp_file}")
            except Exception as save_e:
                self.logger.log_error(f"{self.processor_name}: 保存临时结果失败: {save_e}")
            raise e
        
        df_result = df.copy()
        for var_name, values in results.items():
            df_result[f"{var_name}"] = values
            
            self.logger.log_info(f"{self.processor_name}: {var_name} 处理统计：")
            self.logger.log_info(f"{self.processor_name}: 总处理数: {processing_info[var_name]['total_processed']}")
            self.logger.log_info(f"{self.processor_name}: 成功映射数: {processing_info[var_name]['successful_mappings']}")
            self.logger.log_info(f"{self.processor_name}: 空值数: {processing_info[var_name]['null_values']}")
            
            for value, count in processing_info[var_name]['value_counts'].items():
                self.logger.log_info(f"{self.processor_name}: {value}: {count}")
            
            # 记录编码映射信息
            for category, code in encoding_maps[var_name].items():
                self.logger.log_info(f"{self.processor_name}: 编码映射 {category}: {code}")
        
        # 保存编码映射信息
        try:
            encoding_info_file = get_output_file_path(f'encoding_info_{main_category}.json')
            with open(encoding_info_file, 'w', encoding='utf-8') as f:
                json.dump(encoding_info, f, ensure_ascii=False, indent=2)
            self.logger.log_info(f"{self.processor_name}: 已保存编码映射信息到：{encoding_info_file}")
        except Exception as e:
            self.logger.log_error(f"{self.processor_name}: 保存编码映射信息失败: {e}")
        
        # 处理完成后删除临时文件
        try:
            if temp_file.exists():
                temp_file.unlink()
                self.logger.log_info(f"{self.processor_name}: 已删除临时文件：{temp_file}")
        except Exception as e:
            self.logger.log_error(f"{self.processor_name}: 删除临时文件失败: {e}")
        
        self.encoding_info[main_category] = encoding_info
        self.encoding_maps[main_category] = encoding_maps
        
        return df_result
    
    def process_data(self, data: pd.DataFrame, df_vars_plain_text: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """
        Process all semantic text data (main processing function).
        
        Args:
            data: Input DataFrame to process
            df_vars_plain_text: Plain text variables definition DataFrame
            **kwargs: Additional processing parameters
            
        Returns:
            Processed DataFrame with encoded semantic variables
        """
        if not self.validate_input_data(data, required_columns=['code_date']):
            raise ValueError("输入数据验证失败")
        
        if df_vars_plain_text is None or df_vars_plain_text.empty:
            raise ValueError("纯文本变量定义数据为空")
        
        try:
            self.logger.log_info(f"{self.processor_name}: 开始处理描述文本数据")
            
            main_categories = df_vars_plain_text[df_vars_plain_text['原变量'].notna()]['原变量'].unique()
            df_processed = data.copy()
            self.current_data = df_processed
            
            self.logger.log_info(f"{self.processor_name}: 找到 {len(main_categories)} 个主类别: {list(main_categories)}")
            
            try:
                initial_state_file = get_temp_file_path('initial_state.csv')
                df_processed.to_csv(initial_state_file, index=False, encoding='gbk')
                self.logger.log_info(f"{self.processor_name}: 已保存初始状态到: {initial_state_file}")
            except Exception as e:
                self.logger.log_error(f"{self.processor_name}: 保存初始状态失败: {e}")
            
            for category in tqdm(main_categories, desc="Processing main categories"):
                if category in df_processed.columns:
                    self.logger.log_info(f"{self.processor_name}: 开始处理 {category}...")
                    try:
                        df_processed = self.process_description_column(df_processed, df_vars_plain_text, category)
                        self.current_data = df_processed
                        
                        if self.resource_monitor.check_shutdown_requested():
                            self.logger.log_info(f"{self.processor_name}: 检测到关闭请求，停止处理")
                            break
                            
                    except Exception as e:
                        if not self.handle_processing_error(e, f"处理类别 {category}"):
                            break
                        self.logger.log_info(f"{self.processor_name}: 将继续处理下一个类别...")
                        continue
                else:
                    self.logger.log_warning(f"{self.processor_name}: 类别 {category} 不存在于数据中")
            
            self.logger.log_info(f"{self.processor_name}: 描述文本数据处理完成")
            return df_processed
            
        except Exception as e:
            self.logger.log_error(f"{self.processor_name}: 处理数据时出错: {e}", exc_info=True)
            raise
    
    def get_encoding_info(self) -> Dict[str, Dict[str, Any]]:
        """Get encoding information for all processed categories."""
        return self.encoding_info.copy()
    
    def get_encoding_maps(self) -> Dict[str, Dict[str, Dict[str, int]]]:
        """Get encoding maps for all processed categories."""
        return self.encoding_maps.copy()
