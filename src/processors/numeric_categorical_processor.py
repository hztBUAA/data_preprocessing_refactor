"""
Numeric and categorical data processor.

This module handles the processing of numeric and categorical variables,
extracted and modularized from the original script's process_numeric_and_categorical function.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple, List
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from processors.base_processor import BaseProcessor
from config.settings import PROCESSING_CONFIG, SLASH_CATEGORIES
from utils.logging_manager import LoggingManager
from utils.checkpoint_manager import CheckpointManager
from utils.resource_monitor import ResourceMonitor


class NumericCategoricalProcessor(BaseProcessor):
    """
    Processor for numeric and categorical data encoding.
    
    Extracts functionality from the original script's process_numeric_and_categorical function
    (lines 124-226) while maintaining the exact same processing logic.
    """
    
    def __init__(self, logger: LoggingManager, checkpoint_manager: CheckpointManager, 
                 resource_monitor: ResourceMonitor):
        """Initialize the numeric/categorical processor."""
        super().__init__(logger, checkpoint_manager, resource_monitor, "NumericCategorical")
        
        self.model = None
        self._model_loaded = False
        
        self.encoding_maps: Dict[str, Dict[str, int]] = {}
        self.encoding_info: Dict[str, Dict[str, Any]] = {}
    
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
    
    def get_processor_config(self) -> Dict[str, Any]:
        """Get processor-specific configuration."""
        return {
            'processor_type': 'numeric_categorical',
            'bmi_thresholds': PROCESSING_CONFIG['bmi_thresholds'],
            'semantic_similarity_threshold': 0.6,
            'model_loaded': self._model_loaded
        }
    
    def classify_bmi(self, bmi_value: Any) -> Tuple[Any, str]:
        """
        根据WHO标准对BMI值进行分类 (from original script lines 100-119)
        返回: (encoded_value, mapping_used)
        """
        if pd.isna(bmi_value):
            return np.nan, "null_value"
        
        try:
            bmi = float(bmi_value)
            thresholds = PROCESSING_CONFIG['bmi_thresholds']
            
            if bmi < thresholds['underweight']:
                return 2, f"bmi_classification(<{thresholds['underweight']})"
            elif thresholds['underweight'] <= bmi < thresholds['normal']:
                return 1, f"bmi_classification({thresholds['underweight']}-{thresholds['normal']})"
            elif thresholds['normal'] <= bmi < thresholds['overweight']:
                return 3, f"bmi_classification({thresholds['normal']}-{thresholds['overweight']})"
            else:
                return 4, f"bmi_classification(>={thresholds['overweight']})"
        except (ValueError, TypeError):
            return np.nan, "invalid_bmi_value"
    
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
    
    def _convert_to_serializable(self, obj: Any) -> Any:
        """Convert objects to JSON serializable format (from original script lines 47-61)."""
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
    
    def create_encoding_maps(self, df_var: pd.DataFrame) -> Dict[str, Dict[str, int]]:
        """
        Create encoding maps for categorical variables (from original script lines 136-162).
        
        Args:
            df_var: Variable definition DataFrame
            
        Returns:
            Dictionary mapping variable names to their encoding maps
        """
        encoding_maps = {}
        
        # 获取所有分类文本类型的变量
        categorical_vars = df_var[df_var['类型'] == '分类文本']
        
        self.logger.log_info(f"{self.processor_name}: 创建编码映射，共 {len(categorical_vars)} 个分类变量")
        
        # 为每个分类文本变量创建编码映射
        for _, row in tqdm(categorical_vars.iterrows(), desc="Creating encoding maps", total=len(categorical_vars)):
            var_name = row['变量名']
            if pd.isna(var_name):  # 跳过空变量名
                continue
            
            try:
                # 从类别说明中提取类别列表
                category_desc = str(row['类别']) if pd.notna(row['类别']) else ''
                category_desc = category_desc.replace('，', ',')
                
                # 获取1-7列中的非空值
                categories_from_columns = row[['1', '2', '3', '4', '5', '6', '7']].dropna().tolist()
                
                # 确定使用哪个来源的类别
                if category_desc and category_desc.strip() != 'nan':
                    if ',' in category_desc:
                        categories = [cat.strip() for cat in category_desc.split(',') if cat.strip()]
                    else:
                        categories = [category_desc.strip()]
                    categories = [cat.rstrip('0123456789') for cat in categories]
                elif categories_from_columns:
                    categories = categories_from_columns
                else:
                    self.logger.log_warning(f"{self.processor_name}: {var_name} 没有定义类别")
                    continue
                
                # 创建编码映射
                encoding_maps[var_name] = {category: i+1 for i, category in enumerate(categories)}
                
                self.logger.log_info(f"{self.processor_name}: 为变量 {var_name} 创建了 {len(categories)} 个类别的编码映射")
                
            except Exception as e:
                self.handle_processing_error(e, f"创建编码映射时处理变量 {var_name}")
                continue
        
        return encoding_maps
    
    def process_variable(self, df: pd.DataFrame, var_name: str, encoding_map: Dict[str, int]) -> pd.DataFrame:
        """
        Process a single variable with encoding (from original script lines 185-224).
        
        Args:
            df: Input DataFrame
            var_name: Variable name to process
            encoding_map: Encoding mapping for the variable
            
        Returns:
            DataFrame with the variable encoded
        """
        if var_name not in df.columns:
            self.logger.log_warning(f"{self.processor_name}: 变量 {var_name} 不存在于数据中")
            return df
        
        self.logger.log_info(f"{self.processor_name}: 开始处理变量: {var_name}")
        
        df_encoded = df.copy()
        
        # 记录变量的编码信息
        try:
            value_counts_dict = df[var_name].value_counts().to_dict()
            unique_values = df[var_name].unique()
            
            self.encoding_info[var_name] = {
                'mapping': self._convert_to_serializable(encoding_map),
                'value_counts_before': self._convert_to_serializable(value_counts_dict),
                'null_count': int(df[var_name].isnull().sum()),
                'unique_values': self._convert_to_serializable([v for v in unique_values if pd.notna(v)])
            }
        except Exception as e:
            self.logger.log_error(f"{self.processor_name}: 记录变量信息失败 {var_name}: {e}")
        
        # 对每行数据进行编码
        successful_encodings = 0
        failed_encodings = 0
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing {var_name}"):
            try:
                original_value = row[var_name]
                code_date = row.get('code_date', '')
                
                # 直接映射
                if original_value in encoding_map:
                    encoded_value = encoding_map[original_value]
                    mapping_used = "direct_mapping"
                    successful_encodings += 1
                elif pd.isna(original_value):
                    encoded_value = np.nan
                    mapping_used = "null_value"
                    successful_encodings += 1
                # 特殊处理体重指数
                elif var_name == '体重指数':
                    encoded_value, mapping_used = self.classify_bmi(original_value)
                    if not pd.isna(encoded_value):
                        successful_encodings += 1
                    else:
                        failed_encodings += 1
                else:
                    # 语义相似度匹配
                    best_category = None
                    best_similarity = -1
                    
                    for category in encoding_map.keys():
                        similarity = self.get_embedding_similarity(str(original_value), str(category))
                        if similarity > best_similarity:
                            best_similarity = similarity
                            best_category = category
                    
                    if best_similarity >= 0.6:
                        encoded_value = encoding_map[best_category]
                        mapping_used = f"semantic_mapping (similarity={best_similarity:.2f})"
                        successful_encodings += 1
                    else:
                        encoded_value = np.nan
                        mapping_used = "no_valid_mapping"
                        failed_encodings += 1
                
                df_encoded.at[idx, var_name] = encoded_value
                
                self.logger.add_encoding_log(
                    code_date=str(code_date),
                    variable=var_name,
                    original_value=original_value,
                    encoded_value=encoded_value,
                    mapping_used=mapping_used
                )
                
                self.update_processing_statistics(success=not pd.isna(encoded_value))
                
                if not self.check_resources_and_checkpoint():
                    self.logger.log_info(f"{self.processor_name}: 处理被中断")
                    break
                    
            except Exception as e:
                failed_encodings += 1
                if not self.handle_processing_error(e, f"处理变量 {var_name} 的第 {idx} 行"):
                    break
        
        total_processed = successful_encodings + failed_encodings
        success_rate = (successful_encodings / max(total_processed, 1)) * 100
        self.logger.log_variable_processing(var_name, success_rate, total_processed)
        
        return df_encoded
    
    def process_data(self, data: pd.DataFrame, df_var: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """
        Process numeric and categorical data (main processing function).
        
        Args:
            data: Input DataFrame to process
            df_var: Variable definition DataFrame
            **kwargs: Additional processing parameters
            
        Returns:
            Processed DataFrame with encoded variables
        """
        if not self.validate_input_data(data, required_columns=['code_date']):
            raise ValueError("输入数据验证失败")
        
        if df_var is None or df_var.empty:
            raise ValueError("变量定义数据为空")
        
        try:
            # 创建编码映射
            self.logger.log_info(f"{self.processor_name}: 开始创建编码映射")
            self.encoding_maps = self.create_encoding_maps(df_var)
            
            if not self.encoding_maps:
                self.logger.log_warning(f"{self.processor_name}: 没有找到需要编码的分类变量")
                return data.copy()
            
            # 对数据进行编码
            df_encoded = data.copy()
            self.current_data = df_encoded
            
            for var_name, encoding_map in self.encoding_maps.items():
                self.logger.log_info(f"{self.processor_name}: 处理变量 {var_name}")
                df_encoded = self.process_variable(df_encoded, var_name, encoding_map)
                self.current_data = df_encoded
                
                if self.resource_monitor.check_shutdown_requested():
                    self.logger.log_info(f"{self.processor_name}: 检测到关闭请求，停止处理")
                    break
            
            self.logger.log_info(f"{self.processor_name}: 数值/分类数据处理完成")
            return df_encoded
            
        except Exception as e:
            self.logger.log_error(f"{self.processor_name}: 处理数据时出错: {e}", exc_info=True)
            raise
    
    def get_encoding_info(self) -> Dict[str, Dict[str, Any]]:
        """Get encoding information for all processed variables."""
        return self.encoding_info.copy()
    
    def get_encoding_maps(self) -> Dict[str, Dict[str, int]]:
        """Get encoding maps for all processed variables."""
        return self.encoding_maps.copy()
