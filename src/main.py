#!/usr/bin/env python3
"""
Main entry point for the data preprocessing pipeline.

This module provides the refactored main function that integrates all processing modules
while maintaining the exact same functionality as the original script.
"""

import os
import sys
import json
import argparse
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config.settings import (
    INPUT_CONFIG, OUTPUT_CONFIG, PROCESSING_CONFIG,
    get_input_file_path, get_output_file_path, get_temp_file_path,
    ensure_directories_exist
)
from src.utils.logging_manager import LoggingManager
from src.utils.checkpoint_manager import CheckpointManager
from src.utils.resource_monitor import ResourceMonitor
from src.processors.numeric_categorical_processor import NumericCategoricalProcessor
from src.processors.semantic_text_processor import SemanticTextProcessor


class DataPreprocessingPipeline:
    """
    Main data preprocessing pipeline that orchestrates all processing modules.
    
    Refactored from the original script's main function (lines 586-695) while
    maintaining the exact same processing logic and functionality.
    """
    
    def __init__(self, input_dir: str = None, output_dir: str = None, temp_dir: str = None):
        """Initialize the data preprocessing pipeline."""
        if input_dir:
            INPUT_CONFIG['base_dir'] = Path(input_dir)
        if output_dir:
            OUTPUT_CONFIG['base_dir'] = Path(output_dir)
        if temp_dir:
            PROCESSING_CONFIG['temp_dir'] = Path(temp_dir)
        
        self.logger = None
        self.checkpoint_manager = None
        self.resource_monitor = None
        
        self.numeric_categorical_processor = None
        self.semantic_text_processor = None
        
        self.input_data = {}
        self.processing_results = {}
        self.encoding_info = {}
        
    def _initialize_components(self):
        """Initialize all core components."""
        try:
            ensure_directories_exist()
            
            self.logger = LoggingManager(PROCESSING_CONFIG['logs_dir'])
            self.logger.log_info("数据预处理管道: 初始化开始")
            
            self.checkpoint_manager = CheckpointManager(PROCESSING_CONFIG['temp_dir'], self.logger)
            
            self.resource_monitor = ResourceMonitor(self.logger, self.checkpoint_manager)
            
            self.resource_monitor.start_monitoring(interval=30)
            
            self.numeric_categorical_processor = NumericCategoricalProcessor(
                self.logger, self.checkpoint_manager, self.resource_monitor
            )
            
            self.semantic_text_processor = SemanticTextProcessor(
                self.logger, self.resource_monitor, self.checkpoint_manager
            )
            
            self.logger.log_info("数据预处理管道: 所有组件初始化完成")
            
        except Exception as e:
            if self.logger:
                self.logger.log_error(f"数据预处理管道: 组件初始化失败: {e}", exc_info=True)
            raise
    
    def _load_input_data(self) -> Dict[str, pd.DataFrame]:
        """
        Load all input data files.
        
        Returns:
            Dictionary containing all input DataFrames
        """
        try:
            self.logger.log_info("数据预处理管道: 开始读取输入数据文件")
            
            data_file = get_input_file_path('data.csv')
            self.logger.log_info(f"数据预处理管道: 读取主数据文件: {data_file}")
            df = pd.read_csv(data_file, encoding='gbk')
            self.logger.log_info(f"数据预处理管道: 主数据文件读取完成，共 {len(df)} 行")
            
            var_file = get_input_file_path('var.csv')
            self.logger.log_info(f"数据预处理管道: 读取变量定义文件: {var_file}")
            df_var = pd.read_csv(var_file, encoding='gbk')
            self.logger.log_info(f"数据预处理管道: 变量定义文件读取完成，共 {len(df_var)} 个变量")
            
            plain_text_file = get_input_file_path('plain_text_vars.csv')
            self.logger.log_info(f"数据预处理管道: 读取纯文本变量定义文件: {plain_text_file}")
            df_vars_plain_text = pd.read_csv(plain_text_file, encoding='gbk')
            self.logger.log_info(f"数据预处理管道: 纯文本变量定义文件读取完成，共 {len(df_vars_plain_text)} 行")
            
            input_data = {
                'main_data': df,
                'var_definitions': df_var,
                'plain_text_vars': df_vars_plain_text
            }
            
            self.input_data = input_data
            self.logger.log_info("数据预处理管道: 所有输入数据文件读取完成")
            
            return input_data
            
        except Exception as e:
            self.logger.log_error(f"数据预处理管道: 读取输入数据失败: {e}", exc_info=True)
            raise
    
    def _process_numeric_categorical_data(self, df: pd.DataFrame, df_var: pd.DataFrame) -> pd.DataFrame:
        """
        Process numeric and categorical data.
        
        Args:
            df: Main DataFrame
            df_var: Variable definitions DataFrame
            
        Returns:
            DataFrame with processed numeric and categorical data
        """
        try:
            self.logger.log_info("数据预处理管道: 开始处理数值和分类数据")
            
            self.resource_monitor.set_current_processor(
                self.numeric_categorical_processor,
                {'stage': 'numeric_categorical', 'total_rows': len(df)}
            )
            
            df_encoded = self.numeric_categorical_processor.process_data(df, df_var)
            
            encoding_info = self.numeric_categorical_processor.get_encoding_info()
            self.encoding_info.update(encoding_info)
            
            intermediate_file = get_temp_file_path('after_encoding.csv')
            df_encoded.to_csv(intermediate_file, index=False, encoding='gbk')
            self.logger.log_info(f"数据预处理管道: 中间结果已保存到: {intermediate_file}")
            
            encoding_info_file = get_temp_file_path('encoding_info.json')
            with open(encoding_info_file, 'w', encoding='utf8') as f:
                json.dump(encoding_info, f, ensure_ascii=False, indent=2)
            self.logger.log_info(f"数据预处理管道: 编码信息已保存到: {encoding_info_file}")
            
            self.logger.log_info("数据预处理管道: 数值和分类数据处理完成")
            return df_encoded
            
        except Exception as e:
            self.logger.log_error(f"数据预处理管道: 数值和分类数据处理失败: {e}", exc_info=True)
            raise
    
    def _process_semantic_text_data(self, df: pd.DataFrame, df_vars_plain_text: pd.DataFrame) -> pd.DataFrame:
        """
        Process semantic text data.
        
        Args:
            df: DataFrame with encoded numeric/categorical data
            df_vars_plain_text: Plain text variables definition DataFrame
            
        Returns:
            DataFrame with processed semantic text data
        """
        try:
            self.logger.log_info("数据预处理管道: 开始处理描述文本数据")
            
            self.resource_monitor.set_current_processor(
                self.semantic_text_processor,
                {'stage': 'semantic_text', 'total_rows': len(df)}
            )
            
            df_with_semantic = self.semantic_text_processor.process_data(df, df_vars_plain_text)
            
            semantic_encoding_info = self.semantic_text_processor.get_encoding_info()
            self.encoding_info.update(semantic_encoding_info)
            
            intermediate_file = get_temp_file_path('after_semantic.csv')
            df_with_semantic.to_csv(intermediate_file, index=False, encoding='gbk')
            self.logger.log_info(f"数据预处理管道: 中间结果已保存到: {intermediate_file}")
            
            self.logger.log_info("数据预处理管道: 描述文本数据处理完成")
            return df_with_semantic
            
        except Exception as e:
            self.logger.log_error(f"数据预处理管道: 描述文本数据处理失败: {e}", exc_info=True)
            raise
    
    def _create_final_dataset(self, df_with_semantic: pd.DataFrame, df_var: pd.DataFrame, 
                            df_vars_plain_text: pd.DataFrame) -> pd.DataFrame:
        """
        Create the final dataset with proper column selection.
        
        Args:
            df_with_semantic: DataFrame with all processed data
            df_var: Variable definitions DataFrame
            df_vars_plain_text: Plain text variables definition DataFrame
            
        Returns:
            Final processed DataFrame
        """
        try:
            self.logger.log_info("数据预处理管道: 开始创建最终数据集")
            
            numeric_vars = df_var[df_var['类型'] == '数值']['变量名'].tolist()
            categorical_vars = df_var[df_var['类型'] == '分类文本']['变量名'].tolist()
            
            all_sub_vars = []
            main_categories = df_vars_plain_text[df_vars_plain_text['原变量'].notna()]['原变量'].unique()
            for main_var in main_categories:
                mappings = self.semantic_text_processor.split_main_category(df_vars_plain_text, main_var)
                if mappings:
                    all_sub_vars.extend(mappings.keys())
            
            available_numeric_vars = [var for var in numeric_vars if var in df_with_semantic.columns]
            available_categorical_vars = [var for var in categorical_vars if var in df_with_semantic.columns]
            available_sub_vars = [var for var in all_sub_vars if var in df_with_semantic.columns]
            
            final_columns = available_categorical_vars + available_numeric_vars + available_sub_vars
            df_final = df_with_semantic[final_columns]
            
            self.logger.log_info(f"数据预处理管道: 最终数据集创建完成")
            self.logger.log_info(f"数据预处理管道: 分类变量: {len(available_categorical_vars)} 个")
            self.logger.log_info(f"数据预处理管道: 数值变量: {len(available_numeric_vars)} 个")
            self.logger.log_info(f"数据预处理管道: 描述文本子变量: {len(available_sub_vars)} 个")
            self.logger.log_info(f"数据预处理管道: 最终列数: {len(final_columns)}")
            
            return df_final
            
        except Exception as e:
            self.logger.log_error(f"数据预处理管道: 创建最终数据集失败: {e}", exc_info=True)
            raise
    
    def _save_results_and_logs(self, df_final: pd.DataFrame):
        """
        Save final results and all logs.
        
        Args:
            df_final: Final processed DataFrame
        """
        try:
            self.logger.log_info("数据预处理管道: 开始保存结果和日志")
            
            final_data_file = get_output_file_path('data_processed_final.csv')
            df_final.to_csv(final_data_file, index=False, encoding='gbk')
            self.logger.log_info(f"数据预处理管道: 处理后的数据已保存至: {final_data_file}")
            
            self.logger.save_logs_to_files(OUTPUT_CONFIG['base_dir'])
            
            encoding_info_file = get_output_file_path('encoding_info.json')
            with open(encoding_info_file, 'w', encoding='utf8') as f:
                json.dump(self.encoding_info, f, ensure_ascii=False, indent=2)
            self.logger.log_info(f"数据预处理管道: 编码映射信息已保存至: {encoding_info_file}")
            
            self.logger.log_info("数据预处理管道: 所有结果和日志保存完成")
            
        except Exception as e:
            self.logger.log_error(f"数据预处理管道: 保存结果和日志失败: {e}", exc_info=True)
            raise
    
    def _display_processing_statistics(self):
        """Display processing statistics (from original script lines 660-680)."""
        try:
            self.logger.log_info("数据预处理管道: 开始显示处理统计")
            
            encoding_logs = self.logger.get_encoding_logs()
            semantic_logs = self.logger.get_semantic_logs()
            
            self.logger.log_info("=== 数值/分类数据处理统计 ===")
            self.logger.log_info(f"总处理记录数：{len(encoding_logs)}")
            successful_encoding = len([log for log in encoding_logs if log.get('is_mapped', False)])
            self.logger.log_info(f"成功映射记录数：{successful_encoding}")
            
            self.logger.log_info("=== 描述文本处理统计 ===")
            self.logger.log_info(f"总处理记录数：{len(semantic_logs)}")
            successful_semantic = len([log for log in semantic_logs if log.get('is_mapped', False)])
            self.logger.log_info(f"成功映射记录数：{successful_semantic}")
            
            self.logger.log_info("各变量处理成功率：")
            
            if encoding_logs:
                encoding_df = pd.DataFrame(encoding_logs)
                for var in encoding_df['variable'].unique():
                    var_logs = encoding_df[encoding_df['variable'] == var]
                    success_rate = len(var_logs[var_logs['is_mapped']]) / len(var_logs) * 100
                    self.logger.log_info(f"{var} (数值/分类): {success_rate:.2f}%")
            
            if semantic_logs:
                semantic_df = pd.DataFrame(semantic_logs)
                for var in semantic_df['variable'].unique():
                    var_logs = semantic_df[semantic_df['variable'] == var]
                    success_rate = len(var_logs[var_logs['is_mapped']]) / len(var_logs) * 100
                    self.logger.log_info(f"{var} (描述文本): {success_rate:.2f}%")
            
            self.logger.log_info("数据预处理管道: 处理统计显示完成")
            
        except Exception as e:
            self.logger.log_error(f"数据预处理管道: 显示处理统计失败: {e}", exc_info=True)
    
    def _cleanup_resources(self):
        """Clean up resources and stop monitoring."""
        try:
            if self.resource_monitor:
                self.resource_monitor.stop_monitoring()
            
            if self.logger:
                self.logger.log_info("数据预处理管道: 资源清理完成")
                
        except Exception as e:
            if self.logger:
                self.logger.log_error(f"数据预处理管道: 资源清理失败: {e}")
    
    def run(self) -> bool:
        """
        Run the complete data preprocessing pipeline.
        
        Returns:
            True if processing completed successfully, False otherwise
        """
        try:
            self._initialize_components()
            
            input_data = self._load_input_data()
            
            df_encoded = self._process_numeric_categorical_data(
                input_data['main_data'], 
                input_data['var_definitions']
            )
            
            df_with_semantic = self._process_semantic_text_data(
                df_encoded, 
                input_data['plain_text_vars']
            )
            
            df_final = self._create_final_dataset(
                df_with_semantic,
                input_data['var_definitions'],
                input_data['plain_text_vars']
            )
            
            self._save_results_and_logs(df_final)
            
            self._display_processing_statistics()
            
            self.logger.log_info("=== 数据预处理管道: 处理完成 ===")
            return True
            
        except Exception as e:
            if self.logger:
                self.logger.log_error(f"数据预处理管道: 处理过程中出现错误: {e}", exc_info=True)
                self.logger.log_error("请检查temp目录中的中间结果文件以恢复进度")
            else:
                print(f"数据预处理管道: 处理过程中出现错误: {e}")
                print("请检查temp目录中的中间结果文件以恢复进度")
            return False
            
        finally:
            try:
                if self.logger:
                    self.logger.save_logs_to_files(OUTPUT_CONFIG['base_dir'])
            except Exception as e:
                print(f"保存最终日志时出错：{e}")
            
            self._cleanup_resources()


def main():
    """
    Main entry point function.
    
    Refactored from the original script's main function (lines 586-695) while
    maintaining the exact same functionality.
    """
    parser = argparse.ArgumentParser(description='数据预处理管道')
    parser.add_argument('--input-dir', type=str, help='输入数据目录路径')
    parser.add_argument('--output-dir', type=str, help='输出结果目录路径')
    parser.add_argument('--temp-dir', type=str, help='临时文件目录路径')
    parser.add_argument('--config-file', type=str, help='配置文件路径')
    
    args = parser.parse_args()
    
    try:
        pipeline = DataPreprocessingPipeline(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            temp_dir=args.temp_dir
        )
        
        success = pipeline.run()
        
        if success:
            print("\n=== 处理完成 ===")
            print("1. 处理后的数据已保存至：../output/data_processed_final.csv")
            print("2. 编码过程日志已保存至：../output/encoding_logs.csv")
            print("3. 语义分类日志已保存至：../output/semantic_classification_logs.csv")
            print("4. 编码映射信息已保存至：../output/encoding_info.json")
            sys.exit(0)
        else:
            print("\n=== 处理失败 ===")
            print("请检查日志文件以获取详细错误信息")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n用户中断处理")
        sys.exit(1)
    except Exception as e:
        print(f"\n处理过程中出现未预期的错误：{e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
