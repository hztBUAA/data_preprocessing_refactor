"""
Logging manager for the data preprocessing pipeline.

This module provides structured logging to replace the mixed print statements
and global log lists from the original script.
"""

import logging
import logging.handlers
import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime

from config.settings import LOGGING_CONFIG, get_log_file_path

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))



class LoggingManager:
    """
    Centralized logging manager that handles all logging needs for the pipeline.
    
    Replaces the original script's global log collectors and print statements
    with structured logging that supports file rotation and proper formatting.
    """
    
    def __init__(self, log_dir: Path):
        """Initialize the logging manager with separate loggers for different purposes."""
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.encoding_logs: List[Dict[str, Any]] = []
        self.semantic_logs: List[Dict[str, Any]] = []
        
        self._setup_main_logger()
        self._setup_progress_logger()
        self._setup_error_logger()
        
    def _setup_main_logger(self):
        """Set up the main application logger."""
        self.main_logger = logging.getLogger('data_preprocessing.main')
        self.main_logger.setLevel(getattr(logging, LOGGING_CONFIG['log_level']))
        
        main_log_file = self.log_dir / 'main.log'
        handler = logging.handlers.RotatingFileHandler(
            main_log_file,
            maxBytes=LOGGING_CONFIG['max_log_size_mb'] * 1024 * 1024,
            backupCount=LOGGING_CONFIG['backup_count'],
            encoding='utf-8'
        )
        
        formatter = logging.Formatter(LOGGING_CONFIG['log_format'])
        handler.setFormatter(formatter)
        self.main_logger.addHandler(handler)
        
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        self.main_logger.addHandler(console_handler)
    
    def _setup_progress_logger(self):
        """Set up logger for progress tracking."""
        self.progress_logger = logging.getLogger('data_preprocessing.progress')
        self.progress_logger.setLevel(logging.INFO)
        
        progress_log_file = self.log_dir / 'progress.log'
        handler = logging.handlers.RotatingFileHandler(
            progress_log_file,
            maxBytes=LOGGING_CONFIG['max_log_size_mb'] * 1024 * 1024,
            backupCount=LOGGING_CONFIG['backup_count'],
            encoding='utf-8'
        )
        
        formatter = logging.Formatter('%(asctime)s - %(message)s')
        handler.setFormatter(formatter)
        self.progress_logger.addHandler(handler)
    
    def _setup_error_logger(self):
        """Set up logger specifically for errors and exceptions."""
        self.error_logger = logging.getLogger('data_preprocessing.error')
        self.error_logger.setLevel(logging.ERROR)
        
        error_log_file = self.log_dir / 'errors.log'
        handler = logging.handlers.RotatingFileHandler(
            error_log_file,
            maxBytes=LOGGING_CONFIG['max_log_size_mb'] * 1024 * 1024,
            backupCount=LOGGING_CONFIG['backup_count'],
            encoding='utf-8'
        )
        
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s\n'
            'Exception: %(exc_info)s'
        )
        handler.setFormatter(formatter)
        self.error_logger.addHandler(handler)
    
    def log_info(self, message: str, category: str = 'main'):
        """Log an info message to the appropriate logger."""
        if category == 'progress':
            self.progress_logger.info(message)
        else:
            self.main_logger.info(message)
    
    def log_warning(self, message: str):
        """Log a warning message."""
        self.main_logger.warning(message)
    
    def log_error(self, message: str, exc_info: bool = False):
        """Log an error message."""
        self.error_logger.error(message, exc_info=exc_info)
        self.main_logger.error(message)
    
    def log_processing_start(self, category: str, total_records: int):
        """Log the start of processing for a category."""
        message = f"开始处理 {category} - 总记录数: {total_records}"
        self.log_info(message, 'progress')
        self.log_info("=" * 50)
    
    def log_processing_progress(self, current: int, total: int, category: str = ""):
        """Log processing progress."""
        percentage = (current / total) * 100 if total > 0 else 0
        message = f"处理进度 {category}: {current}/{total} ({percentage:.1f}%)"
        self.log_info(message, 'progress')
    
    def log_variable_processing(self, var_name: str, success_rate: float, total_processed: int):
        """Log variable processing statistics."""
        message = f"变量 {var_name}: 处理 {total_processed} 条记录, 成功率 {success_rate:.2f}%"
        self.log_info(message, 'progress')
    
    def log_resource_status(self, memory_mb: float, disk_gb: float):
        """Log current resource usage."""
        message = f"资源使用情况 - 内存: {memory_mb:.2f} MB, 磁盘剩余: {disk_gb:.2f} GB"
        self.log_info(message, 'progress')
    
    def log_checkpoint_saved(self, checkpoint_name: str, records_processed: int):
        """Log checkpoint save operation."""
        message = f"检查点已保存: {checkpoint_name} - 已处理 {records_processed} 条记录"
        self.log_info(message, 'progress')
    
    def add_encoding_log(self, code_date: str, variable: str, original_value: Any, 
                        encoded_value: Any, mapping_used: str):
        """
        Add an encoding log entry (replaces format_encoding_log from original script).
        
        Based on original script lines 63-72.
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'code_date': code_date,
            'variable': variable,
            'original_value': str(original_value) if original_value is not None else None,
            'encoded_value': str(encoded_value) if encoded_value is not None else None,
            'mapping_used': mapping_used,
            'is_mapped': bool(encoded_value is not None and str(encoded_value) != 'nan')
        }
        
        self.encoding_logs.append(log_entry)
        
        self.log_info(
            f"编码: {variable} | {original_value} -> {encoded_value} | {mapping_used}",
            'progress'
        )
    
    def add_semantic_log(self, code_date: str, text: str, var_name: str, 
                        result: str, similarity: float, all_similarities: Dict[str, float],
                        category_descriptions: Dict[str, str]):
        """
        Add a semantic classification log entry (replaces format_semantic_log from original script).
        
        Based on original script lines 74-98.
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'code_date': code_date,
            'text': text,
            'variable': var_name,
            'result': result,
            'similarity': similarity,
            'all_similarities': self._convert_to_serializable(all_similarities),
            'category_descriptions': self._convert_to_serializable(category_descriptions),
            'is_mapped': bool(result and result != '' and str(result) != 'nan')
        }
        
        self.semantic_logs.append(log_entry)
        
        self.log_info(f"语义分类 - 编号: {code_date}")
        self.log_info(f"变量: {var_name}")
        self.log_info(f"原文本: {text}")
        self.log_info(f"分类结果: {result}")
        self.log_info(f"相似度: {similarity:.4f}")
        self.log_info(f"是否成功映射: {log_entry['is_mapped']}")
    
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
    
    def save_logs_to_files(self, output_dir: Path):
        """Save collected logs to CSV files."""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if self.encoding_logs:
            encoding_df = pd.DataFrame(self.encoding_logs)
            encoding_file = output_dir / 'encoding_logs.csv'
            encoding_df.to_csv(encoding_file, index=False, encoding='utf-8')
            self.log_info(f"编码日志已保存: {encoding_file}")
        
        if self.semantic_logs:
            semantic_df = pd.DataFrame(self.semantic_logs)
            semantic_file = output_dir / 'semantic_classification_logs.csv'
            semantic_df.to_csv(semantic_file, index=False, encoding='utf-8')
            self.log_info(f"语义分类日志已保存: {semantic_file}")
    
    def get_processing_statistics(self) -> Dict[str, Any]:
        """Get processing statistics from collected logs."""
        stats = {
            'encoding_stats': {
                'total_records': len(self.encoding_logs),
                'successful_mappings': len([log for log in self.encoding_logs if log['is_mapped']]),
                'by_variable': {}
            },
            'semantic_stats': {
                'total_records': len(self.semantic_logs),
                'successful_mappings': len([log for log in self.semantic_logs if log['is_mapped']]),
                'by_variable': {}
            }
        }
        
        for log in self.encoding_logs:
            var = log['variable']
            if var not in stats['encoding_stats']['by_variable']:
                stats['encoding_stats']['by_variable'][var] = {'total': 0, 'successful': 0}
            stats['encoding_stats']['by_variable'][var]['total'] += 1
            if log['is_mapped']:
                stats['encoding_stats']['by_variable'][var]['successful'] += 1
        
        for log in self.semantic_logs:
            var = log['variable']
            if var not in stats['semantic_stats']['by_variable']:
                stats['semantic_stats']['by_variable'][var] = {'total': 0, 'successful': 0}
            stats['semantic_stats']['by_variable'][var]['total'] += 1
            if log['is_mapped']:
                stats['semantic_stats']['by_variable'][var]['successful'] += 1
        
        return stats
    
    def log_final_statistics(self):
        """Log final processing statistics."""
        stats = self.get_processing_statistics()
        
        self.log_info("=" * 50)
        self.log_info("最终处理统计")
        self.log_info("=" * 50)
        
        enc_stats = stats['encoding_stats']
        self.log_info(f"数值/分类数据处理: {enc_stats['successful_mappings']}/{enc_stats['total_records']} 成功")
        
        for var, var_stats in enc_stats['by_variable'].items():
            success_rate = (var_stats['successful'] / var_stats['total'] * 100) if var_stats['total'] > 0 else 0
            self.log_info(f"  {var}: {success_rate:.2f}% ({var_stats['successful']}/{var_stats['total']})")
        
        sem_stats = stats['semantic_stats']
        self.log_info(f"描述文本处理: {sem_stats['successful_mappings']}/{sem_stats['total_records']} 成功")
        
        for var, var_stats in sem_stats['by_variable'].items():
            success_rate = (var_stats['successful'] / var_stats['total'] * 100) if var_stats['total'] > 0 else 0
            self.log_info(f"  {var}: {success_rate:.2f}% ({var_stats['successful']}/{var_stats['total']})")
