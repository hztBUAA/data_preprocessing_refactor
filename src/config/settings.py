"""
Configuration settings for the data preprocessing pipeline.

This module contains all configurable parameters extracted from the original script,
making it easy to modify behavior without changing code.
"""

import os
from pathlib import Path

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


BASE_DIR = Path(__file__).parent.parent.parent

INPUT_CONFIG = {
    'base_dir': BASE_DIR / "subset_data",
    'encoding': 'gbk',
    'files': {
        'data': 'data.csv',
        'variables': 'var.csv',
        'plain_text_variables': 'plain_text_vars.csv'
    }
}

OUTPUT_CONFIG = {
    'base_dir': BASE_DIR / "output",
    'encoding': 'gbk',
    'files': {
        'final_data': 'data_processed_final.csv',
        'encoding_logs': 'encoding_logs.csv',
        'semantic_logs': 'semantic_classification_logs.csv',
        'encoding_info': 'encoding_info.json'
    }
}

PROCESSING_CONFIG = {
    'temp_dir': BASE_DIR / "temp",
    'logs_dir': BASE_DIR / "logs",
    'similarity_threshold': 0.01,
    'resource_check_interval': 50,
    'checkpoint_interval': 100,
    'checkpoint_save_interval': 100,
    'memory_threshold_gb': 8.0,
    'disk_threshold_gb': 5.0,
    'bmi_thresholds': {
        'underweight': 18.5,
        'normal': 24.0,
        'overweight': 28.0
    }
}

SEMANTIC_CONFIG = {
    'model_name': 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
    'batch_size': 32,
    'max_seq_length': 512,
    'use_qwen_model': True,  # 是否使用Qwen模型进行语义分析
    'qwen_model_path': '/path/to/qwen-7b-chat',  # Qwen模型路径
    'qwen_device': 'cuda',  # 设备选择：'cuda' 或 'cpu'
    'qwen_max_length': 2048,  # 最大序列长度
    'qwen_temperature': 0.1,  # 生成温度
    'qwen_top_p': 0.9,  # top_p采样
    'fallback_to_sentence_transformer': True  # 当Qwen模型失败时是否回退到sentence-transformer
}

SLASH_CATEGORIES = ['外眼检查']

FILE_ENCODING = {
    'input_encoding': 'gbk',
    'output_encoding': 'gbk'
}

LOGGING_CONFIG = {
    'log_level': 'INFO',
    'log_format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'max_log_size_mb': 100,
    'backup_count': 5
}

def ensure_directories_exist():
    """Create all required directories if they don't exist."""
    directories = [
        INPUT_CONFIG['base_dir'],
        OUTPUT_CONFIG['base_dir'],
        PROCESSING_CONFIG['temp_dir'],
        PROCESSING_CONFIG['logs_dir']
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

def get_input_file_path(filename: str) -> Path:
    """Get the full path for an input file."""
    if filename in INPUT_CONFIG['files']:
        return INPUT_CONFIG['base_dir'] / INPUT_CONFIG['files'][filename]
    else:
        return INPUT_CONFIG['base_dir'] / filename

def get_output_file_path(filename: str) -> Path:
    """Get the full path for an output file."""
    if filename in OUTPUT_CONFIG['files']:
        return OUTPUT_CONFIG['base_dir'] / OUTPUT_CONFIG['files'][filename]
    else:
        return OUTPUT_CONFIG['base_dir'] / filename

def get_temp_file_path(filename: str) -> Path:
    """Get the full path for a temporary file."""
    return PROCESSING_CONFIG['temp_dir'] / filename

def get_log_file_path(filename: str) -> Path:
    """Get the full path for a log file."""
    return PROCESSING_CONFIG['logs_dir'] / filename
