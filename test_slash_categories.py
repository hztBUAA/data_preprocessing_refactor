#!/usr/bin/env python3
"""
Test script to verify that SLASH_CATEGORIES is correctly used in the refactored code.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from pathlib import Path
from src.config.settings import SLASH_CATEGORIES, PROCESSING_CONFIG
from src.utils.logging_manager import LoggingManager
from src.utils.resource_monitor import ResourceMonitor
from src.utils.checkpoint_manager import CheckpointManager
from src.processors.semantic_text_processor import SemanticTextProcessor

log_dir = PROCESSING_CONFIG['logs_dir']
temp_dir = PROCESSING_CONFIG['temp_dir']
logging_manager = LoggingManager(log_dir=log_dir)
resource_monitor = ResourceMonitor()
checkpoint_manager = CheckpointManager(temp_dir=temp_dir)

processor = SemanticTextProcessor(
    logging_manager,
    resource_monitor,
    checkpoint_manager
)

df_vars = pd.read_csv('subset_data/plain_text_vars.csv', encoding='gbk')

print("=== Testing SLASH_CATEGORIES handling ===")
print(f"SLASH_CATEGORIES: {SLASH_CATEGORIES}")

main_category = '外眼检查'
print(f"\nTesting split_main_category for {main_category}:")
result = processor.split_main_category(df_vars, main_category)
print(f"Number of subcategories: {len(result)}")
total_categories = sum(len(categories) for categories in result.values())
print(f"Total categories across all subcategories: {total_categories}")

for var_name, categories in result.items():
    print(f"  {var_name}: {len(categories)} categories")
    print(f"    Categories: {list(categories.keys())}")

print("\n=== Testing process_category_text function ===")
eye_exam_row = df_vars[df_vars['原变量'] == '外眼检查'].iloc[0]
category_text = eye_exam_row['分类']
print(f"Category text for 外眼检查: {category_text}")

result_slash = processor.process_category_text(category_text, use_slash_format=True)
print(f"Result with slash format: {result_slash}")

result_no_slash = processor.process_category_text(category_text, use_slash_format=False)
print(f"Result without slash format: {result_no_slash}")

print("\n=== Verifying SLASH_CATEGORIES is used correctly ===")
is_slash_category = main_category in SLASH_CATEGORIES
print(f"Is {main_category} in SLASH_CATEGORIES? {is_slash_category}")
