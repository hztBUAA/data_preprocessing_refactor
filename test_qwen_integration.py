#!/usr/bin/env python3
"""
Qwen模型集成测试脚本

这个脚本用于测试Qwen 7B模型在语义文本分类中的集成效果。
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from processors.semantic_text_processor import SemanticTextProcessor
from utils.logging_manager import LoggingManager
from utils.resource_monitor import ResourceMonitor
from utils.checkpoint_manager import CheckpointManager

def test_qwen_classification():
    """测试Qwen模型的分类功能"""
    
    # 初始化组件
    logger = LoggingManager()
    resource_monitor = ResourceMonitor()
    checkpoint_manager = CheckpointManager()
    
    # 创建处理器
    processor = SemanticTextProcessor(logger, resource_monitor, checkpoint_manager)
    
    # 测试数据 - 前列腺增生分类
    test_text = "双肾形态、大小正常，内部结构清晰，双肾盂及输尿管无扩张。右肾内可见一个无回声，内可见分隔，大小约1.8x1.6cm，边界清，后方回声增强，CDI:未见明显血流信号。经腹部扫查：前列腺外形轮廓清晰，内腺增大，大小约4.9x3.9cm，腺体内可见斑块样强回声。"
    
    category_descriptions = {
        '增生': '前列腺体积增大，前列腺增生，前列腺腺体肥大',
        '未见明显增生': '前列腺未见明显增生，前列腺大小正常'
    }
    
    print("=" * 80)
    print("Qwen模型集成测试")
    print("=" * 80)
    
    # 显示配置信息
    config = processor.get_processor_config()
    print(f"处理器配置:")
    print(f"  - 使用Qwen模型: {config.get('use_qwen_model', False)}")
    print(f"  - Qwen模型路径: {config.get('qwen_model_path', 'N/A')}")
    print(f"  - Qwen模型已加载: {config.get('qwen_model_loaded', False)}")
    print(f"  - 回退机制启用: {config.get('fallback_enabled', False)}")
    print()
    
    # 显示测试数据
    print(f"测试文本:")
    print(f"  {test_text}")
    print()
    
    print(f"类别描述:")
    for category, description in category_descriptions.items():
        print(f"  - {category}: {description}")
    print()
    
    # 执行分类
    print("执行分类...")
    try:
        category, confidence, similarities = processor.classify_text_by_similarity(
            test_text, category_descriptions
        )
        
        print("分类结果:")
        print(f"  - 最佳匹配类别: {category}")
        print(f"  - 置信度: {confidence:.4f}")
        print(f"  - 所有类别置信度:")
        for cat, conf in similarities.items():
            print(f"    * {cat}: {conf:.4f}")
        
        # 判断分类是否正确
        if category == '增生':
            print("  ✓ 分类结果正确！检测到前列腺增生")
        elif category == '未见明显增生':
            print("  ✗ 分类结果可能不正确，文本中明确提到'内腺增大'")
        else:
            print("  ? 分类结果未知")
            
    except Exception as e:
        print(f"分类过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
    
    print("=" * 80)

def test_fallback_mechanism():
    """测试回退机制"""
    print("\n测试回退机制...")
    
    # 临时修改配置以测试回退
    from config.settings import SEMANTIC_CONFIG
    original_use_qwen = SEMANTIC_CONFIG.get('use_qwen_model', False)
    original_path = SEMANTIC_CONFIG.get('qwen_model_path', '')
    
    # 设置一个无效的模型路径来触发回退
    SEMANTIC_CONFIG['use_qwen_model'] = True
    SEMANTIC_CONFIG['qwen_model_path'] = '/invalid/path/to/model'
    
    try:
        # 重新初始化处理器
        logger = LoggingManager()
        resource_monitor = ResourceMonitor()
        checkpoint_manager = CheckpointManager()
        processor = SemanticTextProcessor(logger, resource_monitor, checkpoint_manager)
        
        test_text = "前列腺大小正常，未见明显异常。"
        category_descriptions = {
            '增生': '前列腺体积增大，前列腺增生，前列腺腺体肥大',
            '未见明显增生': '前列腺未见明显增生，前列腺大小正常'
        }
        
        category, confidence, similarities = processor.classify_text_by_similarity(
            test_text, category_descriptions
        )
        
        print(f"回退机制测试结果:")
        print(f"  - 分类结果: {category}")
        print(f"  - 置信度: {confidence:.4f}")
        print("  ✓ 回退机制工作正常")
        
    except Exception as e:
        print(f"回退机制测试失败: {e}")
    finally:
        # 恢复原始配置
        SEMANTIC_CONFIG['use_qwen_model'] = original_use_qwen
        SEMANTIC_CONFIG['qwen_model_path'] = original_path

if __name__ == "__main__":
    print("开始Qwen模型集成测试...")
    
    # 测试基本分类功能
    test_qwen_classification()
    
    # 测试回退机制
    test_fallback_mechanism()
    
    print("\n测试完成！")
