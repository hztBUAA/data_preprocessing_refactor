#!/usr/bin/env python3
"""
Qwen模型使用示例

这个示例展示了如何在实际场景中使用Qwen 7B模型进行医学文本分类。
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from processors.semantic_text_processor import SemanticTextProcessor
from utils.logging_manager import LoggingManager
from utils.resource_monitor import ResourceMonitor
from utils.checkpoint_manager import CheckpointManager

def example_prostate_classification():
    """前列腺增生分类示例"""
    
    print("=" * 80)
    print("前列腺增生分类示例")
    print("=" * 80)
    
    # 初始化组件
    logger = LoggingManager()
    resource_monitor = ResourceMonitor()
    checkpoint_manager = CheckpointManager()
    
    # 创建处理器
    processor = SemanticTextProcessor(logger, resource_monitor, checkpoint_manager)
    
    # 测试案例
    test_cases = [
        {
            "text": "前列腺外形轮廓清晰，内腺增大，大小约4.9x3.9cm，腺体内可见斑块样强回声。",
            "expected": "增生",
            "description": "明确的前列腺增生案例"
        },
        {
            "text": "前列腺大小正常，形态规则，内部回声均匀，未见明显异常。",
            "expected": "未见明显增生", 
            "description": "正常前列腺案例"
        },
        {
            "text": "前列腺体积轻度增大，约3.8x3.2cm，腺体回声稍不均匀。",
            "expected": "增生",
            "description": "轻度前列腺增生案例"
        }
    ]
    
    # 类别定义
    category_descriptions = {
        '增生': '前列腺体积增大，前列腺增生，前列腺腺体肥大',
        '未见明显增生': '前列腺未见明显增生，前列腺大小正常'
    }
    
    print("类别定义:")
    for category, description in category_descriptions.items():
        print(f"  - {category}: {description}")
    print()
    
    # 处理每个测试案例
    for i, case in enumerate(test_cases, 1):
        print(f"测试案例 {i}: {case['description']}")
        print(f"输入文本: {case['text']}")
        print(f"预期结果: {case['expected']}")
        
        try:
            category, confidence, similarities = processor.classify_text_by_similarity(
                case['text'], category_descriptions
            )
            
            print(f"分类结果: {category}")
            print(f"置信度: {confidence:.4f}")
            print(f"详细置信度:")
            for cat, conf in similarities.items():
                print(f"  - {cat}: {conf:.4f}")
            
            # 判断结果
            if category == case['expected']:
                print("✓ 分类正确")
            else:
                print("✗ 分类可能不正确")
                
        except Exception as e:
            print(f"分类失败: {e}")
        
        print("-" * 60)

def example_kidney_classification():
    """肾脏异常分类示例"""
    
    print("\n" + "=" * 80)
    print("肾脏异常分类示例")
    print("=" * 80)
    
    # 初始化组件
    logger = LoggingManager()
    resource_monitor = ResourceMonitor()
    checkpoint_manager = CheckpointManager()
    
    processor = SemanticTextProcessor(logger, resource_monitor, checkpoint_manager)
    
    # 测试案例
    test_text = "双肾形态、大小正常，内部结构清晰，双肾盂及输尿管无扩张。右肾内可见一个无回声，内可见分隔，大小约1.8x1.6cm，边界清，后方回声增强，CDI:未见明显血流信号。"
    
    # 类别定义
    category_descriptions = {
        '异常': '双肾结石，双肾积水，双肾实质回声增强',
        '未见明显异常': '双肾未见明显异常，双肾，输尿管未见异常'
    }
    
    print("类别定义:")
    for category, description in category_descriptions.items():
        print(f"  - {category}: {description}")
    print()
    
    print(f"输入文本: {test_text}")
    
    try:
        category, confidence, similarities = processor.classify_text_by_similarity(
            test_text, category_descriptions
        )
        
        print(f"分类结果: {category}")
        print(f"置信度: {confidence:.4f}")
        print(f"详细置信度:")
        for cat, conf in similarities.items():
            print(f"  - {cat}: {conf:.4f}")
        
        # 分析结果
        if category == '异常':
            print("✓ 正确识别出肾脏异常（右肾囊肿）")
        elif category == '未见明显异常':
            print("? 可能未正确识别肾脏异常")
        else:
            print("? 分类结果不明确")
            
    except Exception as e:
        print(f"分类失败: {e}")

def show_configuration_status():
    """显示配置状态"""
    
    print("\n" + "=" * 80)
    print("配置状态检查")
    print("=" * 80)
    
    logger = LoggingManager()
    resource_monitor = ResourceMonitor()
    checkpoint_manager = CheckpointManager()
    
    processor = SemanticTextProcessor(logger, resource_monitor, checkpoint_manager)
    
    config = processor.get_processor_config()
    
    print("处理器配置:")
    print(f"  - 处理器类型: {config['processor_type']}")
    print(f"  - 相似度阈值: {config['similarity_threshold']}")
    print(f"  - 使用Qwen模型: {config.get('use_qwen_model', False)}")
    print(f"  - Qwen模型路径: {config.get('qwen_model_path', 'N/A')}")
    print(f"  - Qwen模型已加载: {config.get('qwen_model_loaded', False)}")
    print(f"  - Sentence-Transformer已加载: {config.get('model_loaded', False)}")
    print(f"  - 回退机制启用: {config.get('fallback_enabled', False)}")
    
    # 检查模型状态
    if config.get('use_qwen_model', False):
        if config.get('qwen_model_loaded', False):
            print("✓ Qwen模型已成功加载")
        else:
            print("⚠ Qwen模型未加载，将使用回退机制")
    else:
        print("ℹ 使用传统的sentence-transformer方法")

if __name__ == "__main__":
    print("Qwen模型使用示例")
    print("=" * 80)
    
    # 显示配置状态
    show_configuration_status()
    
    # 运行示例
    example_prostate_classification()
    example_kidney_classification()
    
    print("\n示例运行完成！")
    print("\n提示:")
    print("1. 如果Qwen模型未正确配置，系统会自动使用sentence-transformer")
    print("2. 查看日志文件了解详细的运行信息")
    print("3. 参考 QWEN_INTEGRATION_README.md 了解详细配置说明")
