#!/usr/bin/env python3
"""
Qwen模型快速配置脚本

这个脚本帮助用户快速配置Qwen 7B模型进行语义文本分类。
"""

import os
import sys
import json
from pathlib import Path

def check_dependencies():
    """检查必要的依赖是否已安装"""
    print("检查依赖...")
    
    required_packages = ['torch', 'transformers', 'sentence_transformers']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package} 已安装")
        except ImportError:
            print(f"✗ {package} 未安装")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n缺少以下依赖包: {', '.join(missing_packages)}")
        print("请运行以下命令安装:")
        print("pip install torch transformers sentence-transformers")
        return False
    
    print("✓ 所有依赖已安装")
    return True

def check_gpu_availability():
    """检查GPU可用性"""
    print("\n检查GPU可用性...")
    
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✓ 检测到 {gpu_count} 个GPU: {gpu_name}")
            return True
        else:
            print("ℹ 未检测到GPU，将使用CPU模式")
            return False
    except ImportError:
        print("✗ 无法导入torch，请先安装PyTorch")
        return False

def get_model_path():
    """获取模型路径"""
    print("\n配置模型路径...")
    
    print("请选择模型来源:")
    print("1. 使用Hugging Face Hub (推荐)")
    print("2. 使用本地模型路径")
    
    while True:
        choice = input("请输入选择 (1 或 2): ").strip()
        
        if choice == "1":
            model_path = "Qwen/Qwen-7B-Chat"
            print(f"✓ 使用Hugging Face Hub模型: {model_path}")
            return model_path
            
        elif choice == "2":
            while True:
                model_path = input("请输入本地模型路径: ").strip()
                if os.path.exists(model_path):
                    print(f"✓ 模型路径有效: {model_path}")
                    return model_path
                else:
                    print("✗ 路径不存在，请重新输入")
        else:
            print("无效选择，请输入 1 或 2")

def get_device_choice(has_gpu):
    """获取设备选择"""
    print("\n配置设备...")
    
    if has_gpu:
        print("检测到GPU，推荐使用CUDA")
        while True:
            choice = input("是否使用GPU? (y/n): ").strip().lower()
            if choice in ['y', 'yes', '是']:
                return 'cuda'
            elif choice in ['n', 'no', '否']:
                return 'cpu'
            else:
                print("请输入 y 或 n")
    else:
        print("未检测到GPU，将使用CPU")
        return 'cpu'

def update_config(model_path, device):
    """更新配置文件"""
    print("\n更新配置文件...")
    
    config_file = Path("src/config/settings.py")
    if not config_file.exists():
        print("✗ 配置文件不存在: src/config/settings.py")
        return False
    
    try:
        # 读取现有配置
        with open(config_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 更新SEMANTIC_CONFIG
        new_config = f"""SEMANTIC_CONFIG = {{
    'model_name': 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
    'batch_size': 32,
    'max_seq_length': 512,
    'use_qwen_model': True,  # 启用Qwen模型
    'qwen_model_path': '{model_path}',  # Qwen模型路径
    'qwen_device': '{device}',  # 设备选择：'cuda' 或 'cpu'
    'qwen_max_length': 2048,  # 最大序列长度
    'qwen_temperature': 0.1,  # 生成温度
    'qwen_top_p': 0.9,  # top_p采样
    'fallback_to_sentence_transformer': True  # 当Qwen模型失败时是否回退到sentence-transformer
}}"""
        
        # 替换配置
        import re
        pattern = r'SEMANTIC_CONFIG = \{.*?\}'
        new_content = re.sub(pattern, new_config, content, flags=re.DOTALL)
        
        # 写回文件
        with open(config_file, 'w', encoding='utf-8') as f:
            f.write(new_content)
        
        print("✓ 配置文件已更新")
        return True
        
    except Exception as e:
        print(f"✗ 更新配置文件失败: {e}")
        return False

def test_configuration():
    """测试配置"""
    print("\n测试配置...")
    
    try:
        sys.path.append('src')
        from processors.semantic_text_processor import SemanticTextProcessor
        from utils.logging_manager import LoggingManager
        from utils.resource_monitor import ResourceMonitor
        from utils.checkpoint_manager import CheckpointManager
        
        # 创建处理器
        logger = LoggingManager()
        resource_monitor = ResourceMonitor()
        checkpoint_manager = CheckpointManager()
        processor = SemanticTextProcessor(logger, resource_monitor, checkpoint_manager)
        
        # 检查配置
        config = processor.get_processor_config()
        
        print(f"✓ 配置验证成功")
        print(f"  - 使用Qwen模型: {config.get('use_qwen_model', False)}")
        print(f"  - 模型路径: {config.get('qwen_model_path', 'N/A')}")
        print(f"  - 设备: {config.get('qwen_device', 'N/A')}")
        print(f"  - 回退机制: {config.get('fallback_enabled', False)}")
        
        return True
        
    except Exception as e:
        print(f"✗ 配置测试失败: {e}")
        return False

def main():
    """主函数"""
    print("Qwen 7B模型配置向导")
    print("=" * 50)
    
    # 检查依赖
    if not check_dependencies():
        return
    
    # 检查GPU
    has_gpu = check_gpu_availability()
    
    # 获取模型路径
    model_path = get_model_path()
    
    # 获取设备选择
    device = get_device_choice(has_gpu)
    
    # 更新配置
    if not update_config(model_path, device):
        return
    
    # 测试配置
    if test_configuration():
        print("\n" + "=" * 50)
        print("✓ 配置完成！")
        print("\n下一步:")
        print("1. 运行测试: python test_qwen_integration.py")
        print("2. 查看示例: python example_qwen_usage.py")
        print("3. 阅读文档: QWEN_INTEGRATION_README.md")
        
        if model_path.startswith("Qwen/"):
            print("\n注意: 首次运行时会下载模型，需要较长时间和网络连接")
    else:
        print("\n✗ 配置失败，请检查错误信息")

if __name__ == "__main__":
    main()
