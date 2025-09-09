# Qwen 7B模型集成说明

本文档说明了如何在数据预处理管道中集成和使用Qwen 7B模型进行语义文本分类。

## 功能概述

新的集成功能允许您使用Qwen 7B大语言模型来替代传统的sentence-transformer进行医学文本分类，提供更准确和智能的分类结果。

### 主要特性

- **智能分类**: 使用Qwen 7B模型进行上下文感知的文本分类
- **兼容性**: 保持与现有代码的完全兼容性
- **回退机制**: 当Qwen模型失败时自动回退到sentence-transformer
- **配置灵活**: 支持多种配置选项和参数调优

## 安装依赖

```bash
# 基础依赖
pip install torch transformers accelerate

# 如果需要GPU支持（推荐）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 其他依赖
pip install sentence-transformers numpy pandas tqdm
```

## 配置说明

### 1. 基本配置

在 `src/config/settings.py` 文件中修改 `SEMANTIC_CONFIG` 字典：

```python
SEMANTIC_CONFIG = {
    'model_name': 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
    'batch_size': 32,
    'max_seq_length': 512,
    
    # Qwen模型配置
    'use_qwen_model': True,  # 启用Qwen模型
    'qwen_model_path': '/path/to/your/qwen-7b-chat',  # 模型路径
    'qwen_device': 'cuda',  # 设备选择：'cuda' 或 'cpu'
    'qwen_max_length': 2048,  # 最大序列长度
    'qwen_temperature': 0.1,  # 生成温度
    'qwen_top_p': 0.9,  # top_p采样
    'fallback_to_sentence_transformer': True  # 启用回退机制
}
```

### 2. 模型路径配置

#### 选项1: 使用Hugging Face Hub
```python
'qwen_model_path': 'Qwen/Qwen-7B-Chat'
```

#### 选项2: 使用本地模型
```python
'qwen_model_path': '/home/user/models/qwen-7b-chat'
```

### 3. 设备配置

#### GPU配置（推荐）
```python
'qwen_device': 'cuda'
```

#### CPU配置
```python
'qwen_device': 'cpu'
```

## 使用方法

### 1. 基本使用

代码使用方式与之前完全相同，无需修改现有代码：

```python
from processors.semantic_text_processor import SemanticTextProcessor

# 创建处理器
processor = SemanticTextProcessor(logger, resource_monitor, checkpoint_manager)

# 分类文本
category, confidence, similarities = processor.classify_text_by_similarity(
    text, category_descriptions
)
```

### 2. 运行测试

```bash
python test_qwen_integration.py
```

### 3. 检查配置状态

```python
config = processor.get_processor_config()
print(f"Qwen模型已加载: {config['qwen_model_loaded']}")
print(f"使用Qwen模型: {config['use_qwen_model']}")
```

## 性能优化

### 1. 内存优化

- **GPU内存**: Qwen 7B需要约14GB GPU内存
- **系统内存**: CPU模式下需要更多系统内存
- **量化模型**: 考虑使用4bit或8bit量化版本

### 2. 速度优化

- **GPU加速**: 强烈推荐使用GPU
- **批处理**: 对于大量数据，考虑实现批处理
- **缓存**: 模型加载后会被缓存，避免重复加载

### 3. 参数调优

```python
# 更确定的分类（推荐用于医学文本）
'qwen_temperature': 0.1

# 更快的生成
'qwen_max_length': 1024

# 平衡质量和速度
'qwen_top_p': 0.9
```

## 分类示例

### 输入文本
```
"双肾形态、大小正常，内部结构清晰，双肾盂及输尿管无扩张。右肾内可见一个无回声，内可见分隔，大小约1.8x1.6cm，边界清，后方回声增强，CDI:未见明显血流信号。经腹部扫查：前列腺外形轮廓清晰，内腺增大，大小约4.9x3.9cm，腺体内可见斑块样强回声。"
```

### 类别描述
```python
category_descriptions = {
    '增生': '前列腺体积增大，前列腺增生，前列腺腺体肥大',
    '未见明显增生': '前列腺未见明显增生，前列腺大小正常'
}
```

### 预期输出
```
类别: 增生
置信度: 0.95
理由: 文本中明确提到"内腺增大，大小约4.9x3.9cm"，符合前列腺增生的特征
```

## 故障排除

### 1. 模型加载失败

**问题**: `Qwen模型加载失败`
**解决方案**:
- 检查模型路径是否正确
- 确认有足够的内存/显存
- 检查网络连接（如果使用Hugging Face Hub）

### 2. 内存不足

**问题**: `CUDA out of memory`
**解决方案**:
- 使用CPU模式: `'qwen_device': 'cpu'`
- 使用量化模型
- 减少 `qwen_max_length` 参数

### 3. 分类结果不准确

**问题**: 分类结果与预期不符
**解决方案**:
- 调整 `qwen_temperature` 参数（降低以获得更确定的结果）
- 检查类别描述是否准确
- 启用回退机制进行对比

### 4. 回退机制

当Qwen模型出现问题时，系统会自动回退到sentence-transformer方法：

```python
'fallback_to_sentence_transformer': True
```

## 日志和监控

系统会记录详细的日志信息：

- 模型加载状态
- 分类过程
- 错误和回退情况
- 性能统计

查看日志文件了解详细运行情况。

## 注意事项

1. **首次运行**: 首次使用时会下载模型，需要较长时间
2. **内存需求**: 确保有足够的内存/显存
3. **网络连接**: 使用Hugging Face Hub时需要网络连接
4. **许可证**: 确保遵守Qwen模型的使用许可证
5. **数据隐私**: 考虑数据隐私和安全性要求

## 更新日志

- **v1.0**: 初始Qwen 7B集成
- 支持智能文本分类
- 实现回退机制
- 添加配置选项
- 保持向后兼容性
