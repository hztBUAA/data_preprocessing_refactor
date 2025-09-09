"""
Qwen模型配置示例

这个文件展示了如何配置Qwen 7B模型进行语义文本分类。
请根据您的实际环境修改相应的配置参数。
"""

# 示例配置 - 请根据您的实际情况修改
QWEN_CONFIG_EXAMPLE = {
    # 基本配置
    'use_qwen_model': True,  # 启用Qwen模型
    'qwen_model_path': '/path/to/your/qwen-7b-chat',  # 修改为您的Qwen模型路径
    
    # 设备配置
    'qwen_device': 'cuda',  # 如果有GPU使用'cuda'，否则使用'cpu'
    
    # 生成参数
    'qwen_max_length': 2048,  # 最大序列长度
    'qwen_temperature': 0.1,  # 生成温度（越低越确定）
    'qwen_top_p': 0.9,  # top_p采样参数
    
    # 回退机制
    'fallback_to_sentence_transformer': True,  # 当Qwen失败时回退到sentence-transformer
}

# 使用说明：
"""
1. 模型路径配置：
   - 如果您使用Hugging Face Hub上的模型，可以直接使用模型名称，如：
     'qwen_model_path': 'Qwen/Qwen-7B-Chat'
   - 如果您下载了本地模型，请提供本地路径，如：
     'qwen_model_path': '/home/user/models/qwen-7b-chat'

2. 设备配置：
   - 如果有NVIDIA GPU且安装了CUDA，使用 'cuda'
   - 如果只有CPU或没有GPU，使用 'cpu'

3. 生成参数调优：
   - temperature: 控制生成的随机性，0.1表示比较确定，0.7-1.0表示更有创造性
   - top_p: 核采样参数，0.9是一个常用的值
   - max_length: 根据您的文本长度调整，医学文本通常较长

4. 回退机制：
   - 建议保持 fallback_to_sentence_transformer=True
   - 这样当Qwen模型出现问题时，会自动使用传统的sentence-transformer方法

5. 性能考虑：
   - Qwen 7B模型需要较大的内存（约14GB GPU内存或更多系统内存）
   - 如果内存不足，可以考虑使用量化版本或更小的模型
   - CPU推理会比较慢，建议使用GPU

6. 安装依赖：
   pip install torch transformers accelerate
   如果需要GPU支持：
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
"""

# 如何应用配置：
"""
将上述配置参数复制到 src/config/settings.py 文件的 SEMANTIC_CONFIG 字典中，
替换相应的默认值。

例如：
SEMANTIC_CONFIG = {
    'model_name': 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
    'batch_size': 32,
    'max_seq_length': 512,
    'use_qwen_model': True,  # 启用Qwen
    'qwen_model_path': '/path/to/your/qwen-7b-chat',  # 您的模型路径
    'qwen_device': 'cuda',  # 设备选择
    'qwen_max_length': 2048,
    'qwen_temperature': 0.1,
    'qwen_top_p': 0.9,
    'fallback_to_sentence_transformer': True
}
"""
