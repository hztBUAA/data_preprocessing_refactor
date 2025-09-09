# 数据预处理管道 (Data Preprocessing Pipeline)

这是一个用于预处理和清洗数据的自动化脚本的模块化重构版本。该项目将原始的单体脚本重构为模块化的架构，提供了更好的可维护性、鲁棒性和可扩展性。

## 主要特性

- **模块化架构**: 将数据处理逻辑分离为独立的处理器模块
- **统一日志管理**: 结构化日志记录，支持文件写入和轮转
- **断点续传**: 支持处理中断后的恢复，解决大规模数据处理的nohup中断问题
- **资源监控**: 实时监控系统资源使用情况，支持优雅关闭
- **检查点管理**: 原子性检查点保存，防止数据损坏
- **错误处理**: 全面的错误处理和恢复机制

## 项目结构

```
data_preprocessing_refactor/
├── src/
│   ├── __init__.py
│   ├── main.py                    # 主程序入口
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py            # 配置管理
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── logging_manager.py     # 日志管理器
│   │   ├── checkpoint_manager.py  # 检查点管理器
│   │   └── resource_monitor.py    # 资源监控器
│   └── processors/
│       ├── __init__.py
│       ├── base_processor.py      # 处理器基类
│       ├── numeric_categorical_processor.py  # 数值/分类数据处理器
│       └── semantic_text_processor.py        # 语义文本处理器
├── input/                         # 输入数据目录
│   ├── data.csv                   # 主数据文件
│   ├── var.csv                    # 变量定义文件
│   └── plain_text_vars.csv        # 纯文本变量定义文件
├── output/                        # 输出结果目录
├── temp/                          # 临时文件目录
├── logs/                          # 日志文件目录
├── requirements.txt               # 依赖包列表
└── README.md                      # 项目说明文档
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 基本使用

```bash
# 使用默认路径运行
python -m src.main

# 或者直接运行主程序
python src/main.py
```

### 自定义路径

```bash
python src/main.py --input-dir /path/to/input --output-dir /path/to/output --temp-dir /path/to/temp
```

### 命令行参数

- `--input-dir`: 输入数据目录路径（默认: ../input）
- `--output-dir`: 输出结果目录路径（默认: ../output）
- `--temp-dir`: 临时文件目录路径（默认: ../temp）
- `--config-file`: 配置文件路径（可选）

## 输入文件格式

### 1. data.csv
主数据文件，包含需要处理的原始数据。必须包含以下列：
- `code_date`: 数据编号/日期标识
- 其他数据列根据变量定义文件确定

### 2. var.csv
变量定义文件，定义数值和分类变量的处理方式。包含以下列：
- `变量名`: 变量名称
- `类型`: 变量类型（"数值" 或 "分类文本"）
- `分类`: 分类变量的类别定义

### 3. plain_text_vars.csv
纯文本变量定义文件，定义描述性文本变量的处理方式。包含以下列：
- `原变量`: 原始变量名
- `变量名`: 子变量名
- `分类`: 类别描述

## 输出文件

### 1. data_processed_final.csv
最终处理后的数据文件，包含所有编码后的变量。

### 2. encoding_logs.csv
数值/分类数据编码过程的详细日志。

### 3. semantic_classification_logs.csv
语义文本分类过程的详细日志。

### 4. encoding_info.json
编码映射信息，包含所有变量的编码规则和映射关系。

## 配置说明

### 默认配置

系统使用以下默认配置：

```python
# 输入配置
INPUT_CONFIG = {
    'base_dir': Path('../input'),
    'encoding': 'gbk'
}

# 输出配置
OUTPUT_CONFIG = {
    'base_dir': Path('../output'),
    'encoding': 'gbk'
}

# 处理配置
PROCESSING_CONFIG = {
    'temp_dir': Path('../temp'),
    'logs_dir': Path('../logs'),
    'memory_threshold_gb': 8.0,
    'disk_threshold_gb': 5.0,
    'similarity_threshold': 0.01,
    'checkpoint_interval': 100,
    'resource_check_interval': 50
}

# 语义处理配置
SEMANTIC_CONFIG = {
    'model_name': 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
}
```

### 自定义配置

可以通过修改 `src/config/settings.py` 文件来调整配置参数：

- `memory_threshold_gb`: 内存使用阈值（GB）
- `disk_threshold_gb`: 磁盘空间阈值（GB）
- `similarity_threshold`: 语义相似度阈值
- `checkpoint_interval`: 检查点保存间隔
- `resource_check_interval`: 资源检查间隔

## 核心模块说明

### 1. 日志管理器 (LoggingManager)
- 提供结构化日志记录
- 支持文件轮转和多级别日志
- 自动保存编码和语义分类日志

### 2. 检查点管理器 (CheckpointManager)
- 原子性检查点保存
- 完整性验证
- 自动清理过期检查点

### 3. 资源监控器 (ResourceMonitor)
- 实时监控CPU、内存、磁盘使用情况
- 信号处理和优雅关闭
- 资源约束处理

### 4. 数值/分类处理器 (NumericCategoricalProcessor)
- 处理数值和分类变量
- BMI分类逻辑
- 语义相似度匹配

### 5. 语义文本处理器 (SemanticTextProcessor)
- 使用sentence-transformers进行语义分析
- 支持多种文本格式解析
- 相似度计算和分类

## 错误处理和恢复

### 断点续传
系统支持处理中断后的恢复：
1. 自动保存处理进度到临时文件
2. 重启后自动检测并加载上次的处理状态
3. 从中断点继续处理

### 资源管理
- 内存使用过高时自动执行垃圾回收
- 磁盘空间不足时清理临时文件
- 支持优雅关闭和紧急检查点保存

### 错误日志
所有错误都会记录到日志文件中，包括：
- 详细的错误堆栈信息
- 处理上下文信息
- 恢复建议

## 性能优化

### 内存优化
- 分批处理大数据集
- 及时释放不需要的数据
- 智能垃圾回收

### 处理优化
- 并行处理支持
- 缓存机制
- 增量处理

## 故障排除

### 常见问题

1. **内存不足**
   - 调整 `memory_threshold_gb` 参数
   - 减少批处理大小
   - 增加系统内存

2. **磁盘空间不足**
   - 清理临时文件目录
   - 调整 `disk_threshold_gb` 参数
   - 增加磁盘空间

3. **模型加载失败**
   - 检查网络连接
   - 确认sentence-transformers版本
   - 手动下载模型文件

4. **编码错误**
   - 检查输入文件编码格式
   - 确认文件路径正确
   - 验证数据格式

### 日志查看

```bash
# 查看主日志
tail -f logs/main.log

# 查看错误日志
tail -f logs/error.log

# 查看进度日志
tail -f logs/progress.log
```

## 开发说明

### 扩展处理器

要添加新的数据处理器：

1. 继承 `BaseProcessor` 类
2. 实现 `process_data` 方法
3. 在主程序中注册新处理器

```python
from src.processors.base_processor import BaseProcessor

class CustomProcessor(BaseProcessor):
    def process_data(self, data, **kwargs):
        # 实现自定义处理逻辑
        return processed_data
```

### 修改配置

所有配置参数都在 `src/config/settings.py` 中定义，可以根据需要进行调整。

## 许可证

本项目采用 MIT 许可证。

## 贡献

欢迎提交问题报告和功能请求。在提交代码之前，请确保：

1. 代码符合项目的编码规范
2. 添加适当的测试用例
3. 更新相关文档

## 联系方式

如有问题或建议，请通过以下方式联系：

- 提交 GitHub Issue
- 发送邮件至项目维护者
