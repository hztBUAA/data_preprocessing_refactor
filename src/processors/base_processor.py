"""
Base processor for the data preprocessing pipeline.

This module defines the common interface and shared functionality
for all data processors in the pipeline.
"""

import abc
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logging_manager import LoggingManager
from utils.checkpoint_manager import CheckpointManager
from utils.resource_monitor import ResourceMonitor
from config.settings import PROCESSING_CONFIG


class BaseProcessor(abc.ABC):
    """
    Abstract base class for all data processors.
    
    Provides unified logging, checkpoint saving, and error handling mechanisms
    that integrate with the logging manager, checkpoint manager, and resource monitor.
    """
    
    def __init__(self, logger: LoggingManager, checkpoint_manager: CheckpointManager, 
                 resource_monitor: ResourceMonitor, processor_name: str):
        """Initialize the base processor with shared components."""
        self.logger = logger
        self.checkpoint_manager = checkpoint_manager
        self.resource_monitor = resource_monitor
        self.processor_name = processor_name
        
        self.current_data: Optional[pd.DataFrame] = None
        self.processing_state: Dict[str, Any] = {}
        self.start_time: Optional[datetime] = None
        
        self.resource_check_interval = PROCESSING_CONFIG['resource_check_interval']
        self.checkpoint_save_interval = PROCESSING_CONFIG['checkpoint_save_interval']
        
        self.records_processed = 0
        self.successful_operations = 0
        self.failed_operations = 0
    
    @abc.abstractmethod
    def process_data(self, data: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """
        Process the input data and return the processed result.
        
        This method must be implemented by all concrete processors.
        
        Args:
            data: Input DataFrame to process
            **kwargs: Additional processing parameters
            
        Returns:
            Processed DataFrame
        """
        pass
    
    @abc.abstractmethod
    def get_processor_config(self) -> Dict[str, Any]:
        """
        Get processor-specific configuration.
        
        Returns:
            Dictionary containing processor configuration
        """
        pass
    
    def initialize_processing(self, data: pd.DataFrame, resume_from_checkpoint: Optional[str] = None) -> bool:
        """
        Initialize processing session.
        
        Args:
            data: Input data to process
            resume_from_checkpoint: Optional checkpoint name to resume from
            
        Returns:
            True if initialization successful, False otherwise
        """
        try:
            self.start_time = datetime.now()
            
            if resume_from_checkpoint and self.checkpoint_manager.checkpoint_exists(resume_from_checkpoint):
                checkpoint_data = self.checkpoint_manager.load_checkpoint(resume_from_checkpoint)
                if checkpoint_data:
                    self.current_data, self.processing_state = checkpoint_data
                    self.records_processed = self.processing_state.get('records_processed', 0)
                    self.successful_operations = self.processing_state.get('successful_operations', 0)
                    self.failed_operations = self.processing_state.get('failed_operations', 0)
                    
                    self.logger.log_info(f"{self.processor_name}: 从检查点恢复处理 - 已处理 {self.records_processed} 条记录")
                    return True
            
            self.current_data = data.copy()
            self.processing_state = self.checkpoint_manager.create_processing_state(
                current_index=0,
                total_records=len(data),
                category=self.processor_name
            )
            
            self.records_processed = 0
            self.successful_operations = 0
            self.failed_operations = 0
            
            self.resource_monitor.set_current_processor(self, self.processing_state)
            
            self.logger.log_processing_start(self.processor_name, len(data))
            return True
            
        except Exception as e:
            self.logger.log_error(f"{self.processor_name}: 初始化处理失败: {e}", exc_info=True)
            return False
    
    def finalize_processing(self) -> Dict[str, Any]:
        """
        Finalize processing session and return statistics.
        
        Returns:
            Dictionary containing processing statistics
        """
        try:
            end_time = datetime.now()
            duration = (end_time - self.start_time).total_seconds() if self.start_time else 0
            
            stats = {
                'processor_name': self.processor_name,
                'records_processed': self.records_processed,
                'successful_operations': self.successful_operations,
                'failed_operations': self.failed_operations,
                'success_rate': (self.successful_operations / max(self.records_processed, 1)) * 100,
                'processing_duration_seconds': duration,
                'start_time': self.start_time.isoformat() if self.start_time else None,
                'end_time': end_time.isoformat()
            }
            
            self.logger.log_info(f"{self.processor_name}: 处理完成")
            self.logger.log_info(f"总记录数: {self.records_processed}")
            self.logger.log_info(f"成功操作: {self.successful_operations}")
            self.logger.log_info(f"失败操作: {self.failed_operations}")
            self.logger.log_info(f"成功率: {stats['success_rate']:.2f}%")
            self.logger.log_info(f"处理时长: {duration:.2f} 秒")
            
            return stats
            
        except Exception as e:
            self.logger.log_error(f"{self.processor_name}: 完成处理时出错: {e}", exc_info=True)
            return {}
    
    def save_checkpoint(self, checkpoint_name: Optional[str] = None) -> bool:
        """
        Save current processing state as a checkpoint.
        
        Args:
            checkpoint_name: Optional custom checkpoint name
            
        Returns:
            True if checkpoint saved successfully
        """
        if self.current_data is None:
            self.logger.log_warning(f"{self.processor_name}: 无数据可保存检查点")
            return False
        
        try:
            if checkpoint_name is None:
                timestamp = int(datetime.now().timestamp())
                checkpoint_name = f"{self.processor_name}_{timestamp}"
            
            self.processing_state.update({
                'records_processed': self.records_processed,
                'successful_operations': self.successful_operations,
                'failed_operations': self.failed_operations,
                'processor_config': self.get_processor_config()
            })
            
            success = self.checkpoint_manager.save_checkpoint(
                checkpoint_name=checkpoint_name,
                data=self.current_data,
                processing_state=self.processing_state
            )
            
            if success:
                self.logger.log_info(f"{self.processor_name}: 检查点保存成功: {checkpoint_name}")
            else:
                self.logger.log_error(f"{self.processor_name}: 检查点保存失败: {checkpoint_name}")
            
            return success
            
        except Exception as e:
            self.logger.log_error(f"{self.processor_name}: 保存检查点时出错: {e}", exc_info=True)
            return False
    
    def check_resources_and_checkpoint(self, force_checkpoint: bool = False) -> bool:
        """
        Check system resources and save checkpoint if needed.
        
        Args:
            force_checkpoint: Force checkpoint save regardless of interval
            
        Returns:
            True if processing should continue, False if should stop
        """
        try:
            if self.resource_monitor.check_shutdown_requested():
                self.logger.log_info(f"{self.processor_name}: 检测到关闭请求，停止处理")
                return False
            
            if self.records_processed % self.resource_check_interval == 0:
                resource_status = self.resource_monitor.monitor_resources()
                
                if resource_status.get('memory', {}).get('over_threshold', False):
                    self.logger.log_warning(f"{self.processor_name}: 内存使用过高，保存检查点")
                    force_checkpoint = True
                
                if resource_status.get('disk', {}).get('under_threshold', False):
                    self.logger.log_warning(f"{self.processor_name}: 磁盘空间不足，保存检查点")
                    force_checkpoint = True
            
            if (force_checkpoint or 
                (self.checkpoint_save_interval > 0 and 
                 self.records_processed % self.checkpoint_save_interval == 0 and 
                 self.records_processed > 0)):
                
                checkpoint_name = f"{self.processor_name}_progress_{self.records_processed}"
                self.save_checkpoint(checkpoint_name)
            
            return True
            
        except Exception as e:
            self.logger.log_error(f"{self.processor_name}: 资源检查失败: {e}", exc_info=True)
            return True  # Continue processing despite error
    
    def handle_processing_error(self, error: Exception, record_info: str = "") -> bool:
        """
        Handle processing errors with consistent logging and error tracking.
        
        Args:
            error: The exception that occurred
            record_info: Information about the record being processed
            
        Returns:
            True if processing should continue, False if should stop
        """
        self.failed_operations += 1
        
        error_msg = f"{self.processor_name}: 处理错误"
        if record_info:
            error_msg += f" - {record_info}"
        error_msg += f": {str(error)}"
        
        self.logger.log_error(error_msg, exc_info=True)
        
        if self.records_processed > 0:
            error_rate = (self.failed_operations / self.records_processed) * 100
            if error_rate > 50:  # If more than 50% of operations fail
                self.logger.log_error(f"{self.processor_name}: 错误率过高 ({error_rate:.2f}%)，停止处理")
                return False
        
        return True
    
    def log_progress(self, current_index: int, total_records: int, additional_info: str = ""):
        """
        Log processing progress.
        
        Args:
            current_index: Current processing index
            total_records: Total number of records
            additional_info: Additional information to log
        """
        self.logger.log_processing_progress(current_index, total_records, self.processor_name)
        
        if additional_info:
            self.logger.log_info(f"{self.processor_name}: {additional_info}")
    
    def get_current_data(self) -> Optional[pd.DataFrame]:
        """
        Get current data for emergency checkpoint saving.
        
        Returns:
            Current DataFrame being processed
        """
        return self.current_data
    
    def update_processing_statistics(self, success: bool = True):
        """
        Update processing statistics.
        
        Args:
            success: Whether the operation was successful
        """
        self.records_processed += 1
        
        if success:
            self.successful_operations += 1
        else:
            self.failed_operations += 1
    
    def validate_input_data(self, data: pd.DataFrame, required_columns: List[str] = None) -> bool:
        """
        Validate input data format and required columns.
        
        Args:
            data: DataFrame to validate
            required_columns: List of required column names
            
        Returns:
            True if data is valid, False otherwise
        """
        try:
            if data is None or data.empty:
                self.logger.log_error(f"{self.processor_name}: 输入数据为空")
                return False
            
            if required_columns:
                missing_columns = [col for col in required_columns if col not in data.columns]
                if missing_columns:
                    self.logger.log_error(f"{self.processor_name}: 缺少必需列: {missing_columns}")
                    return False
            
            self.logger.log_info(f"{self.processor_name}: 数据验证通过 - 形状: {data.shape}")
            return True
            
        except Exception as e:
            self.logger.log_error(f"{self.processor_name}: 数据验证失败: {e}", exc_info=True)
            return False
    
    def get_processing_summary(self) -> Dict[str, Any]:
        """
        Get a summary of current processing state.
        
        Returns:
            Dictionary containing processing summary
        """
        return {
            'processor_name': self.processor_name,
            'records_processed': self.records_processed,
            'successful_operations': self.successful_operations,
            'failed_operations': self.failed_operations,
            'current_data_shape': self.current_data.shape if self.current_data is not None else None,
            'processing_state': self.processing_state.copy()
        }
