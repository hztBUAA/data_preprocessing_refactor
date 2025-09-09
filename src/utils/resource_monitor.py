"""
Resource monitor for the data preprocessing pipeline.

This module provides system resource monitoring and signal handling
to solve nohup interruption issues during large-scale data processing.
"""

import os
import gc
import signal
import psutil
import threading
import time
from pathlib import Path
from typing import Optional, Callable, Dict, Any
from datetime import datetime

from config.settings import PROCESSING_CONFIG

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))



class ResourceMonitor:
    """
    Monitors system resources and handles graceful shutdown signals.
    
    Improves upon the original script's resource checking logic (lines 356-376)
    by adding signal handling to solve nohup interruption problems.
    """
    
    def __init__(self, logger=None, checkpoint_manager=None):
        """Initialize the resource monitor with signal handlers."""
        self.logger = logger
        self.checkpoint_manager = checkpoint_manager
        self.shutdown_requested = False
        self.current_processor = None
        self.processing_state = {}
        
        self.memory_threshold_gb = PROCESSING_CONFIG['memory_threshold_gb']
        self.disk_threshold_gb = PROCESSING_CONFIG['disk_threshold_gb']
        
        self._setup_signal_handlers()
        
        self._monitoring_thread = None
        self._stop_monitoring = threading.Event()
    
    def _setup_signal_handlers(self):
        """Set up signal handlers for graceful shutdown."""
        def signal_handler(signum, frame):
            signal_name = signal.Signals(signum).name
            if self.logger:
                self.logger.log_info(f"接收到信号 {signal_name} ({signum})，开始优雅关闭...")
            self.handle_shutdown_signal(signum, frame)
        
        signal.signal(signal.SIGTERM, signal_handler)  # Termination signal
        signal.signal(signal.SIGINT, signal_handler)   # Interrupt signal (Ctrl+C)
        
        try:
            signal.signal(signal.SIGHUP, signal_handler)   # Hangup signal
        except AttributeError:
            pass
        
        if self.logger:
            self.logger.log_info("信号处理器已设置完成")
    
    def handle_shutdown_signal(self, signum: int, frame):
        """Handle shutdown signals by saving current state and exiting gracefully."""
        if self.shutdown_requested:
            if self.logger:
                self.logger.log_warning("已经在关闭过程中，强制退出...")
            os._exit(1)
        
        self.shutdown_requested = True
        signal_name = signal.Signals(signum).name if hasattr(signal, 'Signals') else str(signum)
        
        if self.logger:
            self.logger.log_info(f"开始优雅关闭流程 (信号: {signal_name})")
        
        try:
            if self.current_processor and self.checkpoint_manager:
                checkpoint_name = f"emergency_shutdown_{int(time.time())}"
                
                if hasattr(self.current_processor, 'get_current_data'):
                    current_data = self.current_processor.get_current_data()
                    if current_data is not None:
                        success = self.checkpoint_manager.save_checkpoint(
                            checkpoint_name=checkpoint_name,
                            data=current_data,
                            processing_state=self.processing_state
                        )
                        
                        if success and self.logger:
                            self.logger.log_info(f"紧急检查点已保存: {checkpoint_name}")
                        elif self.logger:
                            self.logger.log_error(f"保存紧急检查点失败: {checkpoint_name}")
            
            self._cleanup_resources()
            
            if self.logger:
                self.logger.log_info("优雅关闭完成")
                for handler in self.logger.main_logger.handlers:
                    handler.flush()
        
        except Exception as e:
            if self.logger:
                self.logger.log_error(f"优雅关闭过程中出错: {e}", exc_info=True)
        
        finally:
            os._exit(0)
    
    def _cleanup_resources(self):
        """Clean up resources before shutdown."""
        try:
            if self._monitoring_thread and self._monitoring_thread.is_alive():
                self._stop_monitoring.set()
                self._monitoring_thread.join(timeout=5)
            
            gc.collect()
            
            if self.checkpoint_manager:
                self.checkpoint_manager.cleanup_checkpoints(keep_latest=1, max_age_hours=1)
            
            if self.logger:
                self.logger.log_info("资源清理完成")
        
        except Exception as e:
            if self.logger:
                self.logger.log_error(f"资源清理失败: {e}")
    
    def monitor_resources(self) -> Dict[str, Any]:
        """
        Monitor system resources and return current status.
        
        Improves upon the original script's check_resources function (lines 356-376).
        """
        try:
            process = psutil.Process(os.getpid())
            memory_info = process.memory_info()
            disk_usage = psutil.disk_usage('/')
            
            memory_mb = memory_info.rss / 1024 / 1024
            memory_gb = memory_mb / 1024
            disk_free_gb = disk_usage.free / 1024 / 1024 / 1024
            disk_total_gb = disk_usage.total / 1024 / 1024 / 1024
            disk_used_percent = (disk_usage.used / disk_usage.total) * 100
            
            cpu_percent = psutil.cpu_percent(interval=1)
            
            resource_status = {
                'timestamp': datetime.now().isoformat(),
                'memory': {
                    'used_mb': memory_mb,
                    'used_gb': memory_gb,
                    'threshold_gb': self.memory_threshold_gb,
                    'over_threshold': memory_gb > self.memory_threshold_gb
                },
                'disk': {
                    'free_gb': disk_free_gb,
                    'total_gb': disk_total_gb,
                    'used_percent': disk_used_percent,
                    'threshold_gb': self.disk_threshold_gb,
                    'under_threshold': disk_free_gb < self.disk_threshold_gb
                },
                'cpu': {
                    'usage_percent': cpu_percent
                }
            }
            
            if self.logger:
                self.logger.log_resource_status(memory_mb, disk_free_gb)
                
                if resource_status['memory']['over_threshold']:
                    self.logger.log_warning(f"内存使用过高: {memory_gb:.2f} GB > {self.memory_threshold_gb} GB")
                
                if resource_status['disk']['under_threshold']:
                    self.logger.log_warning(f"磁盘空间不足: {disk_free_gb:.2f} GB < {self.disk_threshold_gb} GB")
            
            self._handle_resource_constraints(resource_status)
            
            return resource_status
            
        except Exception as e:
            if self.logger:
                self.logger.log_error(f"资源监控失败: {e}", exc_info=True)
            return {}
    
    def _handle_resource_constraints(self, resource_status: Dict[str, Any]):
        """Handle resource constraints by taking appropriate actions."""
        try:
            if resource_status['memory']['over_threshold']:
                if self.logger:
                    self.logger.log_info("内存使用较高，执行垃圾回收...")
                gc.collect()
                
                new_memory = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024 / 1024
                if new_memory > self.memory_threshold_gb * 1.2:  # 20% above threshold
                    if self.logger:
                        self.logger.log_warning("内存使用仍然过高，建议保存检查点并重启处理")
            
            if resource_status['disk']['under_threshold']:
                if self.logger:
                    self.logger.log_info("磁盘空间不足，清理临时文件...")
                
                if self.checkpoint_manager:
                    cleaned = self.checkpoint_manager.cleanup_checkpoints(keep_latest=2, max_age_hours=12)
                    if self.logger and cleaned > 0:
                        self.logger.log_info(f"清理了 {cleaned} 个检查点以释放磁盘空间")
                
                self._cleanup_temp_files()
        
        except Exception as e:
            if self.logger:
                self.logger.log_error(f"处理资源约束失败: {e}")
    
    def _cleanup_temp_files(self):
        """Clean up temporary files to free disk space."""
        try:
            temp_dirs = ['/tmp', '/var/tmp']
            cleaned_files = 0
            
            for temp_dir in temp_dirs:
                if os.path.exists(temp_dir):
                    for file_path in Path(temp_dir).glob('*.tmp'):
                        try:
                            if time.time() - file_path.stat().st_mtime > 3600:
                                file_path.unlink()
                                cleaned_files += 1
                        except Exception:
                            continue
            
            if self.logger and cleaned_files > 0:
                self.logger.log_info(f"清理了 {cleaned_files} 个临时文件")
        
        except Exception as e:
            if self.logger:
                self.logger.log_error(f"清理临时文件失败: {e}")
    
    def start_monitoring(self, interval: int = 30):
        """Start continuous resource monitoring in a separate thread."""
        if self._monitoring_thread and self._monitoring_thread.is_alive():
            if self.logger:
                self.logger.log_warning("资源监控已在运行")
            return
        
        def monitoring_loop():
            while not self._stop_monitoring.is_set():
                if not self.shutdown_requested:
                    self.monitor_resources()
                
                self._stop_monitoring.wait(interval)
        
        self._monitoring_thread = threading.Thread(target=monitoring_loop, daemon=True)
        self._monitoring_thread.start()
        
        if self.logger:
            self.logger.log_info(f"资源监控已启动，监控间隔: {interval} 秒")
    
    def stop_monitoring(self):
        """Stop the resource monitoring thread."""
        if self._monitoring_thread and self._monitoring_thread.is_alive():
            self._stop_monitoring.set()
            self._monitoring_thread.join(timeout=10)
            
            if self.logger:
                self.logger.log_info("资源监控已停止")
    
    def set_current_processor(self, processor, processing_state: Dict[str, Any]):
        """Set the current processor for emergency checkpoint saving."""
        self.current_processor = processor
        self.processing_state = processing_state.copy()
    
    def check_shutdown_requested(self) -> bool:
        """Check if shutdown has been requested."""
        return self.shutdown_requested
    
    def get_system_info(self) -> Dict[str, Any]:
        """Get comprehensive system information."""
        try:
            return {
                'cpu_count': psutil.cpu_count(),
                'cpu_count_logical': psutil.cpu_count(logical=True),
                'memory_total_gb': psutil.virtual_memory().total / 1024 / 1024 / 1024,
                'disk_total_gb': psutil.disk_usage('/').total / 1024 / 1024 / 1024,
                'platform': os.name,
                'pid': os.getpid()
            }
        except Exception as e:
            if self.logger:
                self.logger.log_error(f"获取系统信息失败: {e}")
            return {}
