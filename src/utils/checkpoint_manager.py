"""
Checkpoint manager for the data preprocessing pipeline.

This module provides reliable checkpoint saving and recovery mechanisms
to improve upon the original script's temporary file logic and solve
nohup interruption issues during large-scale data processing.
"""

import os
import json
import pickle
import hashlib
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
import tempfile
import shutil

from config.settings import get_temp_file_path, FILE_ENCODING

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))



class CheckpointManager:
    """
    Manages checkpoint saving and recovery for the data preprocessing pipeline.
    
    Improves upon the original script's temp file logic (lines 398-406) by providing:
    - Atomic checkpoint saving to avoid corruption
    - Integrity verification for loaded checkpoints
    - Automatic cleanup of expired checkpoints
    - Support for resuming from any processing stage
    """
    
    def __init__(self, temp_dir: Path, logger=None):
        """Initialize the checkpoint manager."""
        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger
        
        self.metadata_file = self.temp_dir / 'checkpoint_metadata.json'
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Load checkpoint metadata or create empty metadata."""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                if self.logger:
                    self.logger.log_warning(f"无法加载检查点元数据: {e}")
                return {}
        return {}
    
    def _save_metadata(self):
        """Save checkpoint metadata to file."""
        try:
            with open(self.metadata_file, 'w', encoding='utf-8') as f:
                json.dump(self.metadata, f, ensure_ascii=False, indent=2)
        except Exception as e:
            if self.logger:
                self.logger.log_error(f"保存检查点元数据失败: {e}")
    
    def _calculate_checksum(self, file_path: Path) -> str:
        """Calculate MD5 checksum of a file for integrity verification."""
        hash_md5 = hashlib.md5()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except Exception:
            return ""
    
    def save_checkpoint(self, checkpoint_name: str, data: pd.DataFrame, 
                       processing_state: Dict[str, Any], 
                       additional_data: Optional[Dict[str, Any]] = None) -> bool:
        """
        Save a checkpoint with atomic write operation to avoid corruption.
        
        Args:
            checkpoint_name: Unique name for the checkpoint
            data: DataFrame to save
            processing_state: Current processing state (indices, counters, etc.)
            additional_data: Any additional data to save with the checkpoint
            
        Returns:
            bool: True if checkpoint was saved successfully
        """
        try:
            timestamp = datetime.now().isoformat()
            checkpoint_dir = self.temp_dir / f"checkpoint_{checkpoint_name}"
            checkpoint_dir.mkdir(exist_ok=True)
            
            with tempfile.NamedTemporaryFile(mode='w', delete=False, 
                                           dir=checkpoint_dir, suffix='.tmp') as temp_data_file:
                temp_data_path = Path(temp_data_file.name)
                
            with tempfile.NamedTemporaryFile(mode='w', delete=False,
                                           dir=checkpoint_dir, suffix='.tmp') as temp_state_file:
                temp_state_path = Path(temp_state_file.name)
            
            data.to_csv(temp_data_path, index=False, encoding=FILE_ENCODING['output_encoding'])
            
            state_data = {
                'processing_state': processing_state,
                'additional_data': additional_data or {},
                'timestamp': timestamp,
                'data_shape': data.shape,
                'data_columns': list(data.columns)
            }
            
            with open(temp_state_path, 'w', encoding='utf-8') as f:
                json.dump(state_data, f, ensure_ascii=False, indent=2, default=str)
            
            data_checksum = self._calculate_checksum(temp_data_path)
            state_checksum = self._calculate_checksum(temp_state_path)
            
            final_data_path = checkpoint_dir / 'data.csv'
            final_state_path = checkpoint_dir / 'state.json'
            
            shutil.move(str(temp_data_path), str(final_data_path))
            shutil.move(str(temp_state_path), str(final_state_path))
            
            self.metadata[checkpoint_name] = {
                'timestamp': timestamp,
                'data_file': str(final_data_path),
                'state_file': str(final_state_path),
                'data_checksum': data_checksum,
                'state_checksum': state_checksum,
                'data_shape': data.shape,
                'records_processed': processing_state.get('records_processed', 0)
            }
            
            self._save_metadata()
            
            if self.logger:
                records_processed = processing_state.get('records_processed', 0)
                self.logger.log_checkpoint_saved(checkpoint_name, records_processed)
                self.logger.log_info(f"检查点保存成功: {checkpoint_name} - 数据形状: {data.shape}")
            
            return True
            
        except Exception as e:
            if self.logger:
                self.logger.log_error(f"保存检查点失败 {checkpoint_name}: {e}", exc_info=True)
            
            for temp_path in [temp_data_path, temp_state_path]:
                if temp_path.exists():
                    try:
                        temp_path.unlink()
                    except Exception:
                        pass
            
            return False
    
    def load_checkpoint(self, checkpoint_name: str) -> Optional[Tuple[pd.DataFrame, Dict[str, Any]]]:
        """
        Load a checkpoint with integrity verification.
        
        Args:
            checkpoint_name: Name of the checkpoint to load
            
        Returns:
            Tuple of (DataFrame, processing_state) if successful, None if failed
        """
        if checkpoint_name not in self.metadata:
            if self.logger:
                self.logger.log_warning(f"检查点不存在: {checkpoint_name}")
            return None
        
        try:
            checkpoint_info = self.metadata[checkpoint_name]
            data_file = Path(checkpoint_info['data_file'])
            state_file = Path(checkpoint_info['state_file'])
            
            if not data_file.exists() or not state_file.exists():
                if self.logger:
                    self.logger.log_error(f"检查点文件缺失: {checkpoint_name}")
                return None
            
            current_data_checksum = self._calculate_checksum(data_file)
            current_state_checksum = self._calculate_checksum(state_file)
            
            if (current_data_checksum != checkpoint_info['data_checksum'] or
                current_state_checksum != checkpoint_info['state_checksum']):
                if self.logger:
                    self.logger.log_error(f"检查点完整性验证失败: {checkpoint_name}")
                return None
            
            data = pd.read_csv(data_file, encoding=FILE_ENCODING['output_encoding'])
            
            with open(state_file, 'r', encoding='utf-8') as f:
                state_data = json.load(f)
            
            if data.shape != tuple(checkpoint_info['data_shape']):
                if self.logger:
                    self.logger.log_error(f"检查点数据形状不匹配: {checkpoint_name}")
                return None
            
            processing_state = state_data['processing_state']
            
            if self.logger:
                records_processed = processing_state.get('records_processed', 0)
                self.logger.log_info(f"检查点加载成功: {checkpoint_name} - 已处理 {records_processed} 条记录")
                self.logger.log_info(f"数据形状: {data.shape}")
            
            return data, processing_state
            
        except Exception as e:
            if self.logger:
                self.logger.log_error(f"加载检查点失败 {checkpoint_name}: {e}", exc_info=True)
            return None
    
    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """List all available checkpoints with their metadata."""
        checkpoints = []
        for name, info in self.metadata.items():
            checkpoints.append({
                'name': name,
                'timestamp': info['timestamp'],
                'records_processed': info.get('records_processed', 0),
                'data_shape': info['data_shape']
            })
        
        checkpoints.sort(key=lambda x: x['timestamp'], reverse=True)
        return checkpoints
    
    def checkpoint_exists(self, checkpoint_name: str) -> bool:
        """Check if a checkpoint exists and is valid."""
        if checkpoint_name not in self.metadata:
            return False
        
        checkpoint_info = self.metadata[checkpoint_name]
        data_file = Path(checkpoint_info['data_file'])
        state_file = Path(checkpoint_info['state_file'])
        
        return data_file.exists() and state_file.exists()
    
    def get_latest_checkpoint(self, prefix: str = "") -> Optional[str]:
        """Get the name of the latest checkpoint, optionally filtered by prefix."""
        matching_checkpoints = []
        
        for name, info in self.metadata.items():
            if prefix and not name.startswith(prefix):
                continue
            if self.checkpoint_exists(name):
                matching_checkpoints.append((name, info['timestamp']))
        
        if not matching_checkpoints:
            return None
        
        latest = max(matching_checkpoints, key=lambda x: x[1])
        return latest[0]
    
    def cleanup_checkpoints(self, keep_latest: int = 3, max_age_hours: int = 24) -> int:
        """
        Clean up expired checkpoints.
        
        Args:
            keep_latest: Number of latest checkpoints to keep per category
            max_age_hours: Maximum age in hours for checkpoints
            
        Returns:
            Number of checkpoints cleaned up
        """
        cleaned_count = 0
        current_time = datetime.now()
        
        checkpoint_groups = {}
        for name, info in list(self.metadata.items()):
            category = name.split('_')[0] if '_' in name else 'default'
            if category not in checkpoint_groups:
                checkpoint_groups[category] = []
            checkpoint_groups[category].append((name, info))
        
        for category, checkpoints in checkpoint_groups.items():
            checkpoints.sort(key=lambda x: x[1]['timestamp'], reverse=True)
            
            for i, (name, info) in enumerate(checkpoints):
                should_delete = False
                
                if i >= keep_latest:
                    should_delete = True
                
                try:
                    checkpoint_time = datetime.fromisoformat(info['timestamp'])
                    age_hours = (current_time - checkpoint_time).total_seconds() / 3600
                    if age_hours > max_age_hours:
                        should_delete = True
                except Exception:
                    should_delete = True
                
                if should_delete:
                    if self._delete_checkpoint(name):
                        cleaned_count += 1
        
        if self.logger and cleaned_count > 0:
            self.logger.log_info(f"清理了 {cleaned_count} 个过期检查点")
        
        return cleaned_count
    
    def _delete_checkpoint(self, checkpoint_name: str) -> bool:
        """Delete a specific checkpoint and its files."""
        if checkpoint_name not in self.metadata:
            return False
        
        try:
            checkpoint_info = self.metadata[checkpoint_name]
            
            checkpoint_dir = Path(checkpoint_info['data_file']).parent
            if checkpoint_dir.exists():
                shutil.rmtree(checkpoint_dir)
            
            del self.metadata[checkpoint_name]
            self._save_metadata()
            
            if self.logger:
                self.logger.log_info(f"已删除检查点: {checkpoint_name}")
            
            return True
            
        except Exception as e:
            if self.logger:
                self.logger.log_error(f"删除检查点失败 {checkpoint_name}: {e}")
            return False
    
    def create_processing_state(self, current_index: int = 0, total_records: int = 0,
                              category: str = "", variable_states: Optional[Dict] = None) -> Dict[str, Any]:
        """Create a standard processing state dictionary."""
        return {
            'current_index': current_index,
            'total_records': total_records,
            'records_processed': current_index,
            'category': category,
            'timestamp': datetime.now().isoformat(),
            'variable_states': variable_states or {}
        }
    
    def get_resume_info(self, checkpoint_name: str) -> Optional[Dict[str, Any]]:
        """Get information needed to resume processing from a checkpoint."""
        checkpoint_data = self.load_checkpoint(checkpoint_name)
        if not checkpoint_data:
            return None
        
        data, processing_state = checkpoint_data
        
        return {
            'start_index': processing_state.get('current_index', 0),
            'total_records': processing_state.get('total_records', len(data)),
            'category': processing_state.get('category', ''),
            'data_shape': data.shape,
            'processed_records': processing_state.get('records_processed', 0)
        }
