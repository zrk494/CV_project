import json
from pathlib import Path
from typing import Any


class Config:
    """配置加载与验证"""
    
    DEFAULT_PATH = Path(__file__).parent.parent / "config.json"
    
    def __init__(self, config_path: Path = None):
        self.config_path = config_path or self.DEFAULT_PATH
        self._config: dict[str, Any] = {}
        self.load()
    
    def load(self) -> None:
        """从 JSON 文件加载配置"""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            self._config = json.load(f)
        
        self._validate()
    
    def _validate(self) -> None:
        """验证配置结构"""
        required_sections = ['perception', 'processor', 'display']
        for section in required_sections:
            if section not in self._config:
                raise ValueError(f"Missing required config section: {section}")
    
    def get(self, *keys: str, default: Any = None) -> Any:
        """获取嵌套配置值
        
        Args:
            keys: 嵌套键路径，如 ('processor', 'mouse_acceleration', 'base_gain')
            default: 默认值
            
        Returns:
            配置值或默认值
        """
        value = self._config
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        return value
    
    @property
    def perception(self) -> dict[str, Any]:
        """感知层配置"""
        return self._config['perception']
    
    @property
    def processor(self) -> dict[str, Any]:
        """处理层配置"""
        return self._config['processor']
    
    @property
    def display(self) -> dict[str, Any]:
        """显示层配置"""
        return self._config['display']
    
    def reload(self) -> None:
        """热重载配置（从文件重新读取）
        
        用于运行时参数调整，无需重启程序
        """
        try:
            old_config = self._config.copy()
            self.load()
            
            if old_config != self._config:
                import logging
                logger = logging.getLogger("AuraControl.Config")
                logger.info(f"配置已重载: {self.config_path}")
            else:
                import logging
                logger = logging.getLogger("AuraControl.Config")
                logger.debug("配置文件未变化")
                
        except Exception as e:
            import logging
            logger = logging.getLogger("AuraControl.Config")
            logger.error(f"配置重载失败: {e}")
            raise
