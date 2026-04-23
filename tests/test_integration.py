"""集成测试：端到端流程"""
import pytest
import numpy as np
from src.config import Config
from src.perception import Perception
from src.processor import Processor
from src.controller import Controller, ControlState


class TestIntegration:
    """端到端集成测试"""
    
    def test_full_pipeline_mock_frame(self):
        """测试完整处理流程（模拟帧）"""
        config = Config()
        perception = Perception(config)
        processor = Processor(config)
        controller = Controller()
        
        # 创建模拟帧（黑色图像）
        mock_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        
        # 处理一帧
        output = perception.process_frame(mock_frame)
        command = processor.process(output, clutch_button=False)
        
        # 没有检测到面部，应该是 IDLE 状态
        assert processor.state_machine.current_state == ControlState.IDLE
        assert command is None
    
    def test_clutch_state_blocks_commands(self):
        """测试离合器状态阻止命令输出"""
        config = Config()
        perception = Perception(config)
        processor = Processor(config)
        
        mock_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        output = perception.process_frame(mock_frame)
        
        # 离合器激活时应该返回 None
        command = processor.process(output, clutch_button=True)
        assert command is None
        assert processor.state_machine.current_state == ControlState.CLUTCH
    
    def test_controller_respects_clutch(self):
        """测试控制器尊重离合器状态"""
        from unittest.mock import patch, MagicMock
        
        config = Config()
        processor = Processor(config)
        controller = Controller()
        
        # 创建一个模拟命令
        from src.processor import Command
        mock_command = Command(x=500, y=300, click=False)
        
        # 离合器状态下，控制器不应执行操作
        with patch.object(controller.mouse, 'move_to') as mock_move:
            controller.execute(mock_command, ControlState.CLUTCH)
            mock_move.assert_not_called()
        
        # 激活状态下，控制器应该移动鼠标
        with patch.object(controller.mouse, 'move_to') as mock_move:
            controller.execute(mock_command, ControlState.ACTIVE)
            mock_move.assert_called_once_with(500, 300)
