import pytest
from unittest.mock import patch, MagicMock
from src.controller import MouseController, Controller
from src.processor import Command, ControlState


class TestMouseController:
    """测试鼠标控制器"""
    
    @patch('src.controller.pyautogui')
    def test_move_to_absolute_position(self, mock_pyautogui):
        """测试绝对位置移动"""
        controller = MouseController()
        controller.move_to(500, 300)
        
        mock_pyautogui.moveTo.assert_called_once_with(500, 300)
    
    @patch('src.controller.pyautogui')
    def test_move_relative(self, mock_pyautogui):
        """测试相对移动"""
        controller = MouseController()
        controller.move_relative(50, -30)
        
        mock_pyautogui.moveRel.assert_called_once_with(50, -30)
    
    @patch('src.controller.pyautogui')
    def test_click(self, mock_pyautogui):
        """测试点击"""
        controller = MouseController()
        controller.click()
        
        mock_pyautogui.click.assert_called_once_with(button="left")
    
    @patch('src.controller.pyautogui')
    def test_click_with_right_button(self, mock_pyautogui):
        """测试右键点击"""
        controller = MouseController()
        controller.click(button="right")
        
        mock_pyautogui.click.assert_called_once_with(button="right")
    
    @patch('src.controller.pyautogui')
    def test_failsafe_enabled(self, mock_pyautogui):
        """测试安全机制启用"""
        controller = MouseController()
        
        assert mock_pyautogui.FAILSAFE == True


class TestController:
    """测试主控制器"""
    
    @patch('src.controller.pyautogui')
    def test_execute_idle_does_nothing(self, mock_pyautogui):
        """测试空闲状态不执行任何操作"""
        controller = Controller()
        command = Command(x=100, y=100)
        controller.execute(command, ControlState.IDLE)
        
        mock_pyautogui.moveTo.assert_not_called()
        mock_pyautogui.click.assert_not_called()
    
    @patch('src.controller.pyautogui')
    def test_execute_active_moves_mouse(self, mock_pyautogui):
        """测试激活状态移动鼠标"""
        controller = Controller()
        command = Command(x=500, y=300)
        controller.execute(command, ControlState.ACTIVE)
        
        mock_pyautogui.moveTo.assert_called_once_with(500, 300)
    
    @patch('src.controller.pyautogui')
    def test_execute_click_triggers_click(self, mock_pyautogui):
        """测试点击状态触发点击"""
        controller = Controller()
        command = Command(x=0, y=0, click=True)
        controller.execute(command, ControlState.CLICK)
        
        mock_pyautogui.click.assert_called_once_with(button="left")
    
    @patch('src.controller.pyautogui')
    def test_execute_clutch_activates_clutch(self, mock_pyautogui):
        """测试离合器状态激活离合器"""
        controller = Controller()
        command = Command(x=500, y=300)
        controller.execute(command, ControlState.CLUTCH)
        
        assert controller.clutch_active == True
        mock_pyautogui.moveTo.assert_not_called()
    
    @patch('src.controller.pyautogui')
    def test_clutch_deactivates_on_active(self, mock_pyautogui):
        """测试离合器在激活状态时取消"""
        controller = Controller()
        controller.clutch_active = True
        
        command = Command(x=500, y=300)
        controller.execute(command, ControlState.ACTIVE)
        
        assert controller.clutch_active == False
    
    @patch('src.controller.pyautogui')
    def test_execute_none_command_no_crash(self, mock_pyautogui):
        """测试空命令不会崩溃"""
        controller = Controller()
        controller.execute(None, ControlState.ACTIVE)
        
        mock_pyautogui.moveTo.assert_not_called()
    
    @patch('src.controller.pyautogui')
    def test_last_position_updated_on_active(self, mock_pyautogui):
        """测试最后位置在激活状态时更新"""
        controller = Controller()
        command = Command(x=800, y=600)
        controller.execute(command, ControlState.ACTIVE)
        
        assert controller.last_position == (800, 600)
