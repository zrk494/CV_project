import pytest
from unittest.mock import patch, MagicMock, call
from src.controller import MouseController, Controller
from src.processor import Command, ControlState


class TestMouseController:
    """测试鼠标控制器"""
    
    @patch('src.controller.pyautogui')
    def test_move_to_absolute_position(self, mock_pyautogui):
        """测试绝对位置移动"""
        controller = MouseController()
        
        # 模拟屏幕尺寸
        mock_pyautogui.size.return_value = (1920, 1080)
        
        controller.move_to(500, 300)
        
        # 验证调用了 moveTo（带边界检查）
        assert mock_pyautogui.moveTo.called
        call_args = mock_pyautogui.moveTo.call_args[0]
        assert call_args[0] == 500
        assert call_args[1] == 300
    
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
    
    @patch('src.controller.pyautogui')
    def test_move_to_applies_failsafe_margin(self, mock_pyautogui):
        """测试绝对位置移动应用安全边距"""
        controller = MouseController()
        
        # 模拟小屏幕尺寸
        mock_pyautogui.size.return_value = (100, 100)
        
        # 尝试移动到角落（应被限制）
        controller.move_to(0, 0)
        call_args = mock_pyautogui.moveTo.call_args[0]
        assert call_args[0] >= controller._failsafe_margin
        assert call_args[1] >= controller._failsafe_margin
    
    @patch('src.controller.pyautogui')
    def test_move_relative_ignores_zero_delta(self, mock_pyautogui):
        """测试相对移动忽略零位移"""
        controller = MouseController()
        controller.move_relative(0, 0)
        
        mock_pyautogui.moveRel.assert_not_called()


class TestController:
    """测试主控制器（增量模式）"""
    
    @patch('src.controller.pyautogui')
    def test_execute_idle_does_nothing(self, mock_pyautogui):
        """测试空闲状态不执行任何操作"""
        controller = Controller()
        command = Command(dx=10, dy=20)
        controller.execute(command, ControlState.IDLE)
        
        mock_pyautogui.moveRel.assert_not_called()
        mock_pyautogui.click.assert_not_called()
    
    @patch('src.controller.pyautogui')
    def test_execute_active_moves_mouse_relative(self, mock_pyautogui):
        """测试激活状态使用相对移动（增量模式）"""
        controller = Controller()
        command = Command(dx=50, dy=-30)  # 增量模式
        controller.execute(command, ControlState.ACTIVE)
        
        # 应该调用 moveRel 而非 moveTo
        mock_pyautogui.moveRel.assert_called_once_with(50, -30)
        mock_pyautogui.moveTo.assert_not_called()
    
    @patch('src.controller.pyautogui')
    def test_execute_active_fallback_to_absolute(self, mock_pyautogui):
        """测试激活状态回退到绝对坐标（兼容旧接口）"""
        controller = Controller()
        
        # 模拟屏幕尺寸（move_to 需要调用 pyautogui.size()）
        mock_pyautogui.size.return_value = (1920, 1080)
        
        command = Command(x=500, y=300)  # 绝对模式（无 dx/dy）
        controller.execute(command, ControlState.ACTIVE)
        
        # 应该调用 moveTo
        mock_pyautogui.moveTo.assert_called_once()
    
    @patch('src.controller.pyautogui')
    def test_execute_click_triggers_click(self, mock_pyautogui):
        """测试点击状态触发点击"""
        controller = Controller()
        command = Command(click=True)
        controller.execute(command, ControlState.CLICK)
        
        mock_pyautogui.click.assert_called_once_with(button="left")
    
    @patch('src.controller.pyautogui')
    def test_execute_clutch_activates_clutch(self, mock_pyautogui):
        """测试离合器状态激活离合器"""
        controller = Controller()
        command = Command(dx=50, dy=30)
        controller.execute(command, ControlState.CLUTCH)
        
        assert controller.clutch_active == True
        mock_pyautogui.moveRel.assert_not_called()
    
    @patch('src.controller.pyautogui')
    def test_clutch_deactivates_on_active(self, mock_pyautogui):
        """测试离合器在激活状态时取消"""
        controller = Controller()
        controller.clutch_active = True
        
        command = Command(dx=50, dy=30)
        controller.execute(command, ControlState.ACTIVE)
        
        assert controller.clutch_active == False
    
    @patch('src.controller.pyautogui')
    def test_execute_none_command_no_crash(self, mock_pyautogui):
        """测试空命令不会崩溃"""
        controller = Controller()
        controller.execute(None, ControlState.ACTIVE)
        
        mock_pyautogui.moveRel.assert_not_called()
        mock_pyautogui.moveTo.assert_not_called()
    
    @patch('src.controller.pyautogui')
    def test_small_delta_ignored(self, mock_pyautogui):
        """测试极小位移被忽略（<1 像素）"""
        controller = Controller()
        command = Command(dx=0, dy=0)  # 极小位移
        controller.execute(command, ControlState.ACTIVE)
        
        # 不应该调用任何移动函数
        mock_pyautogui.moveRel.assert_not_called()
    
    @patch('src.controller.pyautogui')
    def test_priority_dx_over_xy(self, mock_pyautogui):
        """测试优先使用 dx/dy 而非 x/y"""
        controller = Controller()
        # 同时设置增量和绝对坐标，应优先使用增量
        command = Command(x=999, y=999, dx=100, dy=200)
        controller.execute(command, ControlState.ACTIVE)
        
        # 应该调用 moveRel（增量模式优先）
        mock_pyautogui.moveRel.assert_called_once_with(100, 200)
        mock_pyautogui.moveTo.assert_not_called()
