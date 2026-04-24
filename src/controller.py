"""
控制层：执行 OS 级别操作

职责：
- 封装 pyautogui 鼠标控制
- 支持增量移动模式（move_relative）和绝对坐标模式（move_to）
- 实现离合器状态管理
- 提供安全机制（FAILSAFE + 边界检查）

约束：
- 不得知道 MediaPipe、摄像头
"""
import pyautogui
import logging
from typing import Optional

from .processor import Command, ControlState

logger = logging.getLogger("AuraControl.Controller")


class MouseController:
    """鼠标控制器"""
    
    def __init__(self) -> None:
        """初始化鼠标控制器"""
        pyautogui.FAILSAFE = True  # 安全退出机制（鼠标到角落自动停止）
        pyautogui.PAUSE = 0.01     # 操作间隔，防止过快
        self._failsafe_margin = 10  # 安全边距（像素）
        
        logger.debug("鼠标控制器初始化: FAILSAFE=ON, PAUSE=10ms")
    
    def move_to(self, x: Optional[int], y: Optional[int]) -> None:
        """移动到绝对屏幕坐标
        
        Args:
            x: 屏幕 X 坐标
            y: 屏幕 Y 坐标
        """
        if x is None or y is None:
            return
        
        screen_width, screen_height = pyautogui.size()
        
        # 安全边界检查：防止触发 failsafe
        x = max(self._failsafe_margin, min(x, screen_width - self._failsafe_margin - 1))
        y = max(self._failsafe_margin, min(y, screen_height - self._failsafe_margin - 1))
        
        pyautogui.moveTo(x, y)
    
    def move_relative(self, dx: Optional[int], dy: Optional[int]) -> None:
        """相对移动（增量模式，推荐）
        
        Args:
            dx: X 方向位移（正=右，负=左）
            dy: Y 方向位移（正=下，负=上）
        """
        if dx is None or dy is None:
            return
        
        if dx == 0 and dy == 0:
            return
        
        # 边界检查：防止触发 FAILSAFE（鼠标到达屏幕角落）
        current_x, current_y = pyautogui.position()
        screen_w, screen_h = pyautogui.size()
        
        new_x = current_x + dx
        new_y = current_y + dy
        
        # 限制在安全区域内（距离边缘至少 _failsafe_margin 像素）
        margin = self._failsafe_margin
        safe_x = max(margin, min(new_x, screen_w - margin - 1))
        safe_y = max(margin, min(new_y, screen_h - margin - 1))
        
        # 计算实际可执行的位移
        actual_dx = int(safe_x) - current_x
        actual_dy = int(safe_y) - current_y
        
        if actual_dx != 0 or actual_dy != 0:
            pyautogui.moveRel(actual_dx, actual_dy)
    
    def click(self, button: str = "left") -> None:
        """触发点击
        
        Args:
            button: 鼠标按钮 ("left", "right", "middle")
        """
        pyautogui.click(button=button)


class Controller:
    """主控制器：协调状态与执行
    
    支持两种模式：
    1. 增量模式（默认）：使用 Command.dx/dy + move_relative()
    2. 绝对模式：使用 Command.x/y + move_to()
    """
    
    def __init__(self) -> None:
        """初始化控制器"""
        self.mouse = MouseController()
        self.clutch_active = False
        self.last_position: Optional[tuple[int, int]] = None
    
    def execute(self, command: Optional[Command], state: ControlState) -> None:
        """执行命令
        
        Args:
            command: 处理器输出的命令（支持增量/绝对两种格式）
            state: 当前控制状态
        """
        # 离合器状态：忽略所有输入
        if state == ControlState.CLUTCH:
            self.clutch_active = True
            return
        
        self.clutch_active = False
        
        # 空闲状态：不执行操作
        if state == ControlState.IDLE:
            return
        
        # 点击状态
        if state == ControlState.CLICK and command and command.click:
            self.mouse.click()
            logger.debug("执行: click()")
            return
        
        # 移动状态：优先使用增量模式，回退到绝对坐标
        if state == ControlState.ACTIVE and command:
            # 增量模式（推荐）
            if command.dx is not None and command.dy is not None:
                self.mouse.move_relative(command.dx, command.dy)
                
                if abs(command.dx) > 5 or abs(command.dy) > 5:
                    logger.debug(f"执行: move_relative({command.dx:+d}, {command.dy:+d})")
            
            # 绝对坐标模式（兼容旧接口）
            elif command.x is not None and command.y is not None:
                self.mouse.move_to(command.x, command.y)
                logger.debug(f"执行: move_to({command.x}, {command.y})")
