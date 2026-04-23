"""
控制层：执行 OS 级别操作

职责：
- 封装 pyautogui 鼠标控制
- 实现离合器状态管理
- 提供安全机制

约束：
- 不得知道 MediaPipe、摄像头
"""
import pyautogui
from typing import Optional

from .processor import Command, ControlState


class MouseController:
    """鼠标控制器"""

    def __init__(self) -> None:
        """初始化鼠标控制器"""
        pyautogui.FAILSAFE = True  # 安全退出机制
        pyautogui.PAUSE = 0.01     # 操作间隔

    def move_to(self, x: int, y: int) -> None:
        """移动到绝对屏幕坐标

        Args:
            x: 屏幕 X 坐标
            y: 屏幕 Y 坐标
        """
        pyautogui.moveTo(x, y)

    def move_relative(self, dx: int, dy: int) -> None:
        """相对移动

        Args:
            dx: X 方向位移
            dy: Y 方向位移
        """
        pyautogui.moveRel(dx, dy)

    def click(self, button: str = "left") -> None:
        """触发点击

        Args:
            button: 鼠标按钮 ("left", "right", "middle")
        """
        pyautogui.click(button=button)


class Controller:
    """主控制器：协调状态与执行"""

    def __init__(self) -> None:
        """初始化控制器"""
        self.mouse = MouseController()
        self.clutch_active = False
        self.last_position: Optional[tuple[int, int]] = None

    def execute(self, command: Optional[Command], state: ControlState) -> None:
        """执行命令

        Args:
            command: 处理器输出的命令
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
            return

        # 激活状态：移动鼠标
        if state == ControlState.ACTIVE and command:
            self.mouse.move_to(command.x, command.y)
            self.last_position = (command.x, command.y)
