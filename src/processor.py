"""
处理层：坐标映射 + 信号滤波 + 手势状态机

职责：
- 将归一化坐标映射到屏幕像素
- 实现鼠标加速算法
- 实现信号滤波（消除抖动）
- 管理手势状态机（含离合器）

约束：
- 不得直接调用 pyautogui
"""
import numpy as np
from dataclasses import dataclass
from typing import Optional
from enum import Enum

from .config import Config
from .perception import PerceptionOutput


@dataclass
class Vector2D:
    """二维向量"""
    x: float
    y: float

    def __add__(self, other: 'Vector2D') -> 'Vector2D':
        return Vector2D(self.x + other.x, self.y + other.y)

    def __mul__(self, scalar: float) -> 'Vector2D':
        return Vector2D(self.x * scalar, self.y * scalar)

    def magnitude(self) -> float:
        """向量长度"""
        return np.sqrt(self.x**2 + self.y**2)

    def to_tuple(self) -> tuple[float, float]:
        """转换为元组"""
        return (self.x, self.y)


@dataclass
class Command:
    """处理器输出的命令"""
    x: int  # 屏幕 X 坐标
    y: int  # 屏幕 Y 坐标
    click: bool = False  # 是否触发点击


class ControlState(Enum):
    """控制状态"""
    IDLE = "idle"
    ACTIVE = "active"
    CLUTCH = "clutch"
    CLICK = "click"


class MouseAccelerator:
    """鼠标加速算法"""

    def __init__(self, config: dict):
        """初始化加速器

        Args:
            config: 加速配置
                - base_gain: 基础增益
                - threshold: 加速阈值
                - accel_factor: 加速因子
        """
        self.base_gain = config.get('base_gain', 1.5)
        self.accel_threshold = config.get('threshold', 0.1)
        self.accel_factor = config.get('accel_factor', 2.0)

    def map_with_acceleration(self, delta: Vector2D, dt: float) -> Vector2D:
        """根据移动速度动态调整增益

        Args:
            delta: 位移向量
            dt: 时间间隔（秒）

        Returns:
            加速后的位移向量
        """
        if dt <= 0:
            dt = 0.016  # 默认 60FPS

        velocity = delta.magnitude() / dt

        if velocity < self.accel_threshold:
            # 线性区域：精准控制
            gain = self.base_gain
        else:
            # 加速区域：指数放大
            accel_ratio = velocity / self.accel_threshold
            gain = self.base_gain * (accel_ratio ** self.accel_factor)

        return delta * gain


class SignalFilter:
    """指数移动平均滤波"""

    def __init__(self, alpha: float = 0.3):
        """初始化滤波器

        Args:
            alpha: 平滑系数（越小滤波越强，0-1 之间）
        """
        self.alpha = alpha
        self.filtered_value: Optional[Vector2D] = None

    def update(self, raw_value: Vector2D) -> Vector2D:
        """更新滤波值

        Args:
            raw_value: 原始输入值

        Returns:
            滤波后的值
        """
        if self.filtered_value is None:
            self.filtered_value = raw_value
        else:
            self.filtered_value = Vector2D(
                self.alpha * raw_value.x + (1 - self.alpha) * self.filtered_value.x,
                self.alpha * raw_value.y + (1 - self.alpha) * self.filtered_value.y
            )
        return self.filtered_value

    def reset(self) -> None:
        """重置滤波器"""
        self.filtered_value = None


class DeadZone:
    """死区处理"""

    def __init__(self, threshold: float = 0.02):
        """初始化死区

        Args:
            threshold: 死区阈值
        """
        self.threshold = threshold

    def apply(self, delta: Vector2D) -> Optional[Vector2D]:
        """应用死区

        Args:
            delta: 输入位移

        Returns:
            在死区外返回原值，在死区内返回 None
        """
        if delta.magnitude() < self.threshold:
            return None
        return delta


class GestureStateMachine:
    """手势状态机"""

    def __init__(self, click_threshold: float = 0.05):
        """初始化状态机

        Args:
            click_threshold: 捏合点击阈值（食指 - 拇指距离）
        """
        self.current_state = ControlState.IDLE
        self.click_threshold = click_threshold
        self.clutch_button_pressed = False
        self.last_click_time = 0.0
        self.click_cooldown = 0.3  # 点击冷却时间（秒）

    def update(self, perception: PerceptionOutput, clutch_button: bool,
               current_time: float = None) -> ControlState:
        """更新状态机

        Args:
            perception: 感知层输出
            clutch_button: 离合器按钮状态
            current_time: 当前时间（秒）

        Returns:
            当前控制状态
        """
        self.clutch_button_pressed = clutch_button

        if current_time is None:
            current_time = 0.0

        # 优先级 1：离合器按钮
        if clutch_button:
            self.current_state = ControlState.CLUTCH
            return self.current_state

        # 优先级 2：张开手掌手势
        if perception.gestures and "Open_Palm" in perception.gestures:
            self.current_state = ControlState.CLUTCH
            return self.current_state

        # 优先级 3：捏合检测
        if perception.hand_landmarks and len(perception.hand_landmarks) >= 9:
            # 食指指尖 (#8) vs 拇指指尖 (#4)
            index_tip = perception.hand_landmarks[8]
            thumb_tip = perception.hand_landmarks[4]

            distance = np.sqrt(
                (index_tip[0] - thumb_tip[0])**2 +
                (index_tip[1] - thumb_tip[1])**2
            )

            if distance < self.click_threshold:
                # 冷却时间检查
                if current_time - self.last_click_time > self.click_cooldown:
                    self.current_state = ControlState.CLICK
                    self.last_click_time = current_time
                    return self.current_state

        # 默认：激活模式
        if perception.eyes_center is not None:
            self.current_state = ControlState.ACTIVE
        else:
            self.current_state = ControlState.IDLE

        return self.current_state


class Processor:
    """主处理器：协调所有处理逻辑"""

    def __init__(self, config: Config):
        """初始化处理器

        Args:
            config: 配置对象
        """
        self.config = config

        # 屏幕分辨率（从配置或系统获取）
        self.screen_width = config.get('display', 'window_width', default=1280)
        self.screen_height = config.get('display', 'window_height', default=720)

        # 初始化组件
        accel_config = config.get('processor', 'mouse_acceleration', default={})
        self.accelerator = MouseAccelerator(accel_config)

        dead_zone_threshold = config.get('processor', 'dead_zone', default=0.02)
        self.dead_zone = DeadZone(dead_zone_threshold)

        filter_alpha = config.get('processor', 'filter_alpha', default=0.3)
        self.filter = SignalFilter(filter_alpha)

        click_threshold = config.get('processor', 'click_threshold', default=0.05)
        self.state_machine = GestureStateMachine(click_threshold)

        # 参考位置（校准用）
        self.reference_position: Optional[tuple[float, float]] = None

    def set_reference_position(self, position: tuple[float, float]) -> None:
        """设置校准参考位置"""
        self.reference_position = position

    def process(self, perception: PerceptionOutput, clutch_button: bool,
                current_time: float = None) -> Optional[Command]:
        """处理单帧数据

        Args:
            perception: 感知层输出
            clutch_button: 离合器按钮状态
            current_time: 当前时间

        Returns:
            鼠标命令或 None（离合器状态）
        """
        import time
        if current_time is None:
            current_time = time.time()

        # 更新状态机
        state = self.state_machine.update(perception, clutch_button, current_time)

        # 离合器状态：不输出命令
        if state == ControlState.CLUTCH:
            return None

        # 空闲状态：不输出命令
        if state == ControlState.IDLE or perception.eyes_center is None:
            return None

        # 点击状态
        if state == ControlState.CLICK:
            return Command(x=0, y=0, click=True)

        # 激活状态：计算鼠标位置
        # 计算相对于参考位置的偏移
        if self.reference_position is None:
            self.reference_position = perception.eyes_center

        delta_x = perception.eyes_center[0] - self.reference_position[0]
        delta_y = perception.eyes_center[1] - self.reference_position[1]

        # 应用死区
        delta = Vector2D(delta_x, delta_y)
        delta_filtered = self.dead_zone.apply(delta)

        if delta_filtered is None:
            return None

        # 应用滤波
        delta_filtered = self.filter.update(delta_filtered)

        # 应用鼠标加速
        dt = 0.016  # 假设 60FPS
        delta_accelerated = self.accelerator.map_with_acceleration(delta_filtered, dt)

        # 映射到屏幕坐标
        screen_x = int((0.5 + delta_accelerated.x) * self.screen_width)
        screen_y = int((0.5 + delta_accelerated.y) * self.screen_height)

        # 限制在屏幕范围内
        screen_x = max(0, min(self.screen_width - 1, screen_x))
        screen_y = max(0, min(self.screen_height - 1, screen_y))

        return Command(x=screen_x, y=screen_y, click=False)
