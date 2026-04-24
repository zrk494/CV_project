"""
处理层：坐标映射 + 信号滤波 + 手势状态机

职责：
- 将归一化坐标映射到屏幕像素（增量模式）
- 实现鼠标加速算法
- 实现 Hamming 窗口信号滤波（替代 EMA）
- 管理手势状态机（含离合器）

约束：
- 不得直接调用 pyautogui
"""
import numpy as np
import math
import time
import logging
from dataclasses import dataclass
from typing import Optional
from enum import Enum

from .config import Config
from .perception import PerceptionOutput
from .utils.smoothing import SignalFilter, FilterConfig
from .utils.one_euro_filter import OneEuroFilter2D, OneEuroConfig

logger = logging.getLogger("AuraControl.Processor")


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
        return math.sqrt(self.x**2 + self.y**2)
    
    def to_tuple(self) -> tuple[float, float]:
        """转换为元组"""
        return (self.x, self.y)


@dataclass
class Command:
    """处理器输出的命令（支持绝对和增量两种模式）"""
    # 绝对坐标（传统模式）
    x: Optional[int] = None
    y: Optional[int] = None
    
    # 增量位移（新模式，推荐）
    dx: Optional[int] = None
    dy: Optional[int] = None
    
    click: bool = False


class ControlState(Enum):
    """控制状态"""
    IDLE = "idle"
    ACTIVE = "active"
    CLUTCH = "clutch"
    CLICK = "click"


class MouseAccelerator:
    """鼠标加速算法（可插拔策略接口）"""
    
    def __init__(self, config: dict):
        """初始化加速器
        
        Args:
            config: 加速配置
                - type: 策略类型 ("linear" | "sigmoid" | "quadratic")
                - base_gain: 基础增益
                - threshold: 加速阈值
                - accel_factor: 加速因子
        """
        self.accel_type = config.get('type', 'linear')
        self.base_gain = config.get('base_gain', 1.5)
        self.accel_threshold = config.get('threshold', 0.1)
        self.accel_factor = config.get('accel_factor', 2.0)
        
        logger.debug(f"加速器初始化: type={self.accel_type}, gain={self.base_gain}")
    
    def map_with_acceleration(self, delta: Vector2D, dt: float) -> Vector2D:
        """根据移动速度动态调整增益
        
        Args:
            delta: 位移向量
            dt: 时间间隔（秒）
            
        Returns:
            加速后的位移向量
        """
        if dt <= 0:
            dt = 0.016
        
        velocity = delta.magnitude() / dt
        
        if velocity < self.accel_threshold:
            # 线性区域：精准控制
            gain = self.base_gain
        else:
            # 加速区域：根据策略类型计算
            accel_ratio = velocity / self.accel_threshold
            
            if self.accel_type == "linear":
                gain = self.base_gain * (1 + (accel_ratio - 1) * 0.5)
            elif self.accel_type == "sigmoid":
                # S 曲线：平滑过渡
                sig = 1 / (1 + math.exp(-0.3 * (accel_ratio - 3)))
                gain = self.base_gain * (1 + sig * (self.accel_factor - 1))
            elif self.accel_type == "quadratic":
                # 二次曲线：激进加速
                gain = self.base_gain * (accel_ratio ** self.accel_factor)
            elif self.accel_type == "cubic":
                # 三次曲线：超激进（适合大屏快速定位）
                gain = self.base_gain * (accel_ratio ** (self.accel_factor * 1.5))
            else:
                gain = self.base_gain
        
        return delta * gain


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
        self.click_cooldown = 0.3
    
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
            current_time = time.time()
        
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
            index_tip = perception.hand_landmarks[8]
            thumb_tip = perception.hand_landmarks[4]
            
            distance = math.sqrt(
                (index_tip[0] - thumb_tip[0])**2 +
                (index_tip[1] - thumb_tip[1])**2
            )
            
            if distance < self.click_threshold:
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
    """主处理器：协调所有处理逻辑
    
    增量模式设计：
    - 输出相对位移 (dx, dy) 而非绝对坐标 (x, y)
    - 使用 move_relative 而非 move_to
    - 更自然的用户体验（无跳跃感）
    """
    
    def __init__(self, config: Config):
        """初始化处理器
        
        Args:
            config: 配置对象
        """
        self.config = config
        
        # 屏幕分辨率
        self.screen_width = config.get('display', 'window_width', default=1280)
        self.screen_height = config.get('display', 'window_height', default=720)
        
        # 灵敏度参数（用于增量映射）
        self.sensitivity_x = config.get('processor', 'sensitivity_x', default=800)
        self.sensitivity_y = config.get('processor', 'sensitivity_y', default=600)
        
        # 初始化组件
        accel_config = config.get('processor', 'mouse_acceleration', default={})
        self.accelerator = MouseAccelerator(accel_config)
        
        dead_zone_threshold = config.get('processor', 'dead_zone', default=0.02)
        self.dead_zone = DeadZone(dead_zone_threshold)
        
        # 滤波器初始化（默认使用 One-Euro 自适应滤波）
        filter_type = config.get('processor', 'filter_type', default='one_euro')
        
        if filter_type == "one_euro":
            # One-Euro 自适应低通滤波器（推荐用于手势/面部追踪）
            one_euro_config = OneEuroConfig(
                min_cutoff=config.get('processor', 'one_euro_min_cutoff', default=0.5),
                beta=config.get('processor', 'one_euro_beta', default=1.0),
                derivate_cutoff=config.get('processor', 'one_euro_derivate_cutoff', default=1.0)
            )
            self.one_euro_filter = OneEuroFilter2D(one_euro_config)
            self.filter = None
            logger.info(f"One-Euro 滤波器初始化: min_cutoff={one_euro_config.min_cutoff}, "
                       f"beta={one_euro_config.beta}")
        else:
            # 传统 Hamming/EMA 滤波器（向后兼容）
            filter_config = FilterConfig(
                filter_type=filter_type,
                window_size=config.get('processor', 'window_size', default=5),
                ema_alpha=config.get('processor', 'filter_alpha', default=0.3)
            )
            self.filter = SignalFilter(filter_config)
            self.one_euro_filter = None
            logger.info(f"滤波器初始化: {filter_config.filter_type}, "
                       f"延迟={self.filter.get_latency_frames()}帧")
        
        self.filter_type = filter_type
        
        click_threshold = config.get('processor', 'click_threshold', default=0.05)
        self.state_machine = GestureStateMachine(click_threshold)
        
        # 参考位置（校准用）
        self.reference_position: Optional[tuple[float, float]] = None
        self.is_calibrated = False
        
        # 速度限制（防止失控）
        self.max_dx_per_frame = config.get('processor', 'max_dx_per_frame', default=50)
        self.max_dy_per_frame = config.get('processor', 'max_dy_per_frame', default=50)
    
    def calibrate(self, position: tuple[float, float]) -> None:
        """执行校准，设置参考位置
        
        Args:
            position: 校准时的眼睛中心坐标（归一化 [0.0, 1.0]）
        """
        self.reference_position = position
        
        # 重置所有滤波器状态（确保零延迟启动）
        if self.filter is not None:
            self.filter.reset()
        if self.one_euro_filter is not None:
            self.one_euro_filter.reset()
        
        self.is_calibrated = True
        logger.info(f"校准完成: 参考位置={position}")
    
    def process(self, perception: PerceptionOutput, clutch_button: bool,
                current_time: float = None) -> Optional[Command]:
        """处理单帧数据（增量模式）
        
        Args:
            perception: 感知层输出
            clutch_button: 离合器按钮状态
            current_time: 当前时间
            
        Returns:
            鼠标命令（包含 dx/dy 相对位移）或 None
        """
        if current_time is None:
            current_time = time.time()
        
        # 更新状态机
        state = self.state_machine.update(perception, clutch_button, current_time)
        
        # 离合器/空闲状态：不输出命令
        if state in (ControlState.CLUTCH, ControlState.IDLE):
            return None
        
        # 点击状态：只触发点击
        if state == ControlState.CLICK:
            return Command(click=True)
        
        # 激活状态：计算增量位移
        # 优先使用 tracking_point（新方法），回退到 eyes_center（向后兼容）
        track_pos = perception.tracking_point or perception.eyes_center
        if track_pos is None:
            return None
        
        # 未校准：不输出命令（等待显式校准）
        if not self.is_calibrated or self.reference_position is None:
            return None
        
        # 计算相对于参考位置的偏移（归一化坐标）
        delta_x = track_pos[0] - self.reference_position[0]
        delta_y = track_pos[1] - self.reference_position[1]
        
        # 应用死区
        delta = Vector2D(delta_x, delta_y)
        delta_filtered = self.dead_zone.apply(delta)
        
        if delta_filtered is None:
            return None
        
        # 应用信号滤波（One-Euro 或 Hamming/EMA）
        if self.filter_type == "one_euro" and self.one_euro_filter is not None:
            # One-Euro 自适应低通滤波（速度感知，动态调整平滑强度）
            smooth_x, smooth_y = self.one_euro_filter.update(
                delta_filtered.x, delta_filtered.y, current_time
            )
        elif self.filter is not None:
            # 传统 Hamming/EMA 滤波（向后兼容）
            smooth_x, smooth_y = self.filter.update(delta_filtered.x, delta_filtered.y)
        else:
            # 无滤波（直接使用原始值）
            smooth_x, smooth_y = delta_filtered.x, delta_filtered.y
        
        delta_smoothed = Vector2D(smooth_x, smooth_y)
        
        # 应用鼠标加速
        dt = 0.016  # 假设 60FPS
        delta_accelerated = self.accelerator.map_with_acceleration(delta_smoothed, dt)
        
        # 映射到屏幕像素（增量模式）
        dx = int(delta_accelerated.x * self.sensitivity_x)
        dy = int(delta_accelerated.y * self.sensitivity_y)
        
        # 速度限制（防止失控跳跃）
        dx = max(-self.max_dx_per_frame, min(self.max_dx_per_frame, dx))
        dy = max(-self.max_dy_per_frame, min(self.max_dy_per_frame, dy))
        
        # 忽略极小位移（避免无效移动）
        if abs(dx) < 1 and abs(dy) < 1:
            return None
        
        return Command(dx=dx, dy=dy, click=False)
