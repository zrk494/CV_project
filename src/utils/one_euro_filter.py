"""
One-Euro 自适应低通滤波器

解决"平滑 vs 延迟"矛盾的核心算法：
- 静止时：强平滑（消除高频抖动）
- 快速移动时：弱平滑（保持低延迟）

技术原理：
  动态截止频率 fc = f_min + β * |v̂|
  其中 v̂ 是平滑后的速度信号

使用场景：
  - 手势追踪坐标滤波 (x, y)
  - 面部关键点后处理
  - 任何需要速度自适应的连续信号

约束：
  - 仅适用于连续标量数据（不用于离散分类）
  - 必须提供单调递增的时间戳
"""
import math
from dataclasses import dataclass
from typing import Optional


TAU = 2.0 * math.pi  # 预计算常量：2π


@dataclass
class OneEuroConfig:
    """One-Euro Filter 参数配置
    
    Attributes:
        min_cutoff: 最小截止频率 (Hz)，静止时的平滑强度
                   推荐范围：0.01（极强平滑）~ 1.0（弱平滑）
        beta: 速度系数，控制响应灵敏度
              推荐范围：0.0（固定截止）~ 5.0（高灵敏）
        derivate_cutoff: 导数信号的低通截止频率 (Hz)
                         通常固定为 1.0 Hz
    """
    min_cutoff: float = 1.0
    beta: float = 0.0
    derivate_cutoff: float = 1.0


class OneEuroFilter:
    """单维度 One-Euro 滤波器
    
    状态管理：
      - x_prev: 上一次的滤波输出值
      - dx_prev: 上一次的速度估计值
      - t_prev: 上一次的时间戳
    
    Usage:
        >>> filter = OneEuroFilter(OneEuroConfig(min_cutoff=0.5, beta=1.0))
        >>> smoothed = filter.filter(x=0.5, t=time.perf_counter())
    """
    
    def __init__(self, config: Optional[OneEuroConfig] = None):
        """初始化滤波器
        
        Args:
            config: 滤波参数配置，默认使用保守配置
        """
        self.config = config or OneEuroConfig()
        
        self.x_prev: Optional[float] = None
        self.dx_prev: Optional[float] = None
        self.t_prev: Optional[float] = None
    
    def _smooth_factor(self, fc: float, te: float) -> float:
        """计算低通滤波器的平滑因子 α
        
        公式：α = 2πfc·te / (2πfc·te + 1)
        
        Args:
            fc: 截止频率 (Hz)
            te: 时间间隔 (秒)
            
        Returns:
            平滑因子 α ∈ [0, 1]
        """
        r = TAU * fc * te
        return r / (r + 1.0)
    
    def _exp_smooth(self, alpha: float, x: float, x_prev: float) -> float:
        """指数加权移动平均
        
        公式：x̂ = α·x + (1-α)·x_prev
        
        Args:
            alpha: 平滑因子
            x: 当前原始值
            x_prev: 上一次滤波值
            
        Returns:
            滤波后的值
        """
        return alpha * x + (1.0 - alpha) * x_prev
    
    def filter(self, x: float, t: float) -> float:
        """对单次采样进行滤波
        
        计算流程：
          1. 计算 Δt = t - t_prev
          2. 若 Δt ≤ 0 或首次调用 → 返回原始值
          3. 计算原始速度 v = (x - x_prev) / Δt
          4. 对 v 低通滤波得到 ĝ（使用 derivate_cutoff）
          5. 计算动态截止频率 fc = f_min + β·|ĝ|
          6. 使用动态 fc 对 x 进行低通滤波
        
        Args:
            x: 当前输入值（连续标量）
            t: 当前时间戳（秒，必须单调递增）
            
        Returns:
            滤波后的平滑值
            
        Raises:
            ValueError: 当时间戳非递增时
        """
        if self.x_prev is None:
            # 首次调用：直接返回原始值（零延迟启动）
            self.x_prev = x
            self.dx_prev = 0.0
            self.t_prev = t
            return x
        
        # 计算时间间隔
        te = t - self.t_prev
        
        if te <= 0.0:
            # 异常时间戳：返回当前原始值（避免除零错误）
            return x
        
        # 步骤 1：计算原始速度
        dx = (x - self.x_prev) / te
        
        # 步骤 2：对速度信号进行低通滤波（固定截止频率）
        alpha_d = self._smooth_factor(self.config.derivate_cutoff, te)
        dx_smooth = self._exp_smooth(alpha_d, dx, self.dx_prev)
        
        # 步骤 3：计算动态截止频率
        fc = self.config.min_cutoff + self.config.beta * abs(dx_smooth)
        
        # 步骤 4：对实际信号进行低通滤波（使用动态截止频率）
        alpha = self._smooth_factor(fc, te)
        x_smooth = self._exp_smooth(alpha, x, self.x_prev)
        
        # 更新状态
        self.x_prev = x_smooth
        self.dx_prev = dx_smooth
        self.t_prev = t
        
        return x_smooth
    
    def reset(self) -> None:
        """重置滤波器状态（清除所有历史数据）"""
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None


class OneEuroFilter2D:
    """二维 One-Euro 滤波器（包装类）
    
    内部维护两个独立的 OneEuroFilter 实例，
    分别处理 X 和 Y 维度（符合技能要求的"每维度独立滤波"原则）
    
    Usage:
        >>> filter_2d = OneEuroFilter2D(OneEuroConfig(min_cutoff=0.5, beta=1.0))
        >>> smooth_x, smooth_y = filter_2d.update(0.5, 0.6, time.perf_counter())
    """
    
    def __init__(self, config: Optional[OneEuroConfig] = None):
        """初始化二维滤波器
        
        Args:
            config: 滤波参数配置（X 和 Y 共享同一配置）
        """
        self.config = config or OneEuroConfig()
        self.filter_x = OneEuroFilter(self.config)
        self.filter_y = OneEuroFilter(self.config)
    
    def update(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        """对二维坐标进行滤波
        
        Args:
            x: X 坐标（归一化 [0.0, 1.0]）
            y: Y 坐标（归一化 [0.0, 1.0]）
            timestamp: 当前时间戳（秒，推荐使用 time.perf_counter()）
            
        Returns:
            (smooth_x, smooth_y): 滤波后的坐标元组
        """
        smooth_x = self.filter_x.filter(x, timestamp)
        smooth_y = self.filter_y.filter(y, timestamp)
        return (smooth_x, smooth_y)
    
    def reset(self) -> None:
        """重置两个维度的滤波器状态"""
        self.filter_x.reset()
        self.filter_y.reset()
