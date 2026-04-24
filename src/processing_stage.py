"""
处理层 Pipeline Stage

职责：
- 封装 Processor 模块的业务逻辑
- 执行坐标映射、信号滤波、状态机更新
- 输出鼠标命令（Command）和控制状态（ControlState）

设计约束（Pipeline Stage 接口）：
- 仅调用 processor.process()，不包含其他业务逻辑
- 将结果写入 context.command 和 context.state
- 支持动态更新离合器状态
"""
import logging

from .pipeline_base import PipelineStage, PipelineContext
from .processor import Processor


class ProcessingStage(PipelineStage):
    """处理层阶段：将感知数据转换为控制命令
    
    该阶段接收感知层的输出（关键点坐标），经过以下处理链：
    1. 死区过滤（消除微小抖动）
    2. Hamming/EMA 信号滤波（平滑轨迹）
    3. 鼠标加速策略（可插拔曲线）
    4. 增量坐标映射（转换为屏幕像素位移）
    5. 手势状态机（IDLE/ACTIVE/CLUTCH/CLICK）
    
    Usage:
        >>> processor = Processor(config)
        >>> processor.calibrate((0.5, 0.5))  # 先校准
        >>> stage = ProcessingStage(processor)
        >>> stage.set_clutch_button(False)
        >>> 
        >>> context = PipelineContext(perception_output=perception_result)
        >>> result = stage.process(context)
        >>> print(result.command.dx, result.command.dy)  # (+12, -5)
        >>> print(result.state.value)  # "active"
    """
    
    def __init__(self, processor: Processor):
        """初始化处理层阶段
        
        Args:
            processor: 已初始化的 Processor 实例（含滤波器和加速器）
        """
        self.processor = processor
        self.clutch_button: bool = False
        self.logger = logging.getLogger("Pipeline.Processing")
    
    def set_clutch_button(self, state: bool) -> None:
        """动态更新离合器按钮状态（由外部键盘事件驱动）
        
        Args:
            state: True=离合器按下（暂停控制），False=正常模式
        """
        self.clutch_button = state
    
    def name(self) -> str:
        return "Processing"
    
    def process(self, context: PipelineContext) -> PipelineContext:
        """处理感知数据（处理层逻辑）
        
        Args:
            context: 包含 perception_output 的上下文
            
        Returns:
            更新后的上下文（包含 command 和 state）
        """
        perception = context.perception_output
        command = self.processor.process(perception, self.clutch_button)
        state = self.processor.state_machine.current_state
        
        context.command = command
        context.state = state
        
        return context
