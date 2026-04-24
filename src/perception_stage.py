"""
感知层 Pipeline Stage

职责：
- 封装 Perception 模块的帧处理逻辑
- 从原始摄像头帧中提取人脸关键点和手势信息
- 输出标准化的 PerceptionOutput 对象

设计约束（Pipeline Stage 接口）：
- 仅调用 perception.process_frame()，不包含其他业务逻辑
- 将结果写入 context.perception_output
- 记录时间戳到 context.timestamp
"""
import time
import logging

from .pipeline_base import PipelineStage, PipelineContext
from .perception import Perception


class PerceptionStage(PipelineStage):
    """感知层阶段：负责从原始帧中提取视觉信息
    
    该阶段是 Pipeline 的第一个数据处理阶段，接收原始摄像头帧，
    调用 MediaPipe 双模型进行推理，输出归一化的关键点坐标和手势识别结果。
    
    Usage:
        >>> perception = Perception(config)
        >>> stage = PerceptionStage(perception)
        >>> context = PipelineContext(frame=raw_bgr_frame)
        >>> result = stage.process(context)
        >>> print(result.perception_output.eyes_center)  # (0.5, 0.5)
    """
    
    def __init__(self, perception: Perception):
        """初始化感知层阶段
        
        Args:
            perception: 已初始化的 Perception 实例（包含双模型）
        """
        self.perception = perception
        self.logger = logging.getLogger("Pipeline.Perception")
    
    def name(self) -> str:
        return "Perception"
    
    def process(self, context: PipelineContext) -> PipelineContext:
        """处理单帧图像（感知层逻辑）
        
        Args:
            context: 包含 frame 字段的上下文
            
        Returns:
            更新后的上下文（包含 perception_output 和 timestamp）
        """
        frame = context.frame
        
        perception_output = self.perception.process_frame(frame)
        
        context.perception_output = perception_output
        context.timestamp = time.time()
        
        return context
