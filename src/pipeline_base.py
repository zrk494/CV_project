"""
Pipeline 编排器基础设施

职责：
- 定义 Pipeline 阶段接口（PipelineStage）
- 实现 Pipeline 上下文（PipelineContext）用于阶段间数据传递
- 提供 PipelineOrchestrator 协调各阶段的顺序执行

设计原则（遵循 Pipeline Orchestrator Pattern）：
- 编排器不包含任何业务逻辑
- 每个阶段独立且可测试
- 数据通过 Context 对象显式传递
- 错误快速失败（fail-fast）
- 单线程确定性执行

约束：
- Pipeline.tick() 方法必须 <50 行
- 每行代表一个逻辑动作
- 无嵌套条件分支（仅用于错误检查）
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional
import logging
import time


@dataclass
class PipelineContext:
    """Pipeline 上下文：在各个阶段之间传递数据
    
    Attributes:
        frame: 原始摄像头帧 (numpy array)
        perception_output: 感知层输出结果 (PerceptionOutput)
        command: 处理器输出的命令 (Command)
        state: 当前控制状态 (ControlState)
        timestamp: 当前时间戳 (秒)
        metrics: 各阶段性能指标字典 {stage_name_ms: elapsed_time}
    """
    frame: Any = None
    perception_output: Any = None
    command: Any = None
    state: Any = None
    timestamp: float = 0.0
    metrics: dict = field(default_factory=dict)


class PipelineStage(ABC):
    """Pipeline 阶段抽象基类
    
    所有 Pipeline 阶段必须继承此类并实现 process() 方法。
    
    设计约束：
    - process() 应该是纯函数式的（无副作用或副作用明确）
    - 必须返回更新后的 PipelineContext
    - 错误应该抛出异常（由编排器统一处理）
    """
    
    @abstractmethod
    def name(self) -> str:
        """返回阶段名称（用于日志和性能监控）
        
        Returns:
            阶段标识字符串（如 "Perception", "Processing", "Controller"）
        """
        pass
    
    @abstractmethod
    def process(self, context: PipelineContext) -> PipelineContext:
        """处理逻辑（核心方法）
        
        Args:
            context: 输入的 PipelineContext（包含前一阶段的输出）
            
        Returns:
            更新后的 PipelineContext（添加本阶段的输出数据）
        """
        pass
    
    def on_error(self, error: Exception, context: PipelineContext) -> None:
        """错误处理钩子（可被子类重写以实现自定义错误处理）
        
        Args:
            error: 捕获到的异常对象
            context: 发生错误时的上下文（可用于日志记录）
        """
        logging.error(f"[{self.name()}] Error: {error}")


class PipelineOrchestrator:
    """Pipeline 编排器：协调所有阶段的顺序执行
    
    核心职责（仅编排，不含业务逻辑）：
    - 按注册顺序依次调用各阶段的 process() 方法
    - 自动记录每个阶段的执行耗时到 context.metrics
    - 统一异常处理（fail-fast 语义）
    - 提供清晰的执行日志
    
    Usage:
        >>> orchestrator = PipelineOrchestrator()
        >>> orchestrator.add_stage(PerceptionStage(perception))
        >>> orchestrator.add_stage(ProcessingStage(processor))
        >>> orchestrator.add_stage(ControllerStage(controller))
        >>> 
        >>> context = PipelineContext(frame=raw_frame)
        >>> result_context = orchestrator.execute(context)
    """
    
    def __init__(self):
        """初始化编排器"""
        self.stages: list[PipelineStage] = []
        self.logger = logging.getLogger("Pipeline")
        self.logger.info("Pipeline Orchestrator initialized")
    
    def add_stage(self, stage: PipelineStage) -> None:
        """添加阶段到流水线末尾
        
        Args:
            stage: 实现了 PipelineStage 接口的阶段实例
        """
        self.stages.append(stage)
        self.logger.debug(f"Stage added: {stage.name()}")
    
    def execute(self, initial_context: PipelineContext) -> PipelineContext:
        """按顺序执行所有阶段
        
        执行流程：
        1. 从初始上下文开始
        2. 依次调用每个 stage.process(context)
        3. 记录每个阶段的执行耗时
        4. 如果某阶段抛出异常，触发 on_error 并重新抛出
        
        Args:
            initial_context: 包含初始数据的上下文（至少包含 frame）
            
        Returns:
            经过所有阶段处理后的最终上下文
            
        Raises:
            Exception: 任何阶段抛出的异常（经 on_error 处理后重新抛出）
        """
        context = initial_context
        
        for stage in self.stages:
            start_time = time.perf_counter()
            
            try:
                context = stage.process(context)
                
            except Exception as e:
                stage.on_error(e, context)
                raise
            
            finally:
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                metric_key = f"{stage.name()}_ms"
                context.metrics[metric_key] = round(elapsed_ms, 2)
                self.logger.debug(f"[{stage.name()}] {elapsed_ms:.2f}ms")
        
        return context
    
    def get_stage_names(self) -> list[str]:
        """获取所有已注册阶段的名称列表（用于调试和文档）
        
        Returns:
            阶段名称列表（按执行顺序）
        """
        return [stage.name() for stage in self.stages]
