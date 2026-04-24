"""
控制层 Pipeline Stage

职责：
- 封装 Controller 模块的 OS 级别操作
- 执行鼠标移动或点击命令
- 确保安全边界检查（FAILSAFE）

设计约束（Pipeline Stage 接口）：
- 仅调用 controller.execute()，不包含其他业务逻辑
- 根据 context.state 决定是否执行命令
- 不修改 context（控制层是最终输出端）
"""
import logging

from .pipeline_base import PipelineStage, PipelineContext
from .controller import Controller


class ControllerStage(PipelineStage):
    """控制层阶段：执行 OS 级别的鼠标操作
    
    该阶段是 Pipeline 的最后一个数据处理阶段，接收处理器输出的命令，
    通过 pyautogui/pynput 库执行实际的鼠标移动或点击操作。
    
    安全机制：
    - 自动忽略 CLUTCH 和 IDLE 状态的命令
    - FAILSAFE 防止鼠标到达屏幕角落
    - 边界检查防止越界
    
    Usage:
        >>> controller = Controller()
        >>> stage = ControllerStage(controller)
        >>> 
        >>> context = PipelineContext(
        ...     command=Command(dx=10, dy=-5),
        ...     state=ControlState.ACTIVE
        ... )
        >>> result = stage.process(context)  # 执行 mouse.moveRel(10, -5)
    """
    
    def __init__(self, controller: Controller):
        """初始化控制层阶段
        
        Args:
            controller: 已初始化的 Controller 实例（含 MouseController）
        """
        self.controller = controller
        self.logger = logging.getLogger("Pipeline.Controller")
    
    def name(self) -> str:
        return "Controller"
    
    def process(self, context: PipelineContext) -> PipelineContext:
        """执行控制命令（控制层逻辑）
        
        Args:
            context: 包含 command 和 state 的上下文
            
        Returns:
            原始上下文（控制层不产生新数据，仅执行副作用）
        """
        command = context.command
        state = context.state
        
        if command is not None:
            self.controller.execute(command, state)
        
        return context
