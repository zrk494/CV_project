"""
AuraControl 主程序

协调感知层、处理层、控制层，渲染调试界面
"""
import cv2
import numpy as np
import time
import sys
import argparse
import logging
from pathlib import Path

from pynput import keyboard

sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.perception import Perception
from src.processor import Processor, ControlState
from src.controller import Controller

from src.pipeline_base import PipelineOrchestrator, PipelineContext
from src.perception_stage import PerceptionStage
from src.processing_stage import ProcessingStage
from src.controller_stage import ControllerStage


def setup_logging(verbose: bool = False):
    """配置日志系统"""
    level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        level=level,
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return logging.getLogger("AuraControl")


def render_debug_overlay(frame: np.ndarray, perception_output, command,
                         state: ControlState, clutch_button: bool,
                         gesture_enabled: bool = True,
                         show_ui_button: bool = True) -> np.ndarray:
    """渲染调试界面

    Args:
        frame: BGR 摄像头帧
        perception_output: 感知层输出
        command: 处理器命令
        state: 当前状态
        clutch_button: 离合器按钮状态
        gesture_enabled: 手势识别是否启用
        show_ui_button: 是否显示 UI 按钮

    Returns:
        渲染后的帧
    """
    h, w, _ = frame.shape

    # 1. 绘制眼睛中心热点
    if perception_output.eyes_center:
        ex, ey = int(perception_output.eyes_center[0] * w), int(perception_output.eyes_center[1] * h)
        cv2.circle(frame, (ex, ey), 6, (255, 255, 0), -1)  # 黄色：旧方法

        if perception_output.left_eye_center:
            lex, ley = int(perception_output.left_eye_center[0] * w), int(perception_output.left_eye_center[1] * h)
            cv2.circle(frame, (lex, ley), 4, (255, 255, 0), -1)

        if perception_output.right_eye_center:
            rex, rey = int(perception_output.right_eye_center[0] * w), int(perception_output.right_eye_center[1] * h)
            cv2.circle(frame, (rex, rey), 4, (255, 255, 0), -1)

    # 1.5 绘制新的追踪点（facial-keypoint-tracking）
    if perception_output.tracking_point:
        tx, ty = int(perception_output.tracking_point[0] * w), int(perception_output.tracking_point[1] * h)
        cv2.circle(frame, (tx, ty), 10, (0, 255, 0), -1)  # 绿色：新追踪点
        cv2.circle(frame, (tx, ty), 12, (0, 255, 0), 2)   # 外圈
        cv2.putText(frame, "TRACK", (tx + 15, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # 2. 绘制状态文本
    state_colors = {
        ControlState.IDLE: (100, 100, 100),
        ControlState.ACTIVE: (0, 255, 0),
        ControlState.CLUTCH: (0, 0, 255),
        ControlState.CLICK: (255, 255, 0)
    }
    state_color = state_colors.get(state, (255, 255, 255))

    cv2.putText(frame, f"State: {state.value}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, state_color, 2)

    # 3. 绘制 FPS
    cv2.putText(frame, f"FPS: {perception_output.fps:.1f}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    # 4. 绘制离合器状态
    clutch_color = (0, 0, 255) if clutch_button else (0, 255, 0)
    clutch_text = "CLUTCH ON" if clutch_button else "CLUTCH OFF"
    cv2.putText(frame, clutch_text, (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 1, clutch_color, 2)

    # 5. 绘制手势识别状态
    gesture_color = (0, 255, 0) if gesture_enabled else (128, 128, 128)
    gesture_text = f"Gesture: {'ON' if gesture_enabled else 'OFF'}"
    cv2.putText(frame, gesture_text, (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, gesture_color, 2)

    # 5.5 绘制手势识别置信度条
    if perception_output and hasattr(perception_output, 'gesture_confidence') and perception_output.gesture_confidence is not None:
        confidence = perception_output.gesture_confidence
        bar_width = 200
        bar_height = 20
        bar_x, bar_y = 10, h - 160

        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (60, 60, 60), -1)

        fill_width = int(confidence * bar_width)
        if confidence > 0.8:
            conf_color = (0, 255, 0)
        elif confidence > 0.6:
            conf_color = (0, 255, 255)
        else:
            conf_color = (0, 0, 255)

        if fill_width > 0:
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_width, bar_y + bar_height), conf_color, -1)

        cv2.putText(frame, f"Conf: {confidence:.1%}", (bar_x, bar_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # 6. 绘制鼠标位置（如果有命令）
    if command:
        if command.dx is not None and command.dy is not None:
            cv2.putText(frame, f"Mouse d: ({command.dx:+d}, {command.dy:+d})", (10, 190),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        elif command.x is not None and command.y is not None:
            cv2.putText(frame, f"Mouse: ({command.x}, {command.y})", (10, 190),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # 7. 绘制 UI 离合器按钮（右下角）
    if show_ui_button:
        button_w, button_h = 120, 50
        button_x, button_y = w - button_w - 20, h - button_h - 20
        button_color = (0, 0, 255) if clutch_button else (0, 255, 0)

        cv2.rectangle(frame, (button_x, button_y),
                     (button_x + button_w, button_y + button_h),
                     button_color, -1)
        cv2.rectangle(frame, (button_x, button_y),
                     (button_x + button_w, button_y + button_h),
                     (255, 255, 255), 2)

        cv2.putText(frame, "CLUTCH", (button_x + 25, button_y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # 8. 绘制控制说明（左下角）
    cv2.putText(frame, "Space: Clutch | G: Gesture | Q: Quit", (10, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(frame, "B: Toggle Button | R: Reload Config", (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    return frame


class AuraControlApp:
    """AuraControl 应用主类：管理生命周期和主循环"""

    def __init__(self, verbose: bool = False):
        self.logger = setup_logging(verbose)
        self.verbose = verbose
        
        self.cap = None
        self.perception = None
        self.processor = None
        self.controller = None

        self.pipeline: Optional[PipelineOrchestrator] = None
        self.processing_stage: Optional[ProcessingStage] = None
        
        self.clutch_button = False
        self.gesture_enabled = True
        self.show_ui_button = True
        self.is_running = True
        
        self.keyboard_listener = None
        
        self.error_count = 0
        self.max_consecutive_errors = 10
    
    def initialize(self) -> bool:
        """初始化所有组件"""
        try:
            self.logger.info("加载配置...")
            self.config = Config()
            
            self.logger.info("初始化感知层...")
            self.perception = Perception(self.config)
            
            self.logger.info("初始化处理层...")
            self.processor = Processor(self.config)
            
            self.logger.info("初始化控制层...")
            self.controller = Controller()
            
            self.logger.info("初始化摄像头...")
            self.cap = cv2.VideoCapture(0)
            
            if not self.cap.isOpened():
                self.logger.error("无法打开摄像头")
                return False
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            
            if not self._warmup_camera():
                self.logger.error("摄像头预热失败")
                return False

            self._build_pipeline()

            self._start_keyboard_listener()

            return True
            
        except Exception as e:
            self.logger.critical(f"初始化失败: {e}")
            return False
    
    def _warmup_camera(self) -> bool:
        """动态摄像头预热验证"""
        self.logger.info("摄像头预热中... 请保持正对摄像头")
        
        max_attempts = 60  # 最多等待 2 秒 (60帧 @ 30fps)
        valid_frames = 0
        required_valid_frames = 15  # 需要连续 15 帧有效
        
        start_time = time.time()
        
        for attempt in range(max_attempts):
            success, frame = self.cap.read()

            if success and frame is not None and frame.size > 0:
                valid_frames += 1
                if valid_frames >= required_valid_frames:
                    elapsed = time.time() - start_time
                    self.logger.info(f"摄像头预热完成 ({elapsed:.1f}s)")
                    return True
            else:
                valid_frames = 0

            time.sleep(0.03)

        elapsed = time.time() - start_time
        self.logger.warning(f"预热超时 ({elapsed:.1f}s)，仅获得 {valid_frames}/{required_valid_frames} 有效帧")
        return valid_frames > 0  # 部分成功也继续

    def _build_pipeline(self) -> None:
        """构建 Pipeline 流水线（编排所有处理阶段）"""
        self.logger.info("构建 Pipeline 流水线...")

        self.pipeline = PipelineOrchestrator()

        perception_stage = PerceptionStage(self.perception)
        self.processing_stage = ProcessingStage(self.processor)
        controller_stage = ControllerStage(self.controller)

        self.pipeline.add_stage(perception_stage)
        self.pipeline.add_stage(self.processing_stage)
        self.pipeline.add_stage(controller_stage)

        stage_names = self.pipeline.get_stage_names()
        self.logger.info(f"Pipeline 初始化完成: {' → '.join(stage_names)}")
    
    def _run_calibration(self) -> bool:
        """运行初始校准流程
        
        Returns:
            校准成功返回 True，用户取消或失败返回 False
        """
        self.logger.info("=" * 50)
        self.logger.info("初始校准")
        self.logger.info("请保持正对摄像头，面部位于画面中央")
        self.logger.info("按 SPACE 键完成校准，Q 键退出...")
        self.logger.info("=" * 50)
        
        calibration_samples = []
        required_samples = 30
        
        cv2.namedWindow('AuraControl', cv2.WINDOW_NORMAL)

        while self.is_running:
            success, frame = self.cap.read()
            if not success:
                time.sleep(0.03)
                continue

            frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]

            cv2.putText(frame, "=== CALIBRATION ===", (w//2 - 150, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
            cv2.putText(frame, "Face the camera directly", (w//2 - 130, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
            cv2.putText(frame, f"Samples: {len(calibration_samples)}/{required_samples}",
                       (w//2 - 80, h - 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 1)
            cv2.putText(frame, "SPACE: Confirm | Q: Quit", (w//2 - 120, h - 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            perception_output = self.perception.process_frame(frame)

            if perception_output.eyes_center and len(calibration_samples) < required_samples:
                calibration_samples.append(perception_output.eyes_center)

                ex, ey = int(perception_output.eyes_center[0] * w), int(perception_output.eyes_center[1] * h)
                cv2.circle(frame, (ex, ey), 10, (0, 255, 0), -1)
                cv2.circle(frame, (ex, ey), 15, (0, 255, 0), 2)

            cv2.imshow('AuraControl', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                break
            elif key == ord('q'):
                self.is_running = False
                return False
        
        if not self.is_running:
            return False
        
        if calibration_samples:
            avg_x = float(np.mean([s[0] for s in calibration_samples]))
            avg_y = float(np.mean([s[1] for s in calibration_samples]))
            self.processor.calibrate((avg_x, avg_y))
            self.logger.info(f"校准成功: 基准点=({avg_x:.4f}, {avg_y:.4f}), "
                           f"采样数={len(calibration_samples)}")
            return True
        
        self.logger.error("校准失败：未检测到面部")
        return False
    
    def _start_keyboard_listener(self) -> None:
        """启动全局键盘监听器（后台生效）"""
        
        def on_press(key):
            try:
                if key == keyboard.Key.space:
                    self.clutch_button = not self.clutch_button
                    self.logger.debug(f"离合器(全局): {'ON' if self.clutch_button else 'OFF'}")
                    
                elif hasattr(key, 'char') and key.char:
                    if key.char == 'g':
                        self.gesture_enabled = not self.gesture_enabled
                        if self.perception:
                            self.perception.set_gesture_enabled(self.gesture_enabled)
                        self.logger.info(f"手势识别(全局): {'启用' if self.gesture_enabled else '禁用'}")
                    elif key.char == 'b':
                        self.show_ui_button = not self.show_ui_button
                    elif key.char == 'r':
                        self._reload_config()
                    elif key.char == 'q':
                        self.is_running = False
            except AttributeError:
                pass
        
        self.keyboard_listener = keyboard.Listener(on_press=on_press)
        self.keyboard_listener.start()
        self.logger.info("全局键盘监听已启动 (Space/G/B/R/Q)")
    
    def run(self):
        """主循环"""
        self.logger.info("=" * 50)
        self.logger.info("启动成功！")
        
        # 运行初始校准
        if not self._run_calibration():
            self.logger.warning("校准未完成，程序退出")
            return
        
        self.logger.info("控制说明:")
        self.logger.info("  - 头部移动：控制鼠标")
        self.logger.info("  - 捏合（食指 + 拇指）：点击")
        self.logger.info("  - 张开手掌：暂停控制")
        self.logger.info("  - 空格键：切换离合器")
        self.logger.info("  - G 键：切换手势识别")
        self.logger.info("  - R 键：重新加载配置")
        self.logger.info("  - B 键：显示/隐藏 UI 按钮")
        self.logger.info("  - Q 键：退出")
        self.logger.info("=" * 50)

        try:
            while self.is_running:
                try:
                    self._tick()
                    self.error_count = 0
                    
                except KeyboardInterrupt:
                    self.logger.info("用户中断 (Ctrl+C)")
                    break
                    
                except cv2.error as e:
                    self.error_count += 1
                    self.logger.warning(f"OpenCV 错误 ({self.error_count}/{self.max_consecutive_errors}): {e}")
                    
                    if self.error_count >= self.max_consecutive_errors:
                        self.logger.error("连续 OpenCV 错误过多，终止程序")
                        raise
                    
                    time.sleep(0.1)
                    
                except Exception as e:
                    self.error_count += 1
                    self.logger.error(f"运行时错误 ({self.error_count}/{self.max_consecutive_errors}): {e}", exc_info=self.verbose)
                    
                    if self.error_count >= self.max_consecutive_errors:
                        self.logger.critical("连续错误过多，终止程序")
                        raise
                    
                    time.sleep(0.1)
                    
        finally:
            self.cleanup()
    
    def _tick(self):
        """单帧处理（Pipeline 编排模式）

        Pipeline 编排器按顺序执行：
        1. PerceptionStage: 帧采集 + 双模型推理
        2. ProcessingStage: 坐标映射 + 滤波 + 状态机
        3. ControllerStage: 鼠标控制执行

        渲染和输入处理保持在 Pipeline 外部（UI 层）
        """
        success, frame = self.cap.read()
        if not success:
            raise RuntimeError("无法读取摄像头画面")

        frame = cv2.flip(frame, 1)

        self.perception.set_gesture_enabled(self.gesture_enabled)
        self.processing_stage.set_clutch_button(self.clutch_button)

        context = PipelineContext(frame=frame)
        context = self.pipeline.execute(context)
        self.error_count = 0

        frame = render_debug_overlay(
            frame,
            context.perception_output,
            context.command,
            context.state,
            self.clutch_button,
            self.gesture_enabled,
            self.show_ui_button
        )

        cv2.imshow('AuraControl', frame)

        if cv2.getWindowProperty('AuraControl', 0) < 0:
            self.logger.info("窗口被关闭")
            self.is_running = False
            return

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            self.is_running = False
        # 注意：Space/G/B/R 由 pynput 全局监听器处理（已在 initialize() 启动）
    
    def _reload_config(self):
        """热重载配置"""
        try:
            self.config.reload()
            self.logger.info("配置已重载")
        except Exception as e:
            self.logger.error(f"配置重载失败: {e}")
    
    def cleanup(self):
        """清理资源"""
        self.logger.info("正在清理资源...")
        
        if self.keyboard_listener is not None:
            self.keyboard_listener.stop()
            self.logger.debug("全局键盘监听已停止")
        
        if self.cap is not None:
            self.cap.release()
            self.logger.debug("摄像头已释放")
        
        cv2.destroyAllWindows()
        self.logger.debug("OpenCV 窗口已关闭")
        
        self.logger.info("程序已退出")


def main():
    """入口函数"""
    parser = argparse.ArgumentParser(description='AuraControl - AI 体感交互服务')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='启用详细调试输出')
    args = parser.parse_args()
    
    app = AuraControlApp(verbose=args.verbose)
    
    if app.initialize():
        app.run()
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
