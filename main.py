"""
AuraControl 主程序

协调感知层、处理层、控制层，渲染调试界面
"""
import cv2
import numpy as np
import time
import sys
from pathlib import Path

# 添加 src 到路径
sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.perception import Perception
from src.processor import Processor, ControlState
from src.controller import Controller


def render_debug_overlay(frame: np.ndarray, perception_output, command,
                         state: ControlState, clutch_button: bool,
                         show_ui_button: bool = True) -> np.ndarray:
    """渲染调试界面

    Args:
        frame: BGR 摄像头帧
        perception_output: 感知层输出
        command: 处理器命令
        state: 当前状态
        clutch_button: 离合器按钮状态
        show_ui_button: 是否显示 UI 按钮

    Returns:
        渲染后的帧
    """
    h, w, _ = frame.shape

    # 1. 绘制眼睛中心热点
    if perception_output.eyes_center:
        ex, ey = int(perception_output.eyes_center[0] * w), int(perception_output.eyes_center[1] * h)
        cv2.circle(frame, (ex, ey), 8, (0, 255, 0), -1)  # 绿色圆点

        # 绘制左右眼
        if perception_output.left_eye_center:
            lex, ley = int(perception_output.left_eye_center[0] * w), int(perception_output.left_eye_center[1] * h)
            cv2.circle(frame, (lex, ley), 5, (0, 255, 255), -1)  # 青色

        if perception_output.right_eye_center:
            rex, rey = int(perception_output.right_eye_center[0] * w), int(perception_output.right_eye_center[1] * h)
            cv2.circle(frame, (rex, rey), 5, (0, 255, 255), -1)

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

    # 5. 绘制鼠标位置（如果有命令）
    if command:
        cv2.putText(frame, f"Mouse: ({command.x}, {command.y})", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # 6. 绘制 UI 离合器按钮（右下角）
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

    # 7. 绘制控制说明（左下角）
    cv2.putText(frame, "Space: Clutch", (10, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(frame, "B: Toggle Button", (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    return frame


def main():
    """主函数"""
    print("=== AuraControl - AI 体感交互服务 ===")
    print("初始化中...")

    # 加载配置
    config = Config()

    # 初始化模块
    perception = Perception(config)
    processor = Processor(config)
    controller = Controller()

    # 初始化摄像头
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("错误：无法打开摄像头")
        return

    # 设置摄像头分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # 校准：自动检测面部
    print("正在检测面部... 请保持正对摄像头")
    time.sleep(2)  # 给摄像头预热时间

    # 离合器按钮状态
    clutch_button = False
    show_ui_button = True  # 是否显示 UI 按钮

    print("启动成功！")
    print("控制说明:")
    print("  - 头部移动：控制鼠标")
    print("  - 捏合（食指 + 拇指）：点击")
    print("  - 张开手掌：暂停控制")
    print("  - 空格键：切换离合器")
    print("  - Q 键：退出")
    print("=" * 40)

    # 主循环
    while True:
        success, frame = cap.read()
        if not success:
            print("错误：无法读取摄像头画面")
            break

        # 镜像翻转（更自然的用户体验）
        frame = cv2.flip(frame, 1)

        # 获取帧尺寸
        h, w, _ = frame.shape

        # 1. 感知层：获取关键点
        perception_output = perception.process_frame(frame)

        # 2. 处理层：计算鼠标命令
        command = processor.process(perception_output, clutch_button)

        # 3. 控制层：执行命令
        if command:
            controller.execute(command, processor.state_machine.current_state)

        # 4. 渲染调试界面
        frame = render_debug_overlay(
            frame,
            perception_output,
            command,
            processor.state_machine.current_state,
            clutch_button,
            show_ui_button
        )

        # 5. 显示画面
        cv2.imshow('AuraControl', frame)

        # 6. 处理键盘输入
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            clutch_button = not clutch_button
        elif key == ord('b'):
            show_ui_button = not show_ui_button

    # 清理资源
    cap.release()
    cv2.destroyAllWindows()
    print("程序已退出")


if __name__ == "__main__":
    main()
