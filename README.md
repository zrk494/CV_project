# AuraControl

跨平台 AI 体感交互服务 - 通过头部移动和手势控制鼠标

## 功能特性

- **头部追踪**：眼睛中心追踪，非线性鼠标加速
- **手势识别**：捏合点击，张开手掌暂停
- **离合器机制**：UI 按钮 + 手势双重控制
- **性能优化**：双模型并发，自适应跳帧

## 安装

```bash
pip install -r requirements.txt
```

## 模型下载

需要下载两个 MediaPipe 模型到 `models/` 目录：

1. **FaceLandmarker**: [下载链接](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)
2. **GestureRecognizer**: [下载链接](https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task)

```bash
mkdir models
# 下载后放入 models/ 目录
```

## 运行

```bash
python main.py
```

## 控制说明

| 操作 | 效果 |
|------|------|
| 头部移动 | 鼠标移动 |
| 捏合（食指 + 拇指） | 左键点击 |
| 张开手掌 | 暂停控制 |
| 空格键 | 切换离合器 |
| B 键 | 显示/隐藏 UI 按钮 |
| Q 键 | 退出 |

## 配置

编辑 `config.json` 调整参数：

- `mouse_acceleration.base_gain`: 基础灵敏度
- `dead_zone`: 死区阈值
- `click_threshold`: 点击触发距离

## 架构

```
perception.py → processor.py → controller.py
     ↓              ↓              ↓
  双模型推理    坐标映射 + 加速    pyautogui
```

## 开发

运行测试：
```bash
pytest tests/ -v
```

## 许可证

MIT License
