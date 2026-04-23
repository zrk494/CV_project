"""
感知层：摄像头采集 + 双模型推理

职责：
- 加载 FaceLandmarker（人脸关键点）
- 加载 GestureRecognizer（手势识别）
- 输出关键点坐标（归一化 [0.0, 1.0]）

约束：
- 不得知道屏幕分辨率
- 不得知道鼠标控制
"""
import cv2
import numpy as np
import mediapipe as mp
from mediapipe import tasks
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from dataclasses import dataclass
from typing import Optional
from pathlib import Path

from .config import Config


@dataclass
class PerceptionOutput:
    """感知层输出数据结构"""
    # 人脸关键点
    left_eye_center: Optional[tuple[float, float]] = None
    right_eye_center: Optional[tuple[float, float]] = None
    eyes_center: Optional[tuple[float, float]] = None
    nose_tip: Optional[tuple[float, float]] = None

    # 手势关键点
    hand_landmarks: Optional[list[tuple[float, float, float]]] = None
    gestures: Optional[list[str]] = None

    # 性能指标
    fps: float = 0.0


class Perception:
    """感知层：双模型并发"""

    def __init__(self, config: Config = None):
        """初始化感知层

        Args:
            config: 配置对象，默认使用默认配置
        """
        self.config = config or Config()
        self.frame_count = 0
        self.fps_counter = 0
        self.last_fps_time = cv2.getTickCount()

        # 加载模型
        self.face_landmarker = self._load_face_landmarker()
        self.gesture_recognizer = self._load_gesture_recognizer()

    def _load_face_landmarker(self) -> vision.FaceLandmarker:
        """加载人脸关键点检测模型

        Returns:
            初始化好的 FaceLandmarker 实例
        """
        model_path = Path(self.config.get('perception', 'face_model_path'))

        if not model_path.exists():
            raise FileNotFoundError(
                f"Face landmarker model not found: {model_path}"
            )

        base_options = python.BaseOptions(
            model_asset_path=str(model_path),
            delegate=python.BaseOptions.Delegate.CPU
        )

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1
        )

        return vision.FaceLandmarker.create_from_options(options)

    def _load_gesture_recognizer(self) -> vision.GestureRecognizer:
        """加载手势识别模型

        Returns:
            初始化好的 GestureRecognizer 实例
        """
        model_path = Path(self.config.get('perception', 'gesture_model_path'))

        if not model_path.exists():
            raise FileNotFoundError(
                f"Gesture recognizer model not found: {model_path}"
            )

        base_options = python.BaseOptions(
            model_asset_path=str(model_path),
            delegate=python.BaseOptions.Delegate.CPU
        )

        options = vision.GestureRecognizerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1
        )

        return vision.GestureRecognizer.create_from_options(options)

    def process_frame(self, frame: np.ndarray) -> PerceptionOutput:
        """处理单帧图像

        Args:
            frame: BGR 格式的摄像头帧

        Returns:
            PerceptionOutput 包含关键点和性能数据
        """
        self.frame_count += 1
        self._update_fps()

        # 转换为 RGB（MediaPipe 需要）
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # 人脸检测：每帧执行
        face_result = self.face_landmarker.detect(mp_image)

        # 手势检测：跳帧优化
        gesture_result = None
        skip_frames = self.config.get('perception', 'skip_frames', default=2)
        if self.frame_count % skip_frames == 0:
            timestamp_ms = int(
                (cv2.getTickCount() - self.last_fps_time)
                / cv2.getTickFrequency() * 1000
            )
            gesture_result = self.gesture_recognizer.recognize_for_video(
                mp_image, timestamp_ms
            )

        # 提取关键点
        output = self._extract_landmarks(face_result, gesture_result)
        output.fps = self.fps_counter

        # Performance warning: check FPS at the end (every 60 frames)
        if self.fps_counter < 20 and self.frame_count % 60 == 0:
            print(f"警告：FPS 过低 ({self.fps_counter:.1f})，考虑降低分辨率")

        return output

    def _extract_landmarks(
        self, face_result, gesture_result
    ) -> PerceptionOutput:
        """从模型结果中提取关键点

        Args:
            face_result: FaceLandmarker 检测结果
            gesture_result: GestureRecognizer 检测结果

        Returns:
            PerceptionOutput 包含提取的关键点
        """
        output = PerceptionOutput()

        # 提取人脸关键点
        if face_result.face_landmarks and len(face_result.face_landmarks) > 0:
            landmarks = face_result.face_landmarks[0]

            # 左眼中心（点 468-471 平均）
            left_eye_x = np.mean([landmarks[i].x for i in range(468, 472)])
            left_eye_y = np.mean([landmarks[i].y for i in range(468, 472)])
            output.left_eye_center = (float(left_eye_x), float(left_eye_y))

            # 右眼中心（点 472-475 平均）
            right_eye_x = np.mean([landmarks[i].x for i in range(472, 476)])
            right_eye_y = np.mean([landmarks[i].y for i in range(472, 476)])
            output.right_eye_center = (
                float(right_eye_x), float(right_eye_y)
            )

            # 双眼中心（用于鼠标控制）
            output.eyes_center = (
                (left_eye_x + right_eye_x) / 2,
                (left_eye_y + right_eye_y) / 2
            )

            # 鼻尖（点 1，用于深度估计）
            output.nose_tip = (landmarks[1].x, landmarks[1].y)

        # 提取手势关键点
        if gesture_result and gesture_result.hand_landmarks:
            output.hand_landmarks = [
                (lm.x, lm.y, lm.z)
                for lm in gesture_result.hand_landmarks[0]
            ]

            if gesture_result.gestures:
                output.gestures = [
                    g[0].category_name
                    for g in gesture_result.gestures
                ]

        return output

    def _update_fps(self) -> None:
        """更新 FPS 计数器"""
        current_time = cv2.getTickCount()
        elapsed = (current_time - self.last_fps_time) / cv2.getTickFrequency()

        if elapsed >= 1.0:
            self.fps_counter = self.frame_count - (
                self.frame_count % int(elapsed * 30)
            )
            self.last_fps_time = current_time

    def calibrate(self) -> Optional[tuple[float, float]]:
        """校准：自动检测初始面部位置

        Returns:
            初始眼睛中心位置，检测失败返回 None
        """
        print("正在检测面部... 请保持正对摄像头（3 秒）")
        # 简化实现：返回 None，由 processor 处理
        return None
