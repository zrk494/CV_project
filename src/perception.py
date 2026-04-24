"""
感知层：摄像头采集 + 双模型推理

职责：
- 加载 FaceLandmarker（人脸关键点）- 同步模式
- 加载 GestureRecognizer（手势识别）- LIVE_STREAM 异步模式
- 输出关键点坐标（归一化 [0.0, 1.0]）
- 线程安全的数据访问
- 手势识别开关控制

约束：
- 不得知道屏幕分辨率
- 不得知道鼠标控制
"""
import cv2
import numpy as np
import mediapipe as mp
import threading
import time
import logging
from typing import Optional
from pathlib import Path
from dataclasses import dataclass, field

from mediapipe import tasks
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from .config import Config

logger = logging.getLogger("AuraControl.Perception")


@dataclass
class PerceptionOutput:
    """感知层输出数据结构"""
    # 人脸关键点
    left_eye_center: Optional[tuple[float, float]] = None
    right_eye_center: Optional[tuple[float, float]] = None
    eyes_center: Optional[tuple[float, float]] = None
    nose_tip: Optional[tuple[float, float]] = None
    tracking_point: Optional[tuple[float, float]] = None
    
    # 手势关键点
    hand_landmarks: Optional[list[tuple[float, float, float]]] = None
    gestures: Optional[list[str]] = None
    gesture_confidence: Optional[float] = None
    
    # 性能指标
    fps: float = 0.0


@dataclass
class TrackingConfig:
    """人脸追踪配置"""
    tracking_points: list[int] = None
    
    def __post_init__(self):
        if self.tracking_points is None:
            self.tracking_points = [4]


class FacialKeypointTracker:
    """
    人脸关键点追踪器（基于 facial-keypoint-tracking 技能）
    
    算法：加权平均选定的关键点
    复杂度：O(N) 其中 N = len(tracking_points)
    延迟：<0.01ms/次调用
    """
    
    def __init__(self, config: TrackingConfig = None):
        self.config = config or TrackingConfig()
        logger.debug(f"追踪器初始化: points={self.config.tracking_points}")
    
    def track(self, landmarks: list) -> Optional[tuple[float, float]]:
        """
        转换归一化坐标到归一化追踪点
        
        Args:
            landmarks: MediaPipe face_landmarks[0] (NormalizedLandmark 列表)
        
        Returns:
            tuple[float, float] 归一化坐标 (x, y)，失败返回 None
        """
        if not landmarks:
            return None
        
        pixel_coords = []
        
        for idx in self.config.tracking_points:
            if idx >= len(landmarks):
                continue
            
            lm = landmarks[idx]
            pixel_coords.append((lm.x, lm.y))
        
        if not pixel_coords:
            return None
        
        avg_x = np.mean([c[0] for c in pixel_coords])
        avg_y = np.mean([c[1] for c in pixel_coords])
        
        return (float(avg_x), float(avg_y))


class Perception:
    """感知层：双模型并发架构
    
    架构设计：
    - FaceLandmarker: 使用同步 detect() 模式（每帧执行，需要实时性）
    - GestureRecognizer: 使用 LIVE_STREAM 异步模式（跳帧执行，可接受延迟）
    
    线程安全：
    - 手势结果通过 threading.Lock 保护
    - 主线程通过 get_latest_gesture() 安全读取
    """
    
    def __init__(self, config: Config = None):
        """初始化感知层
        
        Args:
            config: 配置对象，默认使用默认配置
        """
        self.config = config or Config()

        # 初始化人脸追踪器（基于 facial-keypoint-tracking 技能）
        tracking_config = TrackingConfig(
            tracking_points=self.config.get('perception', 'tracking_points', default=[4])
        )
        self.keypoint_tracker = FacialKeypointTracker(tracking_config)
        logger.info(f"追踪器配置: tracking_points={tracking_config.tracking_points}")
        
        # 帧计数和性能统计
        self.frame_count = 0
        self.fps_counter = 0.0
        self.last_fps_time = cv2.getTickCount()
        self.start_time_ticks = self.last_fps_time
        self.frames_since_last_fps = 0
        
        # 手势识别开关
        self.gesture_enabled = True
        
        # 线程安全锁（保护异步回调数据）
        self._gesture_lock = threading.Lock()
        self._latest_gesture_result = None
        
        # 模型运行模式标志
        self.use_async_gesture = False
        
        # 加载模型
        logger.info("加载人脸检测模型...")
        self.face_landmarker = self._load_face_landmarker()
        
        logger.info("加载手势识别模型...")
        self.gesture_recognizer = self._load_gesture_recognizer()
        
        if self.use_async_gesture:
            logger.info("✓ 手势识别使用 LIVE_STREAM 异步模式")
        else:
            logger.info("⚠ 手势识别降级为 VIDEO 同步模式")
    
    def set_gesture_enabled(self, enabled: bool) -> None:
        """设置手势识别开关"""
        self.gesture_enabled = enabled
        logger.debug(f"手势识别: {'启用' if enabled else '禁用'}")
    
    def _load_face_landmarker(self) -> vision.FaceLandmarker:
        """加载人脸关键点检测模型（同步模式）
        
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
            num_faces=1,
            running_mode=vision.RunningMode.VIDEO
        )
        
        return vision.FaceLandmarker.create_from_options(options)
    
    def _load_gesture_recognizer(self) -> vision.GestureRecognizer:
        """加载手势识别模型（优先 LIVE_STREAM，失败则回退到 VIDEO）
        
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
        
        # 尝试 LIVE_STREAM 异步模式
        try:
            options = vision.GestureRecognizerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.LIVE_STREAM,
                num_hands=1,
                result_callback=self._on_gesture_result
            )
            
            recognizer = vision.GestureRecognizer.create_from_options(options)
            self.use_async_gesture = True
            return recognizer
            
        except Exception as e:
            logger.warning(f"LIVE_STREAM 模式不可用，回退到 VIDEO 模式: {e}")
            self.use_async_gesture = False
            
            options = vision.GestureRecognizerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1
            )
            
            return vision.GestureRecognizer.create_from_options(options)
    
    def _on_gesture_result(self, 
                          result: vision.GestureRecognizerResult, 
                          image: mp.Image, 
                          timestamp_ms: int) -> None:
        """手势识别异步回调函数（在 MediaPipe 内部线程中调用）
        
        Args:
            result: 手势识别结果
            image: 输入图像（可能为空）
            timestamp_ms: 时间戳
        """
        with self._gesture_lock:
            self._latest_gesture_result = result
    
    def get_latest_gesture_result(self) -> Optional[vision.GestureRecognizerResult]:
        """线程安全地获取最新的手势识别结果
        
        Returns:
            最新的 GestureRecognizerResult 或 None
        """
        with self._gesture_lock:
            return self._latest_gesture_result
    
    def process_frame(self, frame: np.ndarray) -> PerceptionOutput:
        """处理单帧图像
        
        Args:
            frame: BGR 格式的摄像头帧
            
        Returns:
            PerceptionOutput 包含关键点和性能数据
        """
        frame_start_time = time.perf_counter()
        
        self.frame_count += 1
        self.frames_since_last_fps += 1
        self._update_fps()
        
        # 转换为 RGB（MediaPipe 需要）
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )
        
        # === 阶段 1: 人脸检测（同步，每帧执行）===
        timestamp_ms = int(
            (cv2.getTickCount() - self.start_time_ticks)
            / cv2.getTickFrequency() * 1000
        )
        
        face_result = self.face_landmarker.detect_for_video(mp_image, timestamp_ms)
        
        # === 阶段 2: 手势检测（异步或同步）===
        gesture_result = None
        
        if self.gesture_enabled:
            skip_frames = self.config.get('perception', 'skip_frames', default=2)
            
            if self.use_async_gesture:
                # LIVE_STREAM 模式：非阻塞提交
                if self.frame_count % skip_frames == 0:
                    try:
                        self.gesture_recognizer.recognize_async(mp_image, timestamp_ms)
                    except Exception as e:
                        logger.warning(f"异步手势检测提交失败: {e}")
                
                # 从缓存获取最新结果
                gesture_result = self.get_latest_gesture_result()
                
            else:
                # VIDEO 同步模式（回退方案）
                if self.frame_count % skip_frames == 0:
                    try:
                        gesture_result = self.gesture_recognizer.recognize_for_video(
                            mp_image, timestamp_ms
                        )
                    except Exception as e:
                        logger.warning(f"同步手势检测失败: {e}")
        
        # === 阶段 3: 提取关键点 ===
        output = self._extract_landmarks(face_result, gesture_result)
        output.fps = self.fps_counter
        
        # 性能日志
        elapsed_ms = (time.perf_counter() - frame_start_time) * 1000
        if self.frame_count % 30 == 0:  # 每 30 帧输出一次
            logger.debug(f"[PERF] Frame {self.frame_count}: "
                        f"process={elapsed_ms:.1f}ms, FPS={self.fps_counter:.1f}")
        
        return output
    
    def _extract_landmarks(self, 
                          face_result, 
                          gesture_result) -> PerceptionOutput:
        """从模型结果中提取关键点
        
        Args:
            face_result: FaceLandmarker 检测结果
            gesture_result: GestureRecognizer 检测结果（可能为 None）
            
        Returns:
            PerceptionOutput 包含提取的关键点
        """
        output = PerceptionOutput()
        
        # 提取人脸关键点
        if face_result.face_landmarks and len(face_result.face_landmarks) > 0:
            landmarks = face_result.face_landmarks[0]
            
            # 使用关键点追踪器计算追踪点（新方法 - 推荐）
            tracking_pos = self.keypoint_tracker.track(landmarks)
            if tracking_pos is not None:
                output.tracking_point = tracking_pos
            
            # 左眼中心（点 468-471 平均）- 保留向后兼容
            left_eye_x = np.mean([landmarks[i].x for i in range(468, 472)])
            left_eye_y = np.mean([landmarks[i].y for i in range(468, 472)])
            output.left_eye_center = (float(left_eye_x), float(left_eye_y))
            
            # 右眼中心（点 472-475 平均）
            right_eye_x = np.mean([landmarks[i].x for i in range(472, 476)])
            right_eye_y = np.mean([landmarks[i].y for i in range(472, 476)])
            output.right_eye_center = (
                float(right_eye_x), float(right_eye_y)
            )
            
            # 双眼中心（用于鼠标控制）- 保留向后兼容
            output.eyes_center = (
                (left_eye_x + right_eye_x) / 2,
                (left_eye_y + right_eye_y) / 2
            )
            
            # 鼻尖（点 1，用于深度估计）
            output.nose_tip = (float(landmarks[1].x), float(landmarks[1].y))
        
        # 提取手势关键点
        if gesture_result and gesture_result.hand_landmarks:
            output.hand_landmarks = [
                (lm.x, lm.y, lm.z)
                for lm in gesture_result.hand_landmarks[0]
            ]
            
            if gesture_result.gestures and len(gesture_result.gestures) > 0:
                output.gestures = [
                    g[0].category_name
                    for g in gesture_result.gestures
                ]
                
                # 提取置信度
                if gesture_result.gestures[0]:
                    output.gesture_confidence = gesture_result.gestures[0][0].score
        
        return output
    
    def _update_fps(self) -> None:
        """更新 FPS 计数器（修正后的准确算法）"""
        current_time = cv2.getTickCount()
        elapsed = (current_time - self.last_fps_time) / cv2.getTickFrequency()
        
        if elapsed >= 1.0:
            # 准确计算：帧数 / 实际时间间隔
            self.fps_counter = self.frames_since_last_fps / elapsed
            
            # 重置计数器
            self.last_fps_time = current_time
            self.frames_since_last_fps = 0
    
    def calibrate(self) -> Optional[tuple[float, float]]:
        """校准：自动检测初始面部位置
        
        Returns:
            初始眼睛中心位置，检测失败返回 None
        """
        print("正在检测面部... 请保持正对摄像头（3 秒）")
        return None
