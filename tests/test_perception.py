"""
测试感知层：双模型并发架构

验证内容：
- 感知层创建
- FaceLandmarker 模型加载
- GestureRecognizer 模型加载
"""
import pytest
from src.perception import Perception


class TestPerceptionInitialization:
    """测试感知层初始化"""
    
    def test_perception_creates_successfully(self):
        """感知层应成功创建"""
        perception = Perception()
        assert perception is not None
    
    def test_face_landmarker_loaded(self):
        """人脸检测模型应成功加载"""
        perception = Perception()
        assert perception.face_landmarker is not None
    
    def test_gesture_recognizer_loaded(self):
        """手势识别模型应成功加载"""
        perception = Perception()
        assert perception.gesture_recognizer is not None
