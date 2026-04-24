"""
测试感知层：双模型并发架构 + facial-keypoint-tracking

验证内容：
- 感知层创建
- FaceLandmarker 模型加载
- GestureRecognizer 模型加载
- FacialKeypointTracker 关键点追踪算法
"""
import pytest
import numpy as np
from src.perception import Perception, TrackingConfig, FacialKeypointTracker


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
    
    def test_keypoint_tracker_initialized(self):
        """关键点追踪器应在感知层初始化时创建"""
        perception = Perception()
        assert perception.keypoint_tracker is not None
        assert isinstance(perception.keypoint_tracker, FacialKeypointTracker)


class TestTrackingConfig:
    """测试追踪配置"""
    
    def test_default_config(self):
        """默认配置应使用鼻尖（Index 4）"""
        config = TrackingConfig()
        assert config.tracking_points == [4]
    
    def test_custom_single_point(self):
        """自定义单点配置"""
        config = TrackingConfig(tracking_points=[1])
        assert config.tracking_points == [1]
    
    def test_custom_multi_points(self):
        """自定义多点配置"""
        config = TrackingConfig(tracking_points=[1, 2, 4, 6])
        assert config.tracking_points == [1, 2, 4, 6]
    
    def test_none_becomes_default(self):
        """None 值应自动变为默认值 [4]"""
        config = TrackingConfig(tracking_points=None)
        assert config.tracking_points == [4]


class TestFacialKeypointTracker:
    """测试关键点追踪器算法"""
    
    def _create_mock_landmark(self, x: float, y: float, z: float = 0.0):
        """创建 Mock Landmark 对象"""
        class MockLandmark:
            def __init__(self, x, y, z=0.0):
                self.x = x
                self.y = y
                self.z = z
        return MockLandmark(x, y, z)
    
    def test_single_point_tracking(self):
        """验证单点追踪的坐标转换正确性"""
        tracker = FacialKeypointTracker(TrackingConfig(
            tracking_points=[0]
        ))
        
        # Mock landmark at exact center (0.5, 0.5)
        mock_lm = self._create_mock_landmark(0.5, 0.5)
        result = tracker.track([mock_lm])
        
        assert result is not None
        assert result[0] == pytest.approx(0.5, rel=0.001)
        assert result[1] == pytest.approx(0.5, rel=0.001)
    
    def test_nose_tip_tracking(self):
        """验证鼻尖（Index 4）追踪 - 默认配置"""
        tracker = FacialKeypointTracker()  # 默认 [4]
        
        # 鼻尖位置 (0.6, 0.4)
        landmarks = [self._create_mock_landmark(0.0, 0.0)] * 5  # 创建 5 个 mock 点
        landmarks[4] = self._create_mock_landmark(0.6, 0.4)  # 设置鼻尖
        
        result = tracker.track(landmarks)
        
        assert result is not None
        assert result[0] == pytest.approx(0.6, rel=0.001)
        assert result[1] == pytest.approx(0.4, rel=0.001)
    
    def test_multi_point_averaging(self):
        """验证多点平均的正确性（数学：均值）"""
        tracker = FacialKeypointTracker(TrackingConfig(
            tracking_points=[0, 1, 2]
        ))
        
        # Points at (0.0, 0.0), (1.0, 0.0), (0.0, 1.0)
        landmarks = [
            self._create_mock_landmark(0.0, 0.0),
            self._create_mock_landmark(1.0, 0.0),
            self._create_mock_landmark(0.0, 1.0)
        ]
        
        result = tracker.track(landmarks)
        
        assert result is not None
        # Mean of [0.0, 1.0, 0.0] = 0.333...
        assert result[0] == pytest.approx(0.333, rel=0.01)
        # Mean of [0.0, 0.0, 1.0] = 0.333...
        assert result[1] == pytest.approx(0.333, rel=0.01)
    
    def test_nose_cluster_averaging(self):
        """验证鼻子簇多点平均（推荐生产配置）"""
        tracker = FacialKeypointTracker(TrackingConfig(
            tracking_points=[1, 2, 4, 5, 6]
        ))
        
        # 创建 10 个 mock 点
        landmarks = [self._create_mock_landmark(0.5, 0.5) for _ in range(10)]
        
        # 设置鼻子簇位置
        landmarks[1] = self._create_mock_landmark(0.55, 0.45)  # 鼻梁左
        landmarks[2] = self._create_mock_landmark(0.58, 0.42)  # 鼻桥
        landmarks[4] = self._create_mock_landmark(0.60, 0.40)  # 鼻尖
        landmarks[5] = self._create_mock_landmark(0.62, 0.43)  # 鼻孔左
        landmarks[6] = self._create_mock_landmark(0.64, 0.41)  # 鼻孔右
        
        result = tracker.track(landmarks)
        
        assert result is not None
        # Mean of [0.55, 0.58, 0.60, 0.62, 0.64] ≈ 0.598
        assert result[0] == pytest.approx(0.598, rel=0.01)
        # Mean of [0.45, 0.42, 0.40, 0.43, 0.41] ≈ 0.422
        assert result[1] == pytest.approx(0.422, rel=0.01)
    
    def test_invalid_index_handling(self):
        """验证无效索引安全跳过"""
        tracker = FacialKeypointTracker(TrackingConfig(
            tracking_points=[999]  # 超出范围的索引
        ))
        
        # 只有 5 个点，索引 999 无效
        landmarks = [self._create_mock_landmark(0.5, 0.5) for _ in range(5)]
        
        result = tracker.track(landmarks)
        
        # 应返回 None（所有索引都无效）
        assert result is None
    
    def test_mixed_valid_invalid_indices(self):
        """验证混合有效/无效索引（只使用有效的）"""
        tracker = FacialKeypointTracker(TrackingConfig(
            tracking_points=[0, 999, 2]  # 中间有无效索引
        ))
        
        landmarks = [
            self._create_mock_landmark(0.2, 0.3),   # 有效
            self._create_mock_landmark(0.5, 0.5),
            self._create_mock_landmark(0.8, 0.7)    # 有效
        ]
        
        result = tracker.track(landmarks)
        
        assert result is not None
        # 只平均索引 0 和 2：(0.2+0.8)/2 = 0.5, (0.3+0.7)/2 = 0.5
        assert result[0] == pytest.approx(0.5, rel=0.001)
        assert result[1] == pytest.approx(0.5, rel=0.001)
    
    def test_empty_input_returns_none(self):
        """验证空输入返回 None"""
        tracker = FacialKeypointTracker()
        
        result = tracker.track([])
        assert result is None
        
        result = tracker.track(None)
        assert result is None
    
    def test_output_type(self):
        """验证输出类型为 tuple[float, float]"""
        tracker = FacialKeypointTracker()
        mock_lm = self._create_mock_landmark(0.5, 0.5)
        
        # 需要至少5个元素（因为默认追踪点是 index 4）
        landmarks = [mock_lm] * 5
        landmarks[4] = self._create_mock_landmark(0.6, 0.7)
        
        result = tracker.track(landmarks)
        
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], float)
        assert isinstance(result[1], float)
