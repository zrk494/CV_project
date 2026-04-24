"""
测试处理层：坐标映射、信号滤波、手势状态机

验证内容：
- 鼠标加速算法（线性区域与加速区域）
- 指数移动平均滤波
- 死区处理
- 手势状态机状态转换
"""
import pytest
import numpy as np
from src.processor import MouseAccelerator, Vector2D, SignalFilter, DeadZone, GestureStateMachine, ControlState


class TestMouseAccelerator:
    """测试鼠标加速算法"""

    def test_slow_movement_linear_gain(self):
        """慢速移动应使用基础增益（线性区域）"""
        config = {
            'base_gain': 1.5,
            'threshold': 0.1,
            'accel_factor': 2.0
        }
        accelerator = MouseAccelerator(config)

        # 慢速移动（velocity < threshold）
        delta_small = Vector2D(0.005, 0.005)
        dt = 0.1  # 100ms
        result_small = accelerator.map_with_acceleration(delta_small, dt)

        # 应在误差范围内接近 base_gain * delta
        expected = delta_small * 1.5
        assert np.allclose(result_small.x, expected.x, atol=0.001)
        assert np.allclose(result_small.y, expected.y, atol=0.001)

    def test_fast_movement_acceleration(self):
        """快速移动应触发加速（指数区域）"""
        config = {
            'base_gain': 1.5,
            'threshold': 0.1,
            'accel_factor': 2.0
        }
        accelerator = MouseAccelerator(config)

        # 快速移动
        delta_fast = Vector2D(0.1, 0.1)
        dt = 0.05  # 50ms
        result = accelerator.map_with_acceleration(delta_fast, dt)

        # 速度很快，增益应显著大于 base_gain
        magnitude = np.sqrt(result.x**2 + result.y**2)
        expected_min = np.sqrt(delta_fast.x**2 + delta_fast.y**2) * 1.5
        assert magnitude > expected_min * 1.5  # 至少放大 1.5 倍

    def test_zero_dt_uses_default(self):
        """dt 为零时应使用默认值"""
        config = {
            'base_gain': 1.5,
            'threshold': 0.1,
            'accel_factor': 2.0
        }
        accelerator = MouseAccelerator(config)

        delta = Vector2D(0.01, 0.01)
        result = accelerator.map_with_acceleration(delta, 0)

        # 不应抛出异常
        assert result.x != 0 or result.y != 0

    def test_default_config_values(self):
        """使用默认配置应正常工作"""
        accelerator = MouseAccelerator({})

        delta = Vector2D(0.01, 0.01)
        result = accelerator.map_with_acceleration(delta, 0.1)

        assert isinstance(result, Vector2D)


class TestVector2D:
    """测试 Vector2D 数据类"""

    def test_addition(self):
        """向量加法"""
        v1 = Vector2D(1.0, 2.0)
        v2 = Vector2D(3.0, 4.0)
        result = v1 + v2

        assert result.x == 4.0
        assert result.y == 6.0

    def test_scalar_multiplication(self):
        """标量乘法"""
        v = Vector2D(2.0, 3.0)
        result = v * 2.5

        assert result.x == 5.0
        assert result.y == 7.5

    def test_magnitude(self):
        """向量长度计算"""
        v = Vector2D(3.0, 4.0)
        assert v.magnitude() == 5.0

    def test_to_tuple(self):
        """转换为元组"""
        v = Vector2D(1.5, 2.5)
        assert v.to_tuple() == (1.5, 2.5)


class TestSignalFilter:
    """测试信号滤波器（Hamming/EMA）"""

    def test_initial_value(self):
        """首次更新应直接返回原始值（EMA 模式）"""
        from src.utils.smoothing import SignalFilter, FilterConfig

        config = FilterConfig(filter_type="ema", ema_alpha=0.3)
        f = SignalFilter(config)
        result = f.update(1.0, 2.0)

        assert result[0] == 1.0
        assert result[1] == 2.0

    def test_filtering_smooths_values(self):
        """EMA 滤波应平滑连续值"""
        from src.utils.smoothing import SignalFilter, FilterConfig

        config = FilterConfig(filter_type="ema", ema_alpha=0.3)
        f = SignalFilter(config)

        # 第一次更新
        f.update(1.0, 1.0)

        # 第二次更新：应介于前值和新值之间
        result = f.update(2.0, 2.0)

        # 新值 = 0.3 * 2.0 + 0.7 * 1.0 = 1.3
        assert result[0] == pytest.approx(1.3, abs=0.01)
        assert result[1] == pytest.approx(1.3, abs=0.01)

    def test_reset(self):
        """重置后应清除滤波状态"""
        from src.utils.smoothing import SignalFilter, FilterConfig

        config = FilterConfig(filter_type="ema", ema_alpha=0.3)
        f = SignalFilter(config)
        f.update(1.0, 1.0)
        f.reset()

        # 重置后首次更新应直接返回新值
        result = f.update(5.0, 5.0)
        assert result[0] == 5.0
        assert result[1] == 5.0


class TestDeadZone:
    """测试死区处理"""

    def test_small_delta_filtered_out(self):
        """小于阈值的位移应被过滤"""
        dz = DeadZone(threshold=0.02)
        small_delta = Vector2D(0.01, 0.01)

        result = dz.apply(small_delta)
        assert result is None

    def test_large_delta_passes_through(self):
        """大于阈值的位移应通过"""
        dz = DeadZone(threshold=0.02)
        large_delta = Vector2D(0.05, 0.05)

        result = dz.apply(large_delta)
        assert result is not None
        assert result.x == 0.05
        assert result.y == 0.05

    def test_boundary_case(self):
        """边界值应被过滤（小于 threshold）"""
        dz = DeadZone(threshold=0.02)
        boundary_delta = Vector2D(0.019, 0.0)

        result = dz.apply(boundary_delta)
        assert result is None


class TestGestureStateMachine:
    """测试手势状态机"""

    def test_idle_state_when_no_input(self):
        """无输入时应处于 IDLE 状态"""
        from src.perception import PerceptionOutput
        sm = GestureStateMachine(click_threshold=0.05)

        output = PerceptionOutput()
        state = sm.update(output, clutch_button=False, current_time=0.0)

        assert state == ControlState.IDLE

    def test_clutch_button_overrides(self):
        """离合器按钮应优先覆盖所有其他状态"""
        from src.perception import PerceptionOutput
        sm = GestureStateMachine(click_threshold=0.05)

        output = PerceptionOutput(eyes_center=(0.5, 0.5))
        state = sm.update(output, clutch_button=True, current_time=0.0)

        assert state == ControlState.CLUTCH

    def test_open_palm_triggers_clutch(self):
        """张开手掌手势应触发离合器状态"""
        from src.perception import PerceptionOutput
        sm = GestureStateMachine(click_threshold=0.05)

        output = PerceptionOutput(
            eyes_center=(0.5, 0.5),
            gestures=["Open_Palm"]
        )
        state = sm.update(output, clutch_button=False, current_time=0.0)

        assert state == ControlState.CLUTCH

    def test_pinch_triggers_click(self):
        """捏合手势应触发点击状态"""
        from src.perception import PerceptionOutput
        sm = GestureStateMachine(click_threshold=0.05)

        # 模拟食指指尖 (#8) 和拇指指尖 (#4) 接近
        hand_landmarks = [(0.0, 0.0, 0.0)] * 9  # 9 个关键点
        hand_landmarks[4] = (0.5, 0.5, 0.0)  # 拇指指尖
        hand_landmarks[8] = (0.52, 0.52, 0.0)  # 食指指尖（距离 < 0.05）

        output = PerceptionOutput(
            eyes_center=(0.5, 0.5),
            hand_landmarks=hand_landmarks
        )
        state = sm.update(output, clutch_button=False, current_time=1.0)

        assert state == ControlState.CLICK

    def test_click_cooldown(self):
        """点击应有冷却时间"""
        from src.perception import PerceptionOutput
        sm = GestureStateMachine(click_threshold=0.05)

        hand_landmarks = [(0.0, 0.0, 0.0)] * 9
        hand_landmarks[4] = (0.5, 0.5, 0.0)
        hand_landmarks[8] = (0.52, 0.52, 0.0)

        output = PerceptionOutput(
            eyes_center=(0.5, 0.5),
            hand_landmarks=hand_landmarks
        )

        # 第一次点击
        state1 = sm.update(output, clutch_button=False, current_time=1.0)
        assert state1 == ControlState.CLICK

        # 冷却时间内再次尝试点击
        state2 = sm.update(output, clutch_button=False, current_time=1.1)
        # 在冷却时间内，应返回 ACTIVE（因为 eyes_center 有值）
        assert state2 == ControlState.ACTIVE

        # 冷却时间后再次尝试
        state3 = sm.update(output, clutch_button=False, current_time=1.5)
        assert state3 == ControlState.CLICK

    def test_active_state_with_eyes(self):
        """有眼睛中心坐标时应处于 ACTIVE 状态"""
        from src.perception import PerceptionOutput
        sm = GestureStateMachine(click_threshold=0.05)

        output = PerceptionOutput(eyes_center=(0.5, 0.5))
        state = sm.update(output, clutch_button=False, current_time=0.0)

        assert state == ControlState.ACTIVE
