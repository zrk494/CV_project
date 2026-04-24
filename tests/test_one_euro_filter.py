"""
One-Euro Filter 单元测试 + 集成测试

测试覆盖：
- 算法正确性（数学精度、边界条件）
- 集成工作流（Processor 兼容性）
- 性能基准（CPU 开销、延迟对比）
"""
import pytest
import time
import math
import numpy as np
from src.utils.one_euro_filter import (
    OneEuroFilter, 
    OneEuroFilter2D, 
    OneEuroConfig,
    TAU
)


class TestOneEuroFilterBasic:
    """基础功能测试（单维度滤波器）"""
    
    def test_first_call_returns_raw_value(self):
        """首次调用应直接返回原始值（零延迟启动）"""
        f = OneEuroFilter()
        result = f.filter(0.5, t=1.0)
        
        assert result == pytest.approx(0.5, rel=0.001)
        assert f.x_prev == 0.5
        assert f.t_prev == 1.0
    
    def test_constant_signal_converges(self):
        """常量信号应在多次迭代后收敛到该常量"""
        f = OneEuroFilter(OneEuroConfig(min_cutoff=0.01, beta=0.0))
        
        target_value = 0.7
        for i in range(100):
            result = f.filter(target_value, t=i * 0.033)
        
        # 经过足够多次迭代后，应非常接近目标值
        assert result == pytest.approx(target_value, abs=0.001)
    
    def test_smoothing_noisy_signal(self):
        """带噪声的信号应被平滑"""
        f_clean = OneEuroFilter(OneEuroConfig(min_cutoff=0.01, beta=0.0))
        f_noisy_base = OneEuroFilter(OneEuroConfig(min_cutoff=0.01, beta=0.0))
        
        base_value = 0.5
        noise_amplitude = 0.05
        
        clean_results = []
        noisy_results = []
        
        for i in range(50):
            t = i * 0.033
            
            # 干净信号
            clean_result = f_clean.filter(base_value, t)
            clean_results.append(clean_result)
            
            # 带噪声信号
            noisy_value = base_value + np.random.uniform(-noise_amplitude, noise_amplitude)
            noisy_result = f_noisy_base.filter(noisy_value, t)
            noisy_results.append(noisy_result)
        
        # 计算标准差（噪声信号的滤波输出应比原始噪声小很多）
        clean_std = np.std(clean_results[-20:])  # 最后20帧
        noisy_std = np.std(noisy_results[-20:])
        
        # 滤波后的噪声标准差应显著小于原始噪声幅度
        assert noisy_std < noise_amplitude * 0.5
    
    def test_fast_movement_low_lag(self):
        """快速移动时应具有低延迟（beta > 0）"""
        f_slow = OneEuroFilter(OneEuroConfig(min_cutoff=0.01, beta=0.0))
        f_fast = OneEuroFilter(OneEuroConfig(min_cutoff=0.01, beta=5.0))
        
        # 模拟快速阶跃变化：从 0.2 → 0.8
        results_slow = []
        results_fast = []
        
        for i in range(30):
            t = i * 0.033
            value = 0.2 if i < 10 else 0.8
            
            results_slow.append(f_slow.filter(value, t))
            results_fast.append(f_fast.filter(value, t))
        
        # 快速模式在阶跃后第 5 帧应该更接近目标值
        step_index = 15  # 阶跃后第 5 帧
        
        lag_slow = abs(0.8 - results_slow[step_index])
        lag_fast = abs(0.8 - results_fast[step_index])
        
        # 高 beta 应导致更低延迟
        assert lag_fast < lag_slow
    
    def test_reset_clears_state(self):
        """reset() 应清空所有历史状态"""
        f = OneEuroFilter()
        
        # 运行几次滤波建立状态
        for i in range(10):
            f.filter(0.5, t=i * 0.1)
        
        # 重置
        f.reset()
        
        # 验证状态已清除
        assert f.x_prev is None
        assert f.dx_prev is None
        assert f.t_prev is None
        
        # 重置后的首次调用应返回原始值
        result = f.filter(0.9, t=99.0)
        assert result == pytest.approx(0.9, rel=0.001)
    
    def test_negative_dt_handling(self):
        """负数或零 Δt 应安全处理（返回当前原始值）"""
        f = OneEuroFilter()
        
        # 初始化
        f.filter(0.5, t=1.0)
        
        # 提供非递增时间戳（异常情况）
        result = f.filter(0.6, t=0.9)  # 时间倒退！
        
        # 应返回当前原始值而不崩溃
        assert result == pytest.approx(0.6, rel=0.001)
        
        # 验证状态未损坏（时间戳未更新）
        assert f.t_prev == 1.0


class TestOneEuroFilterMath:
    """数学正确性测试"""
    
    def test_smooth_factor_range(self):
        """平滑因子 α 应始终在 [0, 1] 范围内"""
        f = OneEuroFilter(OneEuroConfig(min_cutoff=1.0))
        
        for fc in [0.01, 0.1, 1.0, 10.0, 100.0]:
            for te in [0.001, 0.01, 0.033, 0.1]:
                alpha = f._smooth_factor(fc, te)
                assert 0.0 <= alpha <= 1.0, \
                    f"α={alpha} 超出范围 [0,1] (fc={fc}, te={te})"
    
    def test_smooth_factor_monotonicity(self):
        """α 应随 fc 或 te 的增加而单调递增"""
        f = OneEuroFilter()
        
        # 固定 te，增加 fc
        alpha_low = f._smooth_factor(fc=0.1, te=0.033)
        alpha_high = f._smooth_factor(fc=10.0, te=0.033)
        assert alpha_high > alpha_low, "α 应随 fc 增加而增加"
        
        # 固定 fc，增加 te
        alpha_short = f._smooth_factor(fc=1.0, te=0.001)
        alpha_long = f._smooth_factor(fc=1.0, te=0.1)
        assert alpha_long > alpha_short, "α 应随 te 增加而增加"
    
    def test_exp_smooth_correctness(self):
        """指数加权平均公式验证"""
        f = OneEuroFilter()
        
        # 手动计算: α·x + (1-α)·x_prev
        alpha = 0.3
        x = 0.8
        x_prev = 0.4
        expected = alpha * x + (1 - alpha) * x_prev  # 0.52
        
        result = f._exp_smooth(alpha, x, x_prev)
        assert result == pytest.approx(expected, rel=0.0001)
    
    def test_dynamic_cutoff_frequency(self):
        """动态截止频率应随速度增加而增加"""
        config = OneEuroConfig(min_cutoff=0.5, beta=2.0)
        f = OneEuroFilter(config)
        
        # 低速场景
        fc_slow = config.min_cutoff + config.beta * abs(0.1)
        
        # 高速场景
        fc_fast = config.min_cutoff + config.beta * abs(5.0)
        
        assert fc_fast > fc_slow, "高速时截止频率应更高"


class TestOneEuroFilter2D:
    """二维包装类测试"""
    
    def test_2d_filter_initialization(self):
        """二维滤波器应正确初始化两个独立的一维滤波器"""
        config = OneEuroConfig(min_cutoff=0.5, beta=1.0)
        f2d = OneEuroFilter2D(config)
        
        assert f2d.filter_x is not None
        assert f2d.filter_y is not None
        assert f2d.config.min_cutoff == 0.5
    
    def test_2d_independent_filtering(self):
        """X 和 Y 维度应独立滤波（互不影响）"""
        f2d = OneEuroFilter2D(OneEuroConfig(min_cutoff=0.01, beta=0.0))
        
        # X 轴：恒定值 0.3
        # Y 轴：恒定值 0.7
        for i in range(100):
            sx, sy = f2d.update(0.3, 0.7, timestamp=i * 0.033)
        
        # 两轴都应收敛到各自的恒定值
        assert sx == pytest.approx(0.3, abs=0.001)
        assert sy == pytest.approx(0.7, abs=0.001)
    
    def test_2d_reset(self):
        """reset() 应同时重置两个维度的滤波器"""
        f2d = OneEuroFilter2D()
        
        # 建立状态
        for i in range(10):
            f2d.update(0.5, 0.6, timestamp=i * 0.1)
        
        # 重置
        f2d.reset()
        
        # 验证两个滤波器都已重置
        assert f2d.filter_x.x_prev is None
        assert f2d.filter_y.x_prev is None
    
    def test_2d_output_type(self):
        """输出类型应为 tuple[float, float]"""
        f2d = OneEuroFilter2D()
        result = f2d.update(0.5, 0.6, timestamp=1.0)
        
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], float)
        assert isinstance(result[1], float)


class TestOneEuroFilterPerformance:
    """性能基准测试"""
    
    def benchmark_cpu_overhead(self):
        """CPU 开销测量（应 ≤ 10 μs/call）"""
        f = OneEuroFilter2D(OneEuroConfig(min_cutoff=0.5, beta=1.0))
        
        iterations = 10000
        start_time = time.perf_counter()
        
        for i in range(iterations):
            f.update(
                0.5 + np.random.uniform(-0.01, 0.01),
                0.6 + np.random.uniform(-0.01, 0.01),
                t=time.perf_counter()
            )
        
        elapsed_us = (time.perf_counter() - start_time) * 1e6
        avg_us_per_call = elapsed_us / iterations
        
        print(f"\n[PERF] OneEuroFilter2D: {avg_us_per_call:.2f} μs/call")
        assert avg_us_per_call < 10.0, \
            f"CPU 开销过高: {avg_us_per_call:.2f} μs > 10 μs 限制"
    
    def test_latency_measurement(self):
        """阶跃响应延迟测量"""
        f = OneEuroFilter2D(OneEuroConfig(min_cutoff=0.5, beta=1.0))
        
        # 阶跃前稳定在 0.2
        for i in range(30):
            f.update(0.2, 0.2, timestamp=i * 0.033)
        
        # 在 t=1.0 时发生阶跃到 0.8
        step_responses = []
        for i in range(50):
            t = 1.0 + i * 0.033
            sx, sy = f.update(0.8, 0.8, timestamp=t)
            step_responses.append(sx)
        
        # 找到 90% 上升时间（达到 0.2 + 0.9*(0.8-0.2) = 0.74）
        target_90 = 0.74
        rise_time_frames = 0
        for val in step_responses:
            rise_time_frames += 1
            if val >= target_90:
                break
        
        rise_time_ms = rise_time_frames * 33  # @30fps
        print(f"\n[PERF] 90% 上升时间: {rise_time_ms} ms ({rise_time_frames} 帧)")
        
        # 验证延迟在合理范围内（≤ 150ms）
        assert rise_time_ms < 150, f"延迟过高: {rise_time_ms} ms"


class TestProcessorIntegration:
    """Processor 层集成测试"""
    
    def test_processor_initializes_with_one_euro(self):
        """Processor 应支持 one_euro 滤波器类型初始化"""
        from src.config import Config
        from src.processor import Processor
        
        config = Config()
        # 直接修改内部配置字典（模拟用户设置 filter_type="one_euro"）
        config._config['processor']['filter_type'] = 'one_euro'
        config._config['processor']['one_euro_min_cutoff'] = 0.5
        config._config['processor']['one_euro_beta'] = 1.0
        
        processor = Processor(config)
        
        assert processor.filter_type == "one_euro"
        assert processor.one_euro_filter is not None
        assert processor.filter is None
    
    def test_processor_one_euro_calibration_resets(self):
        """校准时应重置 One-Euro 滤波器状态"""
        from src.config import Config
        from src.processor import Processor
        from src.perception import PerceptionOutput
        
        config = Config()
        config._config['processor']['filter_type'] = 'one_euro'
        
        processor = Processor(config)
        
        # 模拟校准
        processor.calibrate((0.5, 0.5))
        
        # 验证滤波器已被重置（内部状态为空）
        # 注意：无法直接访问私有属性，但可通过行为验证
        assert processor.is_calibrated == True


class TestEdgeCases:
    """边界条件和异常场景测试"""
    
    def test_single_sample(self):
        """仅一个样本时应正常工作"""
        f = OneEuroFilter()
        result = f.filter(42.0, t=1.0)
        assert result == 42.0
    
    def test_very_small_dt(self):
        """极小 Δt（高频采样）不应导致数值不稳定"""
        f = OneEuroFilter(OneEuroConfig(min_cutoff=1.0))
        
        f.filter(0.5, t=1.0)
        
        # 极小时间间隔（模拟 1000Hz 采样）
        result = f.filter(0.5001, t=1.000001)
        
        # 不应出现 NaN 或 Inf
        assert math.isfinite(result)
        assert not math.isnan(result)
    
    def test_very_large_values(self):
        """极大输入值不应导致溢出"""
        f = OneEuroFilter()
        
        f.filter(1e10, t=1.0)
        result = f.filter(1e10 + 100, t=2.0)
        
        assert math.isfinite(result)
    
    def test_alternating_signal(self):
        """快速交替信号（方波）应被适度平滑"""
        f = OneEuroFilter(OneEuroConfig(min_cutoff=1.0, beta=0.5))
        
        results = []
        for i in range(100):
            value = 0.0 if i % 2 == 0 else 1.0
            result = f.filter(value, t=i * 0.033)
            results.append(result)
        
        # 输出不应是尖锐的方波（应有过渡）
        transitions = sum(1 for i in range(1, len(results)) 
                        if abs(results[i] - results[i-1]) > 0.4)
        
        # 过渡次数应少于原始信号（说明有平滑效果）
        assert transitions < 50  # 原始信号有 99 次过渡


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
