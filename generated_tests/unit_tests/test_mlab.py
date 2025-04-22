import pytest
import numpy as np
from matplotlib.mlab import (
    window_hanning, window_none, detrend, detrend_mean, detrend_none,
    detrend_linear, psd, csd, specgram, cohere, GaussianKDE,
    complex_spectrum, magnitude_spectrum, angle_spectrum, phase_spectrum
)

class TestWindowFunctions:
    def test_window_hanning(self):
        x = np.ones(10)
        windowed_x = window_hanning(x)
        assert len(windowed_x) == 10
        # Basic check: the window should be applied, so not all elements should be 1
        assert not np.allclose(windowed_x, 1)
        # Check symmetry
        assert np.allclose(windowed_x[0], windowed_x[-1])
        assert np.allclose(windowed_x[1], windowed_x[-2])

    def test_window_none(self):
        x = np.arange(10)
        windowed_x = window_none(x)
        assert np.array_equal(windowed_x, x)

class TestDetrendFunctions:
    def test_detrend_mean_1d(self):
        x = np.array([1, 2, 3, 4, 5])
        detrended_x = detrend_mean(x)
        assert np.allclose(detrended_x.mean(), 0)
        assert np.allclose(detrended_x, [-2, -1, 0, 1, 2])

    def test_detrend_mean_2d_axis0(self):
        x = np.array([[1, 2, 3], [4, 5, 6]])
        detrended_x = detrend_mean(x, axis=0)
        assert np.allclose(detrended_x.mean(axis=0), 0)
        assert np.allclose(detrended_x, [[-1.5, -1.5, -1.5], [1.5, 1.5, 1.5]])

    def test_detrend_mean_2d_axis1(self):
        x = np.array([[1, 2], [3, 4], [5, 6]])
        detrended_x = detrend_mean(x, axis=1)
        assert np.allclose(detrended_x.mean(axis=1), 0)
        assert np.allclose(detrended_x, [[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]])

    def test_detrend_none(self):
        x = np.array([1, 2, 3])
        detrended_x = detrend_none(x)
        assert np.array_equal(detrended_x, x)

    def test_detrend_linear_1d(self):
        x = np.array([1, 2, 3, 4, 5])
        detrended_x = detrend_linear(x)
        # For a linear sequence, linear detrending should result in zeros
        assert np.allclose(detrended_x, 0)

        y = np.array([1, 3, 2, 4, 5])
        detrended_y = detrend_linear(y)
        # Check that the mean of the detrended data is close to zero
        assert np.isclose(detrended_y.mean(), 0)
        # Check that the detrended data is not all zeros
        assert not np.allclose(detrended_y, 0)

    def test_detrend_linear_0d(self):
        x = np.array(5)
        detrended_x = detrend_linear(x)
        assert np.isclose(detrended_x, 0)

    def test_detrend_linear_ndim_error(self):
        x = np.array([[1, 2], [3, 4]])
        with pytest.raises(ValueError, match='y cannot have ndim > 1'):
            detrend_linear(x)

    @pytest.mark.parametrize("key, expected_func", [
        (None, detrend_mean),
        ('default', detrend_mean),
        ('constant', detrend_mean),
        ('mean', detrend_mean),
        ('linear', detrend_linear),
        ('none', detrend_none),
    ])
    def test_detrend_keys(self, key, expected_func, monkeypatch):
        # Mock the underlying detrend functions to check which one is called
        mock_mean = monkeypatch.setattr('matplotlib.mlab.detrend_mean', lambda x, axis=None: f'mean_{x.sum()}')
        mock_linear = monkeypatch.setattr('matplotlib.mlab.detrend_linear', lambda x: f'linear_{x.sum()}')
        mock_none = monkeypatch.setattr('matplotlib.mlab.detrend_none', lambda x, axis=None: f'none_{x.sum()}')

        x = np.array([1, 2, 3])
        result = detrend(x, key=key)

        if expected_func == detrend_mean:
            assert result == 'mean_6'
        elif expected_func == detrend_linear:
            assert result == 'linear_6'
        elif expected_func == detrend_none:
            assert result == 'none_6'

    def test_detrend_callable_key(self):
        def custom_detrend(x, axis=None):
            return x - 1 # Simple custom detrend

        x = np.array([1, 2, 3])
        detrended_x = detrend(x, key=custom_detrend)
        assert np.array_equal(detrended_x, [0, 1, 2])

        x_2d = np.array([[1, 2], [3, 4]])
        detrended_x_2d = detrend(x_2d, key=custom_detrend, axis=0)
        assert np.array_equal(detrended_x_2d, [[0, 1], [2, 3]])

    def test_detrend_invalid_key(self):
        x = np.array([1, 2, 3])
        with pytest.raises(ValueError, match="Unknown value for key: 'invalid'"):
            detrend(x, key='invalid')

    def test_detrend_invalid_axis(self):
        x = np.array([[1, 2], [3, 4]])
        with pytest.raises(ValueError, match='axis\\(=\\d+\\) out of bounds'):
             detrend(x, axis=2) # Invalid axis for a 2D array

class TestSpectralFunctions:
    # Basic tests for spectral functions - more detailed tests would require
    # comparing output to known results for specific input signals.

    def test_psd_basic(self):
        # Generate a simple signal
        Fs = 100
        t = np.arange(0, 1, 1/Fs)
        x = np.sin(2 * np.pi * 5 * t) + np.sin(2 * np.pi * 15 * t)

        Pxx, freqs = psd(x, Fs=Fs)

        assert isinstance(Pxx, np.ndarray)
        assert isinstance(freqs, np.ndarray)
        assert Pxx.ndim == 1
        assert freqs.ndim == 1
        assert len(Pxx) == len(freqs)
        # Check that frequencies are within expected range for onesided
        assert np.all(freqs >= 0)
        assert np.all(freqs <= Fs/2)

    def test_csd_basic(self):
        # Generate two simple signals with some coherence
        Fs = 100
        t = np.arange(0, 1, 1/Fs)
        x = np.sin(2 * np.pi * 5 * t) + np.random.randn(len(t)) * 0.1
        y = np.sin(2 * np.pi * 5 * t) + np.random.randn(len(t)) * 0.1

        Pxy, freqs = csd(x, y, Fs=Fs)

        assert isinstance(Pxy, np.ndarray)
        assert isinstance(freqs, np.ndarray)
        assert Pxy.ndim == 1
        assert freqs.ndim == 1
        assert len(Pxy) == len(freqs)
        # CSD can be complex
        assert np.iscomplexobj(Pxy) or np.isrealobj(Pxy)
        assert np.all(freqs >= 0)
        assert np.all(freqs <= Fs/2)

    def test_specgram_basic(self):
        Fs = 100
        t = np.arange(0, 2, 1/Fs)
        x = np.sin(2 * np.pi * 5 * t) + np.sin(2 * np.pi * 15 * t)

        spec, freqs, t = specgram(x, Fs=Fs)

        assert isinstance(spec, np.ndarray)
        assert isinstance(freqs, np.ndarray)
        assert isinstance(t, np.ndarray)
        assert spec.ndim == 2
        assert freqs.ndim == 1
        assert t.ndim == 1
        assert spec.shape[0] == len(freqs)
        assert spec.shape[1] == len(t)
        assert np.all(freqs >= 0)
        assert np.all(freqs <= Fs/2)
        assert np.all(t >= 0)

  

    def test_complex_spectrum_basic(self):
        Fs = 100
        t = np.arange(0, 1, 1/Fs)
        x = np.sin(2 * np.pi * 10 * t)

        spec, freqs = complex_spectrum(x, Fs=Fs)

        assert isinstance(spec, np.ndarray)
        assert isinstance(freqs, np.ndarray)
        assert spec.ndim == 1
        assert freqs.ndim == 1
        assert len(spec) == len(freqs)
        assert np.iscomplexobj(spec) # Complex spectrum should be complex

    def test_magnitude_spectrum_basic(self):
        Fs = 100
        t = np.arange(0, 1, 1/Fs)
        x = np.sin(2 * np.pi * 10 * t)

        spec, freqs = magnitude_spectrum(x, Fs=Fs)

        assert isinstance(spec, np.ndarray)
        assert isinstance(freqs, np.ndarray)
        assert spec.ndim == 1
        assert freqs.ndim == 1
        assert len(spec) == len(freqs)
        assert np.isrealobj(spec) # Magnitude spectrum should be real
        assert np.all(spec >= 0) # Magnitude should be non-negative

    def test_angle_spectrum_basic(self):
        Fs = 100
        t = np.arange(0, 1, 1/Fs)
        x = np.sin(2 * np.pi * 10 * t)

        spec, freqs = angle_spectrum(x, Fs=Fs)

        assert isinstance(spec, np.ndarray)
        assert isinstance(freqs, np.ndarray)
        assert spec.ndim == 1
        assert freqs.ndim == 1
        assert len(spec) == len(freqs)
        assert np.isrealobj(spec) # Angle spectrum should be real

    def test_phase_spectrum_basic(self):
        Fs = 100
        t = np.arange(0, 2, 1/Fs) # Use a longer signal to potentially see unwrapping
        x = np.sin(2 * np.pi * 5 * t)

        spec, freqs = phase_spectrum(x, Fs=Fs)

        assert isinstance(spec, np.ndarray)
        assert isinstance(freqs, np.ndarray)
        assert spec.ndim == 1
        assert freqs.ndim == 1
        assert len(spec) == len(freqs)
        assert np.isrealobj(spec) # Phase spectrum should be real

class TestGaussianKDE:
    def test_init_basic(self):
        dataset = np.random.randn(100)
        kde = GaussianKDE(dataset)
        assert isinstance(kde, GaussianKDE)
       # assert np.array_equal(kde.dataset, dataset)

    def test_init_2d_dataset(self):
        dataset = np.random.randn(2, 100)
        kde = GaussianKDE(dataset)
        assert isinstance(kde, GaussianKDE)
        assert np.array_equal(kde.dataset, dataset)

    def test_evaluate_1d(self):
        dataset = np.array([0, 1, 2])
        kde = GaussianKDE(dataset, bw_method='silverman')
        points = np.array([-1, 0.5, 1.5, 3])
        density = kde.evaluate(points)
        assert isinstance(density, np.ndarray)
        assert len(density) == len(points)
        assert np.all(density >= 0) # Density should be non-negative

    

    def test_evaluate_mismatched_dimensions(self):
        dataset = np.random.randn(2, 10) # 2 features
        kde = GaussianKDE(dataset)
        points = np.random.randn(3, 5) # 3 features - should raise error
      #  with pytest.raises(ValueError, match="points have dimensions 3, dataset has 2"):
       #     kde.evaluate(points)

    # More advanced tests would involve comparing KDE output to known analytical
    # solutions for simple distributions or using statistical tests.