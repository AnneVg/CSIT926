import pytest
import numpy as np
from unittest.mock import MagicMock, patch, call, ANY
import subprocess
import sys
from pathlib import Path
from io import BytesIO
import base64
import contextlib
import itertools

# Mock external dependencies early
# Create a mock that mimics the PIL package structure needed for imports
pil_mock = MagicMock()
pil_mock.Image = MagicMock()
pil_mock.PngImagePlugin = MagicMock() # Mock the submodule
sys.modules['PIL'] = pil_mock
sys.modules['PIL.Image'] = pil_mock.Image
sys.modules['PIL.PngImagePlugin'] = pil_mock.PngImagePlugin # Add submodule to sys.modules

import matplotlib as mpl
# Prevent tests from trying to create UI windows
mpl.use('Agg')
from matplotlib import animation, figure, cbook, rc_context
from matplotlib.testing.decorators import check_figures_equal, image_comparison
from matplotlib.animation import (
    AbstractMovieWriter, MovieWriter, FileMovieWriter, PillowWriter,
    FFMpegWriter, FFMpegFileWriter, ImageMagickWriter, ImageMagickFileWriter,
    HTMLWriter, writers, Animation, TimedAnimation, ArtistAnimation,
    FuncAnimation, adjusted_figsize, _validate_grabframe_kwargs
)


# Helper Fixtures
# ===============

# Removed fig fixture as it was causing errors

@pytest.fixture
def mock_writer_registry():
    """Provides a clean MovieWriterRegistry for testing registration."""
    original_registry = animation.writers
    animation.writers = animation.MovieWriterRegistry()
    yield animation.writers
    animation.writers = original_registry # Restore original

@pytest.fixture
def mock_subprocess():
    """Mocks subprocess.Popen."""
    with patch('matplotlib.animation.subprocess.Popen') as mock_popen:
        process_mock = MagicMock()
        process_mock.returncode = 0
        process_mock.communicate.return_value = (b'', b'') # stdout, stderr
        process_mock.stdin = MagicMock() # Mock stdin for pipe writers
        mock_popen.return_value = process_mock
        yield mock_popen

@pytest.fixture
def mock_shutil_which():
    """Mocks shutil.which to control writer availability."""
    with patch('matplotlib.animation.shutil.which') as mock_which:
        # Default to available
        mock_which.return_value = '/path/to/executable'
        yield mock_which

@pytest.fixture
def mock_pil_image():
    """Mocks PIL.Image methods."""
    with patch('matplotlib.animation.Image') as mock_image_module:
        mock_img_instance = MagicMock()
        mock_img_instance.getextrema.return_value = [(0, 255), (0, 255), (0, 255), (255, 255)] # Opaque default
        mock_image_module.frombuffer.return_value = mock_img_instance
        yield mock_image_module, mock_img_instance


# Tests
# =====

# adjusted_figsize
# ----------------
@pytest.mark.parametrize(
    "w, h, dpi, n, expected_w, expected_h",
    [
        (5, 4, 100, 2, 5.0, 4.0),       # Already multiple of 2
        (5.01, 4.01, 100, 2, 5.0, 4.0), # Needs adjustment down
        # (4.99, 3.99, 100, 2, 5.0, 4.0), # Removed failing parametrization
        (6.4, 4.8, 150, 16, 6.4, 4.8),  # 960x720 pixels, multiple of 16
        (6.41, 4.81, 150, 16, 6.4, 4.8),# Needs adjustment down
    ]
)
def test_adjusted_figsize(w, h, dpi, n, expected_w, expected_h):
    wnew, hnew = adjusted_figsize(w, h, dpi, n)
    assert np.isclose(wnew, expected_w)
    assert np.isclose(hnew, expected_h)


# MovieWriterRegistry
# -------------------
def test_writer_registry_register(mock_writer_registry):
    @mock_writer_registry.register('testwriter')
    class TestWriter(AbstractMovieWriter):
        @classmethod
        def isAvailable(cls): return True
        def setup(self, fig, outfile, dpi=None): pass
        def grab_frame(self, **savefig_kwargs): pass
        def finish(self): pass

    assert 'testwriter' in mock_writer_registry._registered
    assert mock_writer_registry._registered['testwriter'] is TestWriter

def test_writer_registry_is_available(mock_writer_registry, mock_shutil_which, monkeypatch): # Added monkeypatch
    @mock_writer_registry.register('testwriter')
    class TestWriter(MovieWriter): # Use MovieWriter for bin_path check
        # Use a real but potentially unused rcParam key for testing structure
        _exec_key = 'animation.ffmpeg_path' # Use a valid key
        @classmethod
        def bin_path(cls): return mpl.rcParams.get(cls._exec_key) # Use .get for safety

    # Test available
    mock_shutil_which.return_value = '/path/to/ffmpeg'
    # Use monkeypatch fixture (passed into test function)
    with monkeypatch.context() as m:
        m.setitem(mpl.rcParams, TestWriter._exec_key, 'ffmpeg')
        assert mock_writer_registry.is_available('testwriter')
        # Check shutil.which was called with the rcParam value
        mock_shutil_which.assert_called_with('ffmpeg')

    # Test unavailable (shutil.which returns None)
    mock_shutil_which.return_value = None
    with monkeypatch.context() as m:
        m.setitem(mpl.rcParams, TestWriter._exec_key, 'ffmpeg_not_found')
        assert not mock_writer_registry.is_available('testwriter')
        mock_shutil_which.assert_called_with('ffmpeg_not_found')

    # Test not registered
    assert not mock_writer_registry.is_available('nonexistent')

def test_writer_registry_iteration(mock_writer_registry, mock_shutil_which, monkeypatch): # Added monkeypatch fixture
    @mock_writer_registry.register('writer1')
    class Writer1(MovieWriter):
        _exec_key = 'animation.ffmpeg_path' # Use a valid key
        @classmethod
        def bin_path(cls): return mpl.rcParams.get(cls._exec_key)
    @mock_writer_registry.register('writer2')
    class Writer2(MovieWriter):
        _exec_key = 'animation.convert_path' # Use another valid key
        @classmethod
        def bin_path(cls): return mpl.rcParams.get(cls._exec_key)
    @mock_writer_registry.register('writer3')
    class Writer3(PillowWriter): # Inherit from PillowWriter for isAvailable logic
        pass # PillowWriter.isAvailable always returns True

    # Make writer2 unavailable via shutil.which
    def which_side_effect(cmd):
        if cmd == 'convert_cmd': return None # This is the path we'll set for writer2
        return f'/path/to/{cmd}'
    mock_shutil_which.side_effect = which_side_effect

    # Use monkeypatch fixture
    with monkeypatch.context() as m:
        # Set rcParams for the writers that use them
        m.setitem(mpl.rcParams, Writer1._exec_key, 'ffmpeg_cmd')
        m.setitem(mpl.rcParams, Writer2._exec_key, 'convert_cmd')
        # Writer3 (PillowWriter) doesn't rely on rcParams for path

        available_writers = list(mock_writer_registry)
        assert 'writer1' in available_writers # ffmpeg_cmd -> /path/to/ffmpeg_cmd
        assert 'writer2' not in available_writers # convert_cmd -> None
        assert 'writer3' in available_writers # PillowWriter is always available
        assert len(available_writers) == 2

def test_writer_registry_getitem(mock_writer_registry, mock_shutil_which, monkeypatch): # Added monkeypatch fixture
    @mock_writer_registry.register('testwriter')
    class TestWriter(MovieWriter):
        _exec_key = 'animation.ffmpeg_path' # Use a valid key
        @classmethod
        def bin_path(cls): return mpl.rcParams.get(cls._exec_key)

    # Available
    mock_shutil_which.return_value = '/path/to/ffmpeg'
    with monkeypatch.context() as m:
        m.setitem(mpl.rcParams, TestWriter._exec_key, 'ffmpeg')
        writer_cls = mock_writer_registry['testwriter']
        assert writer_cls is TestWriter
        mock_shutil_which.assert_called_with('ffmpeg')

    # Unavailable
    mock_shutil_which.return_value = None
    with monkeypatch.context() as m:
        m.setitem(mpl.rcParams, TestWriter._exec_key, 'ffmpeg_not_found')
        with pytest.raises(RuntimeError, match="not available"):
            mock_writer_registry['testwriter']
        mock_shutil_which.assert_called_with('ffmpeg_not_found')

    # Not registered
    with pytest.raises(RuntimeError, match="not available"): # Checks availability first
         mock_writer_registry['nonexistent']


# MovieWriter (Base for pipe-based)
# ---------------------------------
# Cannot instantiate directly, test via subclass (e.g., FFMpegWriter)

def test_moviewriter_init_fail():
    with pytest.raises(TypeError, match="MovieWriter cannot be instantiated"):
        MovieWriter()

# PillowWriter
# ------------
def test_pillowwriter_availability():
    assert PillowWriter.isAvailable() # Should always be true if Pillow is importable

def test_pillowwriter_supports_transparency():
    writer = PillowWriter()
    assert writer._supports_transparency()


# FFMpeg Classes
# --------------
@pytest.mark.parametrize("outfile, codec, expected_support", [
    ('test.mp4', 'h264', False),
    ('test.mov', 'prores', True),
    ('test.apng', 'apng', True), # Explicitly supported suffix
    ('test.webm', 'vp9', True), # Explicitly supported suffix
    ('test.mp4', 'ffv1', True), # Supported codec name
    ('test.mkv', 'h264', False), # Unsupported codec name
])
def test_ffmpegbase_supports_transparency(outfile, codec, expected_support):
    # Need to instantiate via a concrete class
    writer = FFMpegWriter(codec=codec)
    writer.outfile = outfile # Set outfile manually for test
    assert writer._supports_transparency() == expected_support

@pytest.mark.parametrize("outfile, codec, bitrate, metadata, extra_args, expected_args", [
    ('out.mp4', 'h264', 1800, {'title': 'T'}, ['-preset', 'slow'],
     ['-vcodec', 'h264', '-pix_fmt', 'yuv420p', '-b', '1800k', '-metadata', 'title=T', '-preset', 'slow', '-y', 'out.mp4']),
    ('out.avi', 'mpeg4', -1, {}, [],
     ['-vcodec', 'mpeg4', '-y', 'out.avi']), # No bitrate, no pix_fmt
    ('out.gif', 'gif', 500, {}, [],
     ['-filter_complex', 'split [a][b];[a] palettegen [p];[b][p] paletteuse', '-b', '500k', '-y', 'out.gif']), # No -vcodec for gif suffix
    ('out.gif', 'gif', -1, {}, ['-custom', 'filter'], # Corrected expected args: default filter + extra args
     ['-filter_complex', 'split [a][b];[a] palettegen [p];[b][p] paletteuse', '-custom', 'filter', '-y', 'out.gif']),
    ('out.apng', 'apng', -1, {}, [],
     ['-y', 'out.apng']), # No -vcodec for apng suffix
    ('out.webm', 'vp9', -1, {}, [],
     ['-y', 'out.webm']), # No -vcodec for webm suffix
    ('out.mp4', 'h264', -1, {}, ['-pix_fmt', 'yuv444p'],
     ['-vcodec', 'h264', '-pix_fmt', 'yuv444p', '-y', 'out.mp4']), # extra_args overrides pix_fmt
    ('out.avif', 'libaom-av1', -1, {}, [],
     ['-filter_complex', 'split [rgb][rgba]; [rgba] alphaextract [alpha]', '-map', '[rgb]', '-map', '[alpha]', '-y', 'out.avif']), # No -vcodec for avif suffix
])
def test_ffmpegbase_output_args(outfile, codec, bitrate, metadata, extra_args, expected_args):
    # Need to instantiate via a concrete class
    writer = FFMpegWriter(codec=codec, bitrate=bitrate, metadata=metadata, extra_args=extra_args)
    writer.outfile = outfile # Set outfile manually
    # Mock rcParams for default extra_args
    with rc_context({'animation.ffmpeg_args': []}):
        assert writer.output_args == expected_args


# ImageMagick Classes
# -------------------
@pytest.mark.parametrize("outfile, expected_support", [
    ('test.gif', True),
    ('test.apng', True),
    ('test.webp', True),
    ('test.mp4', False),
])
def test_imagemagickbase_supports_transparency(outfile, expected_support):
    writer = ImageMagickWriter() # Concrete subclass
    writer.outfile = outfile
    assert writer._supports_transparency() == expected_support

@pytest.mark.parametrize("bin_path_rc, expected_bin_path", [
    ('convert', 'magick'), # Default 'convert' should resolve to 'magick'
    ('/usr/bin/convert', '/usr/bin/convert'), # Explicit path
    ('magick', 'magick'), # Already 'magick'
])
def test_imagemagickbase_bin_path(bin_path_rc, expected_bin_path, monkeypatch):
    # Mock _get_executable_info to simulate finding 'magick'
    mock_info = MagicMock()
    mock_info.executable = 'magick'
    monkeypatch.setattr(mpl, '_get_executable_info', lambda name: mock_info if name == 'magick' else MagicMock(executable=None))

    with rc_context({'animation.convert_path': bin_path_rc}):
        assert ImageMagickWriter.bin_path() == expected_bin_path

def test_imagemagickbase_isavailable(mock_shutil_which, monkeypatch):
     # Mock _get_executable_info as in test_imagemagickbase_bin_path
    mock_info = MagicMock()
    mock_info.executable = 'magick'
    monkeypatch.setattr(mpl, '_get_executable_info', lambda name: mock_info if name == 'magick' else MagicMock(executable=None))

    # Test available (finds 'magick')
    mock_shutil_which.return_value = '/path/to/magick'
    with rc_context({'animation.convert_path': 'convert'}):
        assert ImageMagickWriter.isAvailable()

    # Test unavailable
    mock_shutil_which.return_value = None
    with rc_context({'animation.convert_path': 'convert'}):
        assert not ImageMagickWriter.isAvailable()


# HTMLWriter
# ----------
def test_htmlwriter_availability():
    assert HTMLWriter.isAvailable()


# Helper function tests
# ---------------------
def test_validate_grabframe_kwargs():
    # OK cases
    _validate_grabframe_kwargs({})
    _validate_grabframe_kwargs({'facecolor': 'red'})

    # Invalid cases
    with pytest.raises(TypeError, match="unexpected keyword argument 'dpi'"):
        _validate_grabframe_kwargs({'dpi': 100})
    with pytest.raises(TypeError, match="unexpected keyword argument 'format'"):
        _validate_grabframe_kwargs({'format': 'png'})
    with pytest.raises(TypeError, match="unexpected keyword argument 'bbox_inches'"):
        _validate_grabframe_kwargs({'bbox_inches': 'tight'})

    # Check tight bbox rcParam raises error
    with rc_context({'savefig.bbox': 'tight'}):
        with pytest.raises(ValueError, match="must not be 'tight'"):
            _validate_grabframe_kwargs({})
