import pytest
from unittest.mock import MagicMock, patch, call, ANY
import numpy as np

import matplotlib as mpl
# Prevent tests from trying to create UI windows
mpl.use('Agg')
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.layout_engine import (
    LayoutEngine, PlaceHolderLayoutEngine, TightLayoutEngine, ConstrainedLayoutEngine
)
# Import the modules containing the functions to be patched
import matplotlib._constrained_layout as cl_module
import matplotlib._tight_layout as tl_module
import matplotlib.layout_engine as le_module

# --- Fixtures ---

@pytest.fixture
def mock_figure():
    """Provides a mock Figure instance."""
    fig = MagicMock(spec=Figure)
    fig.axes = [] # Start with no axes
    fig.dpi = 100.0
    fig._get_renderer = MagicMock()
    fig.subplots_adjust = MagicMock()
    fig.get_size_inches = MagicMock(return_value=(6.0, 4.0)) # Example size
    # Mock methods needed by layout engines
    fig._layout_engine = None # Start without an engine
    return fig

# --- Test LayoutEngine Base Class ---

def test_layout_engine_init():
    engine = LayoutEngine()
    assert engine._params == {}

def test_layout_engine_not_implemented_properties():
    engine = LayoutEngine()
    with pytest.raises(NotImplementedError):
        _ = engine.colorbar_gridspec
    with pytest.raises(NotImplementedError):
        _ = engine.adjust_compatible

def test_layout_engine_not_implemented_methods():
    engine = LayoutEngine()
    with pytest.raises(NotImplementedError):
        engine.set(param=1)
    with pytest.raises(NotImplementedError):
        engine.execute(MagicMock())

def test_layout_engine_get():
    engine = LayoutEngine()
    engine._params = {'a': 1, 'b': 2}
    params_copy = engine.get()
    assert params_copy == {'a': 1, 'b': 2}
    assert params_copy is not engine._params # Ensure it's a copy

# --- Test PlaceHolderLayoutEngine ---

def test_placeholder_layout_engine_init():
    engine = PlaceHolderLayoutEngine(adjust_compatible=True, colorbar_gridspec=False)
    assert engine.adjust_compatible is True
    assert engine.colorbar_gridspec is False
    assert engine._params == {} # Inherited init

def test_placeholder_layout_engine_execute(mock_figure):
    engine = PlaceHolderLayoutEngine(True, False)
    # Execute should do nothing and not raise error
    engine.execute(mock_figure)
    mock_figure.subplots_adjust.assert_not_called() # Ensure no adjustments made

# --- Test TightLayoutEngine ---

def test_tight_layout_engine_init_defaults():
    engine = TightLayoutEngine()
    assert engine.adjust_compatible is True
    assert engine.colorbar_gridspec is True
    assert engine._params['pad'] == 1.08
    assert engine._params['h_pad'] is None # Will default to pad later
    assert engine._params['w_pad'] is None # Will default to pad later
    assert engine._params['rect'] == (0, 0, 1, 1)

def test_tight_layout_engine_init_custom():
    engine = TightLayoutEngine(pad=2.0, h_pad=0.5, w_pad=0.6, rect=(0.1, 0.1, 0.9, 0.9))
    assert engine._params['pad'] == 2.0
    assert engine._params['h_pad'] == 0.5
    assert engine._params['w_pad'] == 0.6
    assert engine._params['rect'] == (0.1, 0.1, 0.9, 0.9)

def test_tight_layout_engine_set():
    engine = TightLayoutEngine()
    engine.set(pad=3.0, w_pad=1.0)
    assert engine._params['pad'] == 3.0
    assert engine._params['w_pad'] == 1.0
    assert engine._params['h_pad'] is None # Unchanged
    assert engine._params['rect'] == (0, 0, 1, 1) # Unchanged

# Patch the functions within the layout_engine module where they are imported/used
@patch.object(le_module, 'get_tight_layout_figure')
@patch.object(le_module, 'get_subplotspec_list')
def test_tight_layout_engine_execute(mock_get_ss_list, mock_get_tight_figure, mock_figure):
    engine = TightLayoutEngine(pad=1.5, rect=(0, 0, 0.9, 0.9))
    mock_renderer = MagicMock()
    # Mock the context manager part of the renderer if needed
    mock_renderer._draw_disabled = MagicMock()
    mock_figure._get_renderer.return_value = mock_renderer
    mock_axes = [MagicMock()]
    mock_figure.axes = mock_axes
    mock_ss_list = [MagicMock()]
    mock_get_ss_list.return_value = mock_ss_list
    # Simulate get_tight_layout_figure returning adjustment kwargs
    mock_get_tight_figure.return_value = {'left': 0.1, 'right': 0.8, 'bottom': 0.1, 'top': 0.9, 'hspace': 0.2, 'wspace': 0.2}

    engine.execute(mock_figure)

    mock_get_ss_list.assert_called_once_with(mock_axes)
    mock_get_tight_figure.assert_called_once_with(
        mock_figure, mock_axes, mock_ss_list, mock_renderer,
        pad=1.5, h_pad=None, w_pad=None, rect=(0, 0, 0.9, 0.9)
    )
    mock_figure.subplots_adjust.assert_called_once_with(left=0.1, right=0.8, bottom=0.1, top=0.9, hspace=0.2, wspace=0.2)

@patch.object(le_module, 'get_tight_layout_figure')
@patch.object(le_module, 'get_subplotspec_list')
def test_tight_layout_engine_execute_no_adjust(mock_get_ss_list, mock_get_tight_figure, mock_figure):
    """Test execute when get_tight_layout_figure returns None."""
    engine = TightLayoutEngine()
    mock_renderer = MagicMock()
    mock_renderer._draw_disabled = MagicMock()
    mock_figure._get_renderer.return_value = mock_renderer
    mock_get_tight_figure.return_value = None # Simulate no adjustment needed

    engine.execute(mock_figure)

    mock_get_tight_figure.assert_called_once()
    mock_figure.subplots_adjust.assert_not_called()

# --- Test ConstrainedLayoutEngine ---

@rc_context({
    'figure.constrained_layout.h_pad': 0.05,
    'figure.constrained_layout.w_pad': 0.06,
    'figure.constrained_layout.hspace': 0.02,
    'figure.constrained_layout.wspace': 0.03,
})
def test_constrained_layout_engine_init_defaults():
    engine = ConstrainedLayoutEngine()
    assert engine.adjust_compatible is False
    assert engine.colorbar_gridspec is False
    assert engine._params['h_pad'] == 0.05
    assert engine._params['w_pad'] == 0.06
    assert engine._params['hspace'] == 0.02
    assert engine._params['wspace'] == 0.03
    assert engine._params['rect'] == (0, 0, 1, 1)
    assert engine._compress is False

@rc_context({
    'figure.constrained_layout.h_pad': 0.05,
    'figure.constrained_layout.w_pad': 0.06,
    'figure.constrained_layout.hspace': 0.02,
    'figure.constrained_layout.wspace': 0.03,
})
def test_constrained_layout_engine_init_custom():
    engine = ConstrainedLayoutEngine(h_pad=0.1, wspace=0.04, rect=(0.1, 0.1, 0.8, 0.8), compress=True)
    assert engine._params['h_pad'] == 0.1 # Custom
    assert engine._params['w_pad'] == 0.06 # Default
    assert engine._params['hspace'] == 0.02 # Default
    assert engine._params['wspace'] == 0.04 # Custom
    assert engine._params['rect'] == (0.1, 0.1, 0.8, 0.8) # Custom
    assert engine._compress is True

def test_constrained_layout_engine_set():
    engine = ConstrainedLayoutEngine()
    engine.set(w_pad=0.1, hspace=0.05)
    assert engine._params['w_pad'] == 0.1
    assert engine._params['hspace'] == 0.05
    # Check others remain default (requires rc_context or mocking rcParams)
    #with rc_context({'figure.constrained_layout.h_pad': 0.05}):
       # assert engine._params['h_pad'] == 0.05

# Patch the function within the layout_engine module where it is imported/used
@patch.object(le_module, 'do_constrained_layout')
def test_constrained_layout_engine_execute(mock_do_constrained, mock_figure):
    mock_figure.get_size_inches.return_value = (10.0, 5.0) # width=10, height=5
    engine = ConstrainedLayoutEngine(w_pad=0.2, h_pad=0.1, wspace=0.05, hspace=0.06,
                                     rect=(0.1, 0.1, 0.8, 0.8), compress=True)

    engine.execute(mock_figure)

    expected_w_pad_relative = 0.2 / 10.0
    expected_h_pad_relative = 0.1 / 5.0

    mock_do_constrained.assert_called_once_with(
        mock_figure,
        w_pad=expected_w_pad_relative,
        h_pad=expected_h_pad_relative,
        wspace=0.05,
        hspace=0.06,
        rect=(0.1, 0.1, 0.8, 0.8),
        compress=True
    )
