import pytest
import numpy as np
from unittest.mock import MagicMock, patch, call, ANY
import warnings
import sys
from collections import namedtuple
import io
import datetime

import matplotlib as mpl
# Prevent tests from trying to create UI windows
mpl.use('Agg')
from matplotlib import artist, figure, axes, lines, text, transforms, path, patches, rc_context, scale as mscale, ticker as mticker, units as munits
from matplotlib.axis import (
    Tick, XTick, YTick, Ticker, _LazyTickList, Axis, XAxis, YAxis,
    _make_getset_interval
)
from matplotlib.backend_bases import RendererBase, MouseEvent, PickEvent, FigureCanvasBase
from matplotlib.transforms import Bbox, IdentityTransform, TransformedPath, TransformedBbox
from matplotlib.path import Path
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator, AutoMinorLocator, LogLocator, FuncFormatter, StrMethodFormatter, ScalarFormatter, MaxNLocator, MultipleLocator
from matplotlib.scale import LinearScale, LogScale
from matplotlib.units import ConversionInterface, AxisInfo


# Helper Fixtures and Classes
# ===========================

@pytest.fixture
def mock_renderer():
    """Provides a mock RendererBase instance."""
    renderer = MagicMock(spec=RendererBase)
    renderer.dpi = 72
    # Add gc mock with necessary methods
    renderer.gc = MagicMock()
    renderer.gc.set_clip_rectangle = MagicMock()
    renderer.gc.set_clip_path = MagicMock()
    # Mock methods needed for get_tightbbox/draw
    renderer.get_text_width_height_descent = MagicMock(return_value=(10, 12, 2))
    renderer.open_group = MagicMock()
    renderer.close_group = MagicMock()
    return renderer

@pytest.fixture
def mock_figure(mock_renderer):
    """Provides a mock Figure instance with a mock canvas."""
    fig = MagicMock(spec=figure.Figure)
    # Mock the canvas attached to the figure
    fig.canvas = MagicMock(spec=FigureCanvasBase)
    fig.dpi = 100
    fig.dpi_scale_trans = IdentityTransform() # Simple transform
    fig._get_renderer = MagicMock(return_value=mock_renderer)
    fig.figure = fig # Figure points to itself
    fig.get_figure.return_value = fig # For root=True case
    fig._align_label_groups = {'x': MagicMock(), 'y': MagicMock()} # Mock label groups
    fig._align_label_groups['x'].get_siblings.return_value = [] # Default to no siblings
    fig._align_label_groups['y'].get_siblings.return_value = []
    return fig

@pytest.fixture
def mock_axes(mock_figure):
    """Provides a mock Axes instance linked to mock_figure."""
    ax = MagicMock(spec=axes.Axes)
    ax._axis_map = {} # Will be populated by Axis init
    ax.figure = mock_figure
    ax.patch = MagicMock(spec=patches.Rectangle) # Mock axes patch
    ax.transAxes = IdentityTransform() # Simple transform
    ax.transData = IdentityTransform()
    # Mock spines with get_window_extent
    ax.spines = {'left': MagicMock(spec=patches.Patch),
                 'right': MagicMock(spec=patches.Patch),
                 'bottom': MagicMock(spec=patches.Patch),
                 'top': MagicMock(spec=patches.Patch)}
    ax.spines['left'].get_window_extent.return_value = Bbox([[10, 10], [10, 90]])
    ax.spines['right'].get_window_extent.return_value = Bbox([[90, 10], [90, 90]])
    ax.spines['bottom'].get_window_extent.return_value = Bbox([[10, 10], [90, 10]])
    ax.spines['top'].get_window_extent.return_value = Bbox([[10, 90], [90, 90]])
    ax.bbox = Bbox([[10, 10], [90, 90]]) # Example axes bbox in display coords
    # Mock viewLim and dataLim
    ax.viewLim = MagicMock(spec=Bbox)
    ax.viewLim.intervalx = (0., 1.)
    ax.viewLim.intervaly = (0., 1.)
    ax.viewLim.mutatedx.return_value = False
    ax.viewLim.mutatedy.return_value = False
    ax.dataLim = MagicMock(spec=Bbox)
    ax.dataLim.intervalx = (0., 1.)
    ax.dataLim.intervaly = (0., 1.)
    ax.dataLim.minposx = 1e-300 # Default values
    ax.dataLim.minposy = 1e-300
    ax.dataLim.mutatedx.return_value = False
    ax.dataLim.mutatedy.return_value = False
    # Mock shared axes handling
    ax._shared_axes = {'x': MagicMock(), 'y': MagicMock()}
    ax._shared_axes['x'].get_siblings.return_value = [ax]
    ax._shared_axes['y'].get_siblings.return_value = [ax]
    ax._stale_viewlims = {'x': False, 'y': False}
    # Mock methods called by Axis
    ax._process_unit_info = MagicMock()
    ax._validate_converted_limits = lambda lim, conv: lim # Passthrough
    ax.name = 'rectilinear' # For scale checks
    ax._update_transScale = MagicMock()
    ax.autoscale_view = MagicMock()
    ax.callbacks = MagicMock() # Mock callbacks registry
    mock_figure.axes = [ax] # Link back
    # Mock transform methods needed by Ticks
    # Store specific transform instances to ensure `is` checks pass in tests
    _xaxis_tick1_trans = IdentityTransform()
    _xaxis_tick2_trans = IdentityTransform()
    _xaxis_grid_trans = IdentityTransform()
    _yaxis_tick1_trans = IdentityTransform()
    _yaxis_tick2_trans = IdentityTransform()
    _yaxis_grid_trans = IdentityTransform()
    _xaxis_text1_trans = IdentityTransform()
    _xaxis_text2_trans = IdentityTransform()
    _yaxis_text1_trans = IdentityTransform()
    _yaxis_text2_trans = IdentityTransform()

    def mock_get_xaxis_transform(which='grid'): # Default is 'grid' in real code
        if which == 'tick1': return _xaxis_tick1_trans
        if which == 'tick2': return _xaxis_tick2_trans
        if which == 'grid': return _xaxis_grid_trans
        # Allow passthrough for other potential 'which' values if needed,
        # returning a default or raising error if strictness is required.
        # For now, assume only these three are used by the tested code.
        # If other values like None are passed, this mock might need adjustment.
        return _xaxis_grid_trans # Default fallback

    def mock_get_yaxis_transform(which='grid'):
        if which == 'tick1': return _yaxis_tick1_trans
        if which == 'tick2': return _yaxis_tick2_trans
        if which == 'grid': return _yaxis_grid_trans
        return _yaxis_grid_trans # Default fallback

    ax.get_xaxis_transform = MagicMock(side_effect=mock_get_xaxis_transform)
    ax.get_yaxis_transform = MagicMock(side_effect=mock_get_yaxis_transform)
    # Text transforms return tuples, so return_value is fine here,
    # but use the stored instances for consistency.
    ax.get_xaxis_text1_transform = MagicMock(return_value=(_xaxis_text1_trans, 'top', 'center'))
    ax.get_xaxis_text2_transform = MagicMock(return_value=(_xaxis_text2_trans, 'bottom', 'center'))
    ax.get_yaxis_text1_transform = MagicMock(return_value=(_yaxis_text1_trans, 'center', 'right'))
    ax.get_yaxis_text2_transform = MagicMock(return_value=(_yaxis_text2_trans, 'center', 'left'))
    return ax

@pytest.fixture
def xaxis(mock_axes):
    """Provides an XAxis instance attached to mock_axes."""
    # Need to manually add to _axis_map as Axes.__init__ normally does this
    axis = XAxis(mock_axes, clear=False) # Prevent clear wiping mocks
    mock_axes._axis_map['x'] = axis
    axis._set_scale('linear') # Explicitly set scale after init
    axis.reset_ticks() # Initialize ticks after scale is set
    return axis

@pytest.fixture
def yaxis(mock_axes):
    """Provides a YAxis instance attached to mock_axes."""
    axis = YAxis(mock_axes, clear=False) # Prevent clear wiping mocks
    mock_axes._axis_map['y'] = axis
    axis._set_scale('linear') # Explicitly set scale after init
    axis.reset_ticks() # Initialize ticks after scale is set
    return axis


# Tests
# =====

# Tick Base Class (tested via XTick/YTick)
# ----------------------------------------

    tick = XTick(xaxis.axes, 0.5) # Use XTick for concrete class
    assert tick._loc == 0.5
    assert tick._major is True
    assert tick.get_visible() is True
    # Check default visibility of components
    assert tick.tick1line.get_visible() is True
    assert tick.tick2line.get_visible() is True
    assert tick.label1.get_visible() is True
    assert tick.label2.get_visible() is False
    assert tick.gridline.get_visible() == mpl.rcParams['axes.grid'] # Depends on rcParams

def test_tick_init_kwargs(xaxis):
    tick = XTick(xaxis.axes, 0.5, gridOn=True, tick1On=False, label2On=True,
                 size=10, width=2, color='red', pad=5, labelsize=14,
                 labelcolor='blue', zorder=5, labelrotation=45)
    assert tick.gridline.get_visible() is True
    assert tick.tick1line.get_visible() is False
    assert tick.tick2line.get_visible() is True # Default is True
    assert tick.label1.get_visible() is True # Default is True
    assert tick.label2.get_visible() is True
    assert tick._size == 10
    assert tick._width == 2
    assert tick.tick1line.get_color() == 'red'
    assert tick._base_pad == 5
    assert tick.label1.get_fontsize() == 14
    assert tick.label1.get_color() == 'blue'
    assert tick.label2.get_fontsize() == 14
    assert tick.label2.get_color() == 'blue'
    assert tick._zorder == 5
    assert tick._labelrotation == ('default', 45)

def test_tick_set_pad(xaxis):
    tick = XTick(xaxis.axes, 0.5)
    initial_pad = tick.get_pad()
    tick.set_pad(initial_pad + 5)
    assert tick.get_pad() == initial_pad + 5
    assert tick.stale

def test_tick_get_loc(xaxis):
    tick = XTick(xaxis.axes, 1.23)
    assert tick.get_loc() == 1.23

def test_tick_apply_params(xaxis):
    tick = XTick(xaxis.axes, 0.5)
    tick._apply_params(color='green', gridOn=True, label1On=False, size=8)
    assert tick.tick1line.get_color() == 'green'
    assert tick.tick2line.get_color() == 'green'
    assert tick.gridline.get_visible() is True
    assert tick.label1.get_visible() is False
    assert tick._size == 8
    assert tick.tick1line.get_markersize() == 8

# XTick Class
# -----------
def test_xtick_apply_tickdir(xaxis):
    tick = XTick(xaxis.axes, 0)
    tick._apply_tickdir('in')
    assert tick.tick1line.get_marker() == mlines.TICKUP
    assert tick.tick2line.get_marker() == mlines.TICKDOWN
    tick._apply_tickdir('out')
    assert tick.tick1line.get_marker() == mlines.TICKDOWN
    assert tick.tick2line.get_marker() == mlines.TICKUP
    tick._apply_tickdir('inout')
    assert tick.tick1line.get_marker() == '|'
    assert tick.tick2line.get_marker() == '|'

def test_xtick_update_position(xaxis):
    tick = XTick(xaxis.axes, 0)
    tick.update_position(1.5)
    assert tick._loc == 1.5
    np.testing.assert_array_equal(tick.tick1line.get_xdata(), [1.5])
    np.testing.assert_array_equal(tick.tick2line.get_xdata(), [1.5])
    np.testing.assert_array_equal(tick.gridline.get_xdata(), [1.5, 1.5]) # Grid line xdata
    assert tick.label1.get_position()[0] == 1.5
    assert tick.label2.get_position()[0] == 1.5
    assert tick.stale

def test_xtick_get_view_interval(xaxis):
    xaxis.axes.viewLim.intervalx = (10, 20)
    tick = XTick(xaxis.axes, 15)
    assert tick.get_view_interval() == (10, 20)

# YTick Class
# -----------
def test_ytick_apply_tickdir(yaxis):
    tick = YTick(yaxis.axes, 0)
    tick._apply_tickdir('in')
    assert tick.tick1line.get_marker() == mlines.TICKRIGHT
    assert tick.tick2line.get_marker() == mlines.TICKLEFT
    tick._apply_tickdir('out')
    assert tick.tick1line.get_marker() == mlines.TICKLEFT
    assert tick.tick2line.get_marker() == mlines.TICKRIGHT
    tick._apply_tickdir('inout')
    assert tick.tick1line.get_marker() == '_'
    assert tick.tick2line.get_marker() == '_'

def test_ytick_update_position(yaxis):
    tick = YTick(yaxis.axes, 0)
    tick.update_position(2.5)
    assert tick._loc == 2.5
    np.testing.assert_array_equal(tick.tick1line.get_ydata(), [2.5])
    np.testing.assert_array_equal(tick.tick2line.get_ydata(), [2.5])
    np.testing.assert_array_equal(tick.gridline.get_ydata(), [2.5, 2.5]) # Grid line ydata
    assert tick.label1.get_position()[1] == 2.5
    assert tick.label2.get_position()[1] == 2.5
    assert tick.stale

def test_ytick_get_view_interval(yaxis):
    yaxis.axes.viewLim.intervaly = (30, 40)
    tick = YTick(yaxis.axes, 35)
    assert tick.get_view_interval() == (30, 40)

# Ticker Class
# ------------
def test_ticker_init():
    ticker = Ticker()
    assert ticker.locator is None
    assert ticker.formatter is None
    assert ticker._locator_is_default is True
    assert ticker._formatter_is_default is True

def test_ticker_locator_setter():
    ticker = Ticker()
    locator = mticker.MaxNLocator()
    ticker.locator = locator
    assert ticker.locator is locator
    with pytest.raises(TypeError):
        ticker.locator = "not a locator"

def test_ticker_formatter_setter():
    ticker = Ticker()
    formatter = mticker.ScalarFormatter()
    ticker.formatter = formatter
    assert ticker.formatter is formatter
    with pytest.raises(TypeError):
        ticker.formatter = "not a formatter"

# Axis Base Class (tested via XAxis/YAxis)
# ----------------------------------------

def test_axis_clear(xaxis):
    # Modify some properties
    xaxis.set_label_text("Test Label")
    xaxis.set_units("inches")
    xaxis.set_major_locator(mticker.NullLocator())
    xaxis.isDefault_label = False
    xaxis.isDefault_majloc = False
    # Clear
    xaxis.clear()
    # Check defaults restored
    assert xaxis.get_label_text() == ""
    assert xaxis.get_units() is None
    assert xaxis._converter is None
    assert isinstance(xaxis.get_major_locator(), mticker.AutoLocator) # Default for linear
    assert isinstance(xaxis.get_major_formatter(), mticker.ScalarFormatter)
    assert xaxis.isDefault_label is True
    assert xaxis.isDefault_majloc is True

def test_axis_units(xaxis):
    assert not xaxis.have_units()
    # Test setting units via update_units with basic data
    assert xaxis.update_units([1, 2, 3]) is False # No converter for basic list
    assert not xaxis.have_units()
    # Test with datetime
    dates = [datetime.datetime(2023, 1, 1), datetime.datetime(2023, 1, 2)]
    assert xaxis.update_units(dates) is True
    assert xaxis.have_units()
    assert isinstance(xaxis.get_converter(), munits.registry[datetime.datetime])
    assert xaxis.get_units() is not None # Default units should be set

def test_axis_set_explicit_converter(xaxis):
    class MyConverter(ConversionInterface):
        pass
    my_converter = MyConverter()
    xaxis.set_converter(my_converter)
    assert xaxis.get_converter() is my_converter
    assert xaxis._converter_is_explicit is True
    # Try setting another one (should fail)
    with pytest.raises(RuntimeError, match="explicit converter set"):
        xaxis.set_converter(MyConverter())
    # Try update_units (should use explicit converter)
    # Need to mock the converter methods for update_units to work
    my_converter.convert = MagicMock(side_effect=lambda x, u, a: np.asarray(x))
    my_converter.default_units = MagicMock(return_value=None)
    my_converter.axisinfo = MagicMock(return_value=None)
    assert xaxis.update_units([1, 2]) is True # Uses explicit converter


    # Test enabling major grid with kwargs
    xaxis.grid(True, which='major', color='r', linestyle='--')
    assert xaxis._major_tick_kw['gridOn'] is True
    assert xaxis._major_tick_kw['grid_color'] == 'r'
    assert xaxis._major_tick_kw['grid_linestyle'] == '--'
    # Check a tick's gridline (need to trigger tick creation)
    xaxis.get_major_ticks(1) # Ensure at least one tick exists
    assert xaxis.majorTicks[0].gridline.get_visible() is True
    assert xaxis.majorTicks[0].gridline.get_color() == 'r'

    # Test toggling minor grid
    initial_minor_grid = xaxis._minor_tick_kw.get('gridOn', False)
    xaxis.grid(None, which='minor') # Toggle
    assert xaxis._minor_tick_kw['gridOn'] is not initial_minor_grid
    xaxis.grid(None, which='minor') # Toggle back
    assert xaxis._minor_tick_kw['gridOn'] is initial_minor_grid

    # Test disabling both with kwargs (should warn and enable)
    with pytest.warns(UserWarning, match="First parameter to grid() is false"):
        xaxis.grid(False, which='both', linewidth=2)
    assert xaxis._major_tick_kw['gridOn'] is True
    assert xaxis._minor_tick_kw['gridOn'] is True
    assert xaxis._major_tick_kw['grid_linewidth'] == 2
    assert xaxis._minor_tick_kw['grid_linewidth'] == 2


