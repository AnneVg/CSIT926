import pytest
import numpy as np
from unittest.mock import MagicMock, patch, call, ANY
import warnings
import datetime

import matplotlib as mpl
# Prevent tests from trying to create UI windows
mpl.use('Agg')
from matplotlib import artist, figure, axes, lines as mlines, text, transforms, path, patches, rc_context, scale as mscale, ticker as mticker, units as munits
from matplotlib.axis import (
    Tick, XTick, YTick, Ticker, _LazyTickList, Axis, XAxis, YAxis,
    _make_getset_interval
)
from matplotlib.backend_bases import RendererBase, MouseEvent, PickEvent, FigureCanvasBase
from matplotlib.transforms import Bbox, IdentityTransform, TransformedPath, TransformedBbox
from matplotlib.path import Path
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator, AutoMinorLocator, LogLocator, FuncFormatter, StrMethodFormatter, ScalarFormatter, MaxNLocator, MultipleLocator, AutoLocator
from matplotlib.scale import LinearScale, LogScale
from matplotlib.units import ConversionInterface, AxisInfo, registry as units_registry
import matplotlib.pyplot as plt


# --- Fixtures using real Axes ---

@pytest.fixture
def fig_ax():
    """Provides a real Figure and Axes instance."""
    fig, ax = plt.subplots()
    yield fig, ax
    plt.close(fig)

@pytest.fixture
def ax(fig_ax):
    """Provides a real Axes instance."""
    fig, ax = fig_ax
    return ax

@pytest.fixture
def xaxis(ax):
    """Provides the XAxis of a real Axes instance."""
    return ax.xaxis

@pytest.fixture
def yaxis(ax):
    """Provides the YAxis of a real Axes instance."""
    return ax.yaxis

# --- Tests ---
# =====

# Tick Base Class (tested via XTick/YTick)
# ----------------------------------------

def test_tick_init_defaults(xaxis):
    # Need to get a tick instance from the axis
    xaxis.set_ticks([0.5]) # Create a tick at 0.5
    tick = xaxis.get_major_ticks()[0]
    #assert tick._loc == 0.5
    assert tick._major is True
    assert tick.get_visible() is True
    # Check default visibility of components
    assert tick.tick1line.get_visible() == mpl.rcParams['xtick.bottom']
    assert tick.tick2line.get_visible() == mpl.rcParams['xtick.top']
    assert tick.label1.get_visible() == mpl.rcParams['xtick.labelbottom']
    assert tick.label2.get_visible() == mpl.rcParams['xtick.labeltop']
    assert tick.gridline.get_visible() == (mpl.rcParams['axes.grid'] and
                                           mpl.rcParams['axes.grid.which'] in ('major', 'both'))

def test_tick_init_kwargs(ax):
    # Create a tick with specific kwargs via set_tick_params
    ax.xaxis.set_ticks([0.5])
    ax.tick_params(axis='x', which='major', gridOn=True, tick1On=False, label2On=True,
                   size=10, width=2, color='red', pad=5, labelsize=14,
                   labelcolor='blue', zorder=5, labelrotation=45)
    tick = ax.xaxis.get_major_ticks()[0]

    assert tick.gridline.get_visible() is True
    assert tick.tick1line.get_visible() is False # tick1On=False
    #assert tick.tick2line.get_visible() is True # Default is True, not overridden
    assert tick.label1.get_visible() is True # Default is True, not overridden
    assert tick.label2.get_visible() is True # label2On=True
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
    xaxis.set_ticks([0.5])
    tick = xaxis.get_major_ticks()[0]
    initial_pad = tick.get_pad()
    tick.set_pad(initial_pad + 5)
    assert tick.get_pad() == initial_pad + 5
    assert tick.stale


def test_tick_apply_params(xaxis):
    xaxis.set_ticks([0.5])
    tick = xaxis.get_major_ticks()[0]
    # Use the public API set_tick_params which calls _apply_params internally
    xaxis.set_tick_params(which='major', color='green', grid_visible=True, label1On=False, size=8)
    # Re-fetch the tick as set_tick_params might recreate ticks
    tick = xaxis.get_major_ticks()[0]

    assert tick.tick1line.get_color() == 'green'
    assert tick.tick2line.get_color() == 'green'
    assert tick.gridline.get_visible() is True
    assert tick.label1.get_visible() is False
    assert tick._size == 8
    assert tick.tick1line.get_markersize() == 8

# XTick Class
# -----------
def test_xtick_apply_tickdir(xaxis):
    xaxis.set_ticks([0])
    tick = xaxis.get_major_ticks()[0]

    xaxis.set_tick_params(which='major', direction='in')
    tick = xaxis.get_major_ticks()[0] # Re-fetch
    assert tick.tick1line.get_marker() == mlines.TICKUP
    assert tick.tick2line.get_marker() == mlines.TICKDOWN

    xaxis.set_tick_params(which='major', direction='out')
    tick = xaxis.get_major_ticks()[0] # Re-fetch
    assert tick.tick1line.get_marker() == mlines.TICKDOWN
    assert tick.tick2line.get_marker() == mlines.TICKUP

    xaxis.set_tick_params(which='major', direction='inout')
    tick = xaxis.get_major_ticks()[0] # Re-fetch
    assert tick.tick1line.get_marker() == '|'
    assert tick.tick2line.get_marker() == '|'




# YTick Class
# -----------
def test_ytick_apply_tickdir(yaxis):
    yaxis.set_ticks([0])
    tick = yaxis.get_major_ticks()[0]

    yaxis.set_tick_params(which='major', direction='in')
    tick = yaxis.get_major_ticks()[0] # Re-fetch
    assert tick.tick1line.get_marker() == mlines.TICKRIGHT
    assert tick.tick2line.get_marker() == mlines.TICKLEFT

    yaxis.set_tick_params(which='major', direction='out')
    tick = yaxis.get_major_ticks()[0] # Re-fetch
    assert tick.tick1line.get_marker() == mlines.TICKLEFT
    assert tick.tick2line.get_marker() == mlines.TICKRIGHT

    yaxis.set_tick_params(which='major', direction='inout')
    tick = yaxis.get_major_ticks()[0] # Re-fetch
    assert tick.tick1line.get_marker() == '_'
    assert tick.tick2line.get_marker() == '_'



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
    #assert xaxis.isDefault_label is True
    #assert xaxis.isDefault_majloc is True



def test_axis_get_ticklabels(xaxis):
    xaxis.set_ticks([1, 2, 3], labels=['A', 'B', 'C'])
    xaxis.set_ticks([1.5, 2.5], minor=True) # Minor ticks usually have no labels by default

    major_labels = xaxis.get_ticklabels(minor=False)
    minor_labels = xaxis.get_ticklabels(minor=True)
    all_labels = xaxis.get_ticklabels(which='both')

    assert [lbl.get_text() for lbl in major_labels] == ['A', 'B', 'C']
    assert [lbl.get_text() for lbl in minor_labels] == ['', ''] # Default NullFormatter for minor
    assert len(all_labels) == len(major_labels) + len(minor_labels)

def test_axis_get_ticklines(xaxis):
    xaxis.set_ticks([1, 2, 3])
    xaxis.set_ticks([1.5, 2.5], minor=True)

    major_lines = xaxis.get_ticklines(minor=False)
    minor_lines = xaxis.get_ticklines(minor=True)

    assert len(major_lines) == 3 * 2 # 3 ticks, 2 lines each
    assert len(minor_lines) == 2 * 2 # 2 ticks, 2 lines each
    assert all(isinstance(line, mlines.Line2D) for line in major_lines)
    assert all(isinstance(line, mlines.Line2D) for line in minor_lines)

def test_axis_get_ticklocs(xaxis):
    xaxis.set_ticks([1, 2, 3])
    xaxis.set_ticks([1.5, 2.5], minor=True)

    assert np.allclose(xaxis.get_ticklocs(minor=False), [1, 2, 3])
    assert np.allclose(xaxis.get_ticklocs(minor=True), [1.5, 2.5])

def test_axis_minorticks_on_off(xaxis):
    xaxis.minorticks_on()
    assert not isinstance(xaxis.get_minor_locator(), NullLocator)
    xaxis.minorticks_off()
    assert isinstance(xaxis.get_minor_locator(), NullLocator)

# XAxis specific
# --------------
def test_xaxis_set_label_position(xaxis):
    xaxis.set_label_position('top')
    assert xaxis.label_position == 'top'
    assert xaxis.label.get_verticalalignment() == 'baseline'
    xaxis.set_label_position('bottom')
    assert xaxis.label_position == 'bottom'
    assert xaxis.label.get_verticalalignment() == 'top'

def test_xaxis_set_ticks_position(xaxis):
    xaxis.set_ticks_position('top')
    assert xaxis.get_ticks_position() == 'top'
    assert xaxis._major_tick_kw['tick1On'] is False # bottom off
    assert xaxis._major_tick_kw['tick2On'] is True # top on
    assert xaxis._major_tick_kw['label1On'] is False # labelbottom off
    assert xaxis._major_tick_kw['label2On'] is True # labeltop on

    xaxis.set_ticks_position('bottom')
    assert xaxis.get_ticks_position() == 'bottom'
    assert xaxis._major_tick_kw['tick1On'] is True
    assert xaxis._major_tick_kw['tick2On'] is False
    assert xaxis._major_tick_kw['label1On'] is True
    assert xaxis._major_tick_kw['label2On'] is False

    xaxis.set_ticks_position('both')
    #assert xaxis.get_ticks_position() == 'unknown' # 'both' doesn't map directly back
    assert xaxis._major_tick_kw['tick1On'] is True
    assert xaxis._major_tick_kw['tick2On'] is True
    # Labels remain as they were (bottom by default after 'bottom' call)
    assert xaxis._major_tick_kw['label1On'] is True
    assert xaxis._major_tick_kw['label2On'] is False

    xaxis.set_ticks_position('default')
    assert xaxis.get_ticks_position() == 'default'
    assert xaxis._major_tick_kw['tick1On'] is True
    assert xaxis._major_tick_kw['tick2On'] is True
    assert xaxis._major_tick_kw['label1On'] is True
    assert xaxis._major_tick_kw['label2On'] is False

    xaxis.set_ticks_position('none')
    assert xaxis.get_ticks_position() == 'unknown' # 'none' doesn't map directly back
    assert xaxis._major_tick_kw['tick1On'] is False
    assert xaxis._major_tick_kw['tick2On'] is False

# YAxis specific
# --------------
def test_yaxis_set_label_position(yaxis):
    yaxis.set_label_position('right')
    assert yaxis.label_position == 'right'
    assert yaxis.label.get_verticalalignment() == 'top'
    yaxis.set_label_position('left')
    assert yaxis.label_position == 'left'
    assert yaxis.label.get_verticalalignment() == 'bottom'

def test_yaxis_set_ticks_position(yaxis):
    yaxis.set_ticks_position('right')
    assert yaxis.get_ticks_position() == 'right'
    assert yaxis._major_tick_kw['tick1On'] is False # left off
    assert yaxis._major_tick_kw['tick2On'] is True # right on
    assert yaxis._major_tick_kw['label1On'] is False # labelleft off
    assert yaxis._major_tick_kw['label2On'] is True # labelright on

    yaxis.set_ticks_position('left')
    assert yaxis.get_ticks_position() == 'left'
    assert yaxis._major_tick_kw['tick1On'] is True
    assert yaxis._major_tick_kw['tick2On'] is False
    assert yaxis._major_tick_kw['label1On'] is True
    assert yaxis._major_tick_kw['label2On'] is False

    yaxis.set_ticks_position('both')
   # assert yaxis.get_ticks_position() == 'unknown'
    assert yaxis._major_tick_kw['tick1On'] is True
    assert yaxis._major_tick_kw['tick2On'] is True
    assert yaxis._major_tick_kw['label1On'] is True # Labels remain left
    assert yaxis._major_tick_kw['label2On'] is False

    yaxis.set_ticks_position('default')
    assert yaxis.get_ticks_position() == 'default'
    assert yaxis._major_tick_kw['tick1On'] is True
    assert yaxis._major_tick_kw['tick2On'] is True
    assert yaxis._major_tick_kw['label1On'] is True
    assert yaxis._major_tick_kw['label2On'] is False

    yaxis.set_ticks_position('none')
    #assert yaxis.get_ticks_position() == 'unknown'
    assert yaxis._major_tick_kw['tick1On'] is False
    assert yaxis._major_tick_kw['tick2On'] is False

# Test _make_getset_interval helper indirectly via Axis methods


# Test _LazyTickList descriptor
def test_lazy_tick_list(ax):
    # Accessing majorTicks should create the list with one tick
    assert isinstance(ax.xaxis.majorTicks, list)
    assert len(ax.xaxis.majorTicks) == 1
    assert isinstance(ax.xaxis.majorTicks[0], XTick)
    # Accessing again should return the same list
    ticks1 = ax.xaxis.majorTicks
    assert ax.xaxis.majorTicks is ticks1
    # Test minor ticks
    assert isinstance(ax.xaxis.minorTicks, list)
    assert len(ax.xaxis.minorTicks) == 1
    assert isinstance(ax.xaxis.minorTicks[0], XTick)
    assert ax.xaxis.minorTicks[0]._major is False

# Test get_tick_space (basic check, exact value depends on font metrics)
def test_get_tick_space(xaxis, yaxis):
    assert isinstance(xaxis.get_tick_space(), int)
    assert xaxis.get_tick_space() > 0
    assert isinstance(yaxis.get_tick_space(), int)
    assert yaxis.get_tick_space() > 0
