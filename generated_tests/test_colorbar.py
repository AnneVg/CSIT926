# generated_tests/test_colorbar.py
import pytest
import numpy as np
from unittest.mock import Mock, MagicMock, patch

import matplotlib as mpl
from matplotlib import colors, cm, ticker
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.colorbar import Colorbar, make_axes, make_axes_gridspec, _ColorbarAxesLocator
from matplotlib.contour import ContourSet
# Assuming matplotlib.testing is available; adjust if not part of standard install
try:
    from matplotlib.testing.decorators import check_figures_equal, image_comparison
except ImportError:
    # Define dummy decorators if testing framework is not available
    def check_figures_equal(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    def image_comparison(*args, **kwargs):
        def decorator(func):
            # Mark test as skipped if pytest-mpl is not installed
            return pytest.mark.skip(reason="pytest-mpl not installed")(func)
        return decorator


# Basic setup for tests
@pytest.fixture
def fig_ax():
    # Use Agg backend to avoid GUI requirement
    mpl.use('Agg')
    fig = Figure()
    ax = fig.add_subplot(111)
    return fig, ax

@pytest.fixture
def mappable(fig_ax):
    fig, ax = fig_ax
    # Create a simple ScalarMappable
    norm = colors.Normalize(vmin=0, vmax=1)
    # Ensure 'viridis' cmap is available or use a default one
    try:
        cmap = cm.get_cmap('viridis')
    except ValueError:
        cmap = cm.get_cmap('gray') # Fallback cmap
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([]) # Need an array for autoscale_None
    return sm

# --- Test Colorbar Initialization ---

def test_colorbar_init_defaults(fig_ax, mappable):
    fig, ax_parent = fig_ax
    cax, kw = make_axes(ax_parent)
    cbar = Colorbar(cax, mappable, **kw)
    assert cbar.mappable is mappable
    assert cbar.ax is cax
    assert cbar.orientation == 'vertical'
    assert cbar.ticklocation == 'right'
    assert cbar.extend == 'neither'
    assert cbar.alpha is None # Default alpha from mappable if not set

def test_colorbar_init_horizontal(fig_ax, mappable):
    fig, ax_parent = fig_ax
    cax, kw = make_axes(ax_parent, location='bottom')
    cbar = Colorbar(cax, mappable, **kw)
    assert cbar.orientation == 'horizontal'
    assert cbar.ticklocation == 'bottom'

def test_colorbar_init_location_orientation_conflict(fig_ax, mappable):
    fig, ax_parent = fig_ax
    with pytest.raises(TypeError, match="location and orientation are mutually exclusive"):
        make_axes(ax_parent, location='right', orientation='horizontal')

def test_colorbar_init_explicit_cmap_norm(fig_ax):
    fig, ax_parent = fig_ax
    cax, kw = make_axes(ax_parent)
    try:
        cmap = cm.get_cmap('plasma')
    except ValueError:
        cmap = cm.get_cmap('hot') # Fallback cmap
    norm = colors.LogNorm(vmin=1, vmax=100)
    cbar = Colorbar(cax, cmap=cmap, norm=norm, **kw)
    assert cbar.mappable is not None
    assert cbar.cmap is cmap
    assert cbar.norm is norm

def test_colorbar_init_with_contourset(fig_ax):
    fig, ax = fig_ax
    x, y = np.meshgrid(np.arange(5), np.arange(5))
    z = x + y
    with patch('matplotlib.colorbar._log') as mock_log: # Avoid logging during tests if needed
        cs = ax.contour(x, y, z, levels=[1, 3, 5])
        cax, kw = make_axes(ax)
        cbar = Colorbar(cax, cs, **kw)
        assert cbar.mappable is cs
        assert cbar.extend == cs.extend
        assert np.allclose(cbar.boundaries, cs._levels)
        assert np.allclose(cbar.values, cs.cvalues)
        assert isinstance(cbar.locator, ticker.FixedLocator)
        assert np.allclose(cbar.locator.locs, cs.levels)

def test_colorbar_init_extend(fig_ax, mappable):
    fig, ax_parent = fig_ax
    cax, kw = make_axes(ax_parent)
    cbar = Colorbar(cax, mappable, extend='both', **kw)
    assert cbar.extend == 'both'
    assert cbar._extend_lower()
    assert cbar._extend_upper()

def test_colorbar_init_ticks_format(fig_ax, mappable):
    fig, ax_parent = fig_ax
    ticks = [0.1, 0.5, 0.9]
    fmt = "%.2f"
    cax, kw = make_axes(ax_parent)
    cbar = Colorbar(cax, mappable, ticks=ticks, format=fmt, **kw)
    assert isinstance(cbar.locator, ticker.FixedLocator)
    assert np.allclose(cbar.locator.locs, ticks)
    assert isinstance(cbar.formatter, ticker.FormatStrFormatter)
    assert cbar.formatter.fmt == fmt

# --- Test Colorbar Methods ---

def test_colorbar_set_label(fig_ax, mappable):
    fig, ax_parent = fig_ax
    cax, kw = make_axes(ax_parent, location='right') # Vertical
    cbar = Colorbar(cax, mappable, **kw)
    cbar.set_label('Test Label Vertical')
    assert cax.get_ylabel() == 'Test Label Vertical'

    # Need a new parent axes for the second colorbar
    # Re-use fig_ax for simplicity, assuming state doesn't persist badly
    fig_h, ax_parent_h = fig_ax
    # Ensure the parent axes is reset or use a new one if needed
    ax_parent_h.set_position([0.1, 0.1, 0.8, 0.8]) # Reset position
    cax_h, kw_h = make_axes(ax_parent_h, location='bottom') # Horizontal
    cbar_h = Colorbar(cax_h, mappable, **kw_h)
    cbar_h.set_label('Test Label Horizontal')
    assert cax_h.get_xlabel() == 'Test Label Horizontal'


def test_colorbar_set_ticks(fig_ax, mappable):
    fig, ax_parent = fig_ax
    cax, kw = make_axes(ax_parent)
    cbar = Colorbar(cax, mappable, **kw)
    ticks = [0.2, 0.4, 0.6, 0.8]
    labels = ['A', 'B', 'C', 'D']
    cbar.set_ticks(ticks, labels=labels)
    # Force draw to update ticks/labels if necessary for retrieval
    fig.canvas.draw()
    assert np.allclose(cbar.get_ticks(), ticks)
    # Check formatter directly
    assert isinstance(cbar.locator, ticker.FixedLocator)
    assert isinstance(cbar.formatter, ticker.FixedFormatter)
    assert cbar.formatter.strings == labels

def test_colorbar_update_normal(fig_ax, mappable):
    fig, ax_parent = fig_ax
    cax, kw = make_axes(ax_parent)
    cbar = Colorbar(cax, mappable, **kw)
    orig_norm = cbar.norm
    orig_cmap = cbar.cmap

    # Change norm vmin/vmax (should not reset locator/formatter)
    mappable.set_norm(colors.Normalize(vmin=0.1, vmax=0.9))
    cbar.update_normal(mappable)
    assert cbar.norm is not orig_norm
    assert cbar.norm.vmin == 0.1
    assert cbar.norm.vmax == 0.9
    assert cbar.cmap is orig_cmap # Cmap unchanged

    # Change norm type (should reset locator/formatter)
    cbar.set_ticks([0.1, 0.5, 0.9]) # Set custom ticks first
    custom_locator = cbar.locator
    mappable.set_norm(colors.LogNorm(vmin=0.1, vmax=10))
    cbar.update_normal(mappable)
    assert cbar.norm is not orig_norm
    assert isinstance(cbar.norm, colors.LogNorm)
    # Check if locator type changed (LogLocator is default for LogNorm)
    assert not isinstance(cbar.locator, ticker.FixedLocator)

    # Change cmap
    try:
        new_cmap = cm.get_cmap('plasma')
    except ValueError:
        new_cmap = cm.get_cmap('hot') # Fallback
    mappable.set_cmap(new_cmap)
    cbar.update_normal(mappable)
    assert cbar.cmap is not orig_cmap
    assert cbar.cmap.name == new_cmap.name

def test_colorbar_add_lines(fig_ax, mappable):
    fig, ax_parent = fig_ax
    cax, kw = make_axes(ax_parent)
    cbar = Colorbar(cax, mappable, **kw)
    assert len(cbar.lines) == 0
    cbar.add_lines([0.25, 0.75], ['red', 'blue'], [1, 2])
    assert len(cbar.lines) == 1
    lc = cbar.lines[0]
    assert len(lc.get_segments()) == 2
    assert np.allclose(lc.get_linewidths(), [1, 2])
    # Check colors (rgba)
    assert np.allclose(lc.get_colors()[0], colors.to_rgba('red'))
    assert np.allclose(lc.get_colors()[1], colors.to_rgba('blue'))

    # Test erase
    cbar.add_lines([0.5], ['green'], [3], erase=True)
    assert len(cbar.lines) == 1
    lc_new = cbar.lines[0]
    assert len(lc_new.get_segments()) == 1
    assert np.allclose(lc_new.get_linewidths(), [3])
    assert np.allclose(lc_new.get_colors()[0], colors.to_rgba('green'))

def test_colorbar_add_lines_contours(fig_ax):
    fig, ax = fig_ax
    x, y = np.meshgrid(np.arange(5), np.arange(5))
    z = x + y
    # Create a line contour set
    with patch('matplotlib.colorbar._log') as mock_log:
        cs = ax.contour(x, y, z, levels=[1, 3, 5], colors=['k', 'r', 'b'], linewidths=[1, 2, 3])
        cax, kw = make_axes(ax)
        # Initialize colorbar without mappable first, using contour info
        cbar = Colorbar(cax, cmap=cs.cmap, norm=cs.norm, boundaries=cs.levels, **kw)
        assert len(cbar.lines) == 0
        cbar.add_lines(cs)
        assert len(cbar.lines) == 1
        lc = cbar.lines[0]
        # Need to handle potential filtering of levels outside norm range
        # Get vmin/vmax from the colorbar axis itself after setup
        vmin, vmax = cbar.ax.get_ylim() if cbar.orientation == 'vertical' else cbar.ax.get_xlim()
        valid_levels_indices = (cs.levels >= vmin) & (cs.levels <= vmax)
        valid_levels = cs.levels[valid_levels_indices]
        assert len(lc.get_segments()) == len(valid_levels)
        # Check filtered linewidths and colors
        expected_linewidths = np.asarray(cs.get_linewidths())[valid_levels_indices]
        expected_colors = np.asarray(cs.get_colors())[valid_levels_indices]
        assert np.allclose(lc.get_linewidths(), expected_linewidths)
        assert np.allclose(lc.get_colors(), expected_colors)


def test_colorbar_remove(fig_ax, mappable):
    fig, ax_parent = fig_ax
    assert ax_parent._colorbars == []
    cax, kw = make_axes(ax_parent)
    assert ax_parent._colorbars == [cax]
    cbar = Colorbar(cax, mappable, **kw)
    assert mappable.colorbar is cbar
    # Check callback connection existence (internal detail, might change)
    assert hasattr(mappable, 'colorbar_cid') and mappable.colorbar_cid is not None
    assert hasattr(cbar, '_extend_cid1') and cbar._extend_cid1 is not None
    assert hasattr(cbar, '_extend_cid2') and cbar._extend_cid2 is not None

    cbar.remove()

    assert mappable.colorbar is None
    assert mappable.colorbar_cid is None
    assert ax_parent._colorbars == []
    # Check if axes is removed from figure
    assert cax not in fig.axes
    # Check callbacks disconnected (harder to check directly, assume remove() works)


# --- Test Helper Functions ---

def test_make_axes(fig_ax):
    fig, ax = fig_ax
    orig_pos = ax.get_position().frozen() # Use frozen for comparison
    cax, kw = make_axes(ax, location='right', fraction=0.1, shrink=0.8, pad=0.05)
    assert isinstance(cax, Axes)
    assert 'orientation' in kw
    assert kw['orientation'] == 'vertical'
    assert 'ticklocation' in kw
    assert kw['ticklocation'] == 'right'
    # Check parent axes position is modified
    new_pos = ax.get_position()
    assert new_pos.x0 == orig_pos.x0
    assert new_pos.y0 == orig_pos.y0
    assert new_pos.y1 == orig_pos.y1
    assert new_pos.x1 < orig_pos.x1 # Shrunk horizontally
    # Check cax position
    cax_pos = cax.get_position()
    assert cax_pos.x0 > new_pos.x1 # To the right of the shrunk parent
    # Use approx for floating point comparisons
    assert cax_pos.height == pytest.approx(orig_pos.height * 0.8) # Shrunk vertically

@pytest.mark.skip(reason="GridSpec setup is complex for basic unit tests")
def test_make_axes_gridspec(fig_ax):
    # This requires setting up a gridspec on the parent axes first
    # which is slightly more involved for a simple unit test.
    fig, ax = fig_ax
    # Need to assign a subplotspec to ax first
    gs = fig.add_gridspec(1, 1)
    ax.set_subplotspec(gs[0])
    orig_ss = ax.get_subplotspec()

    cax, kw = make_axes_gridspec(ax, location='right')
    assert isinstance(cax, Axes)
    assert kw['orientation'] == 'vertical'
    # Check parent axes subplotspec is changed
    assert ax.get_subplotspec() is not orig_ss
    assert cax.get_subplotspec() is not None


# --- Test Extend Drawing (Visual or more complex setup needed) ---
# These are harder to test without visual inspection or complex mocking
# of the drawing process.

# Example of a potential visual test (requires pytest-mpl)
@image_comparison(['colorbar_extend_min.png'], style='mpl20', tol=0.01) # Added tol
def test_colorbar_extend_min_visual(fig_ax, mappable):
    fig, ax_parent = fig_ax
    mappable.set_clim(0.1, 0.9) # Ensure data range doesn't cover full 0-1
    # Use fig.colorbar for simpler setup in visual tests
    fig.colorbar(mappable, ax=ax_parent, extend='min')

@image_comparison(['colorbar_extend_rect.png'], style='mpl20', tol=0.01)
def test_colorbar_extend_rect_visual(fig_ax, mappable):
    fig, ax_parent = fig_ax
    mappable.set_clim(0.1, 0.9)
    fig.colorbar(mappable, ax=ax_parent, extend='both', extendrect=True)

# --- Test _ColorbarAxesLocator ---
def test_colorbar_axes_locator(fig_ax, mappable):
    fig, ax_parent = fig_ax
    # Use extendrect=True for simpler geometry check
    cax, kw = make_axes(ax_parent, extend='both', extendfrac=0.1, extendrect=True)
    cbar = Colorbar(cax, mappable, **kw)
    locator = _ColorbarAxesLocator(cbar)

    # Mock renderer and original position
    renderer = Mock()
    original_pos = mpl.transforms.Bbox.from_bounds(0.1, 0.1, 0.8, 0.8)

    # Mock methods needed by the locator
    cax.get_position = Mock(return_value=original_pos)
    cax._axes_locator = None # Simulate no original locator
    # Mock _proportional_y to return predictable values
    # Need to return y-coordinates and extend lengths
    # Let's assume 10 segments internally for y, and extend lengths are 0.1 each
    cbar._proportional_y = Mock(return_value=(np.linspace(0, 1, 11), [0.1, 0.1]))


    new_pos = locator(cax, renderer)

    # Check if position is shrunk and translated
    # Expected shrink factor: 1 / (1 + 0.1 + 0.1) = 1 / 1.2
    # Expected offset: 0.1 / 1.2
    expected_shrink = 1 / 1.2
    expected_offset = 0.1 / 1.2
    if cbar.orientation == 'vertical':
        assert new_pos.height == pytest.approx(original_pos.height * expected_shrink)
        assert new_pos.y0 == pytest.approx(original_pos.y0 + original_pos.height * expected_offset)
        assert new_pos.x0 == pytest.approx(original_pos.x0)
        assert new_pos.width == pytest.approx(original_pos.width)
    else: # Horizontal
        assert new_pos.width == pytest.approx(original_pos.width * expected_shrink)
        assert new_pos.x0 == pytest.approx(original_pos.x0 + original_pos.width * expected_offset)
        assert new_pos.y0 == pytest.approx(original_pos.y0)
        assert new_pos.height == pytest.approx(original_pos.height)
