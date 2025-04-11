import pytest
import numpy as np
from numpy.testing import assert_array_equal, assert_allclose

import matplotlib as mpl
from matplotlib.lines import Line2D, _get_dash_pattern, _scale_dashes, segment_hits, _mark_every_path, AxLine
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path
from matplotlib.transforms import IdentityTransform
from matplotlib.testing.decorators import check_figures_equal
from matplotlib.axes import Axes  # Needed for some tests like markevery with floats


# Basic smoke tests and property tests
# ===================================

def test_line2d_init():
    """Test Line2D initialization."""
    x = [0, 1, 2]
    y = [0, 1, 2]
    line = Line2D(x, y, linewidth=2, color='red', linestyle='--', marker='o')
    assert line.get_linewidth() == 2
    assert line.get_color() == 'red'
    assert line.get_linestyle() == '--'
    assert line.get_marker() == 'o'
    assert_array_equal(line.get_xdata(), np.array(x, float))
    assert_array_equal(line.get_ydata(), np.array(y, float))

def test_line2d_setters_getters():
    """Test basic setters and getters."""
    line = Line2D([0], [0])
    line.set_color('blue')
    assert line.get_color() == 'blue'
    line.set_linewidth(3)
    assert line.get_linewidth() == 3
    line.set_linestyle(':')
    assert line.get_linestyle() == ':'
    line.set_marker('s')
    assert line.get_marker() == 's'
    line.set_markersize(10)
    assert line.get_markersize() == 10
    line.set_markeredgecolor('green')
    assert line.get_markeredgecolor() == 'green'
    line.set_markeredgewidth(0.5)
    assert line.get_markeredgewidth() == 0.5
    line.set_markerfacecolor('yellow')
    assert line.get_markerfacecolor() == 'yellow'
    line.set_markerfacecoloralt('cyan')
    assert line.get_markerfacecoloralt() == 'cyan'
    line.set_fillstyle('left')
    assert line.get_fillstyle() == 'left'
    line.set_antialiased(False)
    assert not line.get_antialiased()
    line.set_pickradius(10)
    assert line.get_pickradius() == 10
    line.set_gapcolor('purple')
    assert line.get_gapcolor() == 'purple'

def test_set_data():
    """Test set_data method."""
    line = Line2D([0], [0])
    x = np.arange(10)
    y = np.sin(x)
    line.set_data(x, y)
    assert_array_equal(line.get_xdata(), x)
    assert_array_equal(line.get_ydata(), y)
    assert line._invalidx  # Should invalidate cache
    assert line._invalidy

    # Test setting data with a single 2xN array
    xy = np.array([x, y])
    line.set_data(xy)
    assert_array_equal(line.get_xdata(), x)
    assert_array_equal(line.get_ydata(), y)

def test_get_data():
    """Test get_data method."""
    x = np.arange(5)
    y = x**2
    line = Line2D(x, y)
    x_ret, y_ret = line.get_data()
    assert_array_equal(x_ret, x)
    assert_array_equal(y_ret, y)

    # Test get processed data (after potential unit conversion, etc.)
    line.recache() # Force recache
    x_proc, y_proc = line.get_data(orig=False)
    assert_array_equal(x_proc, x.astype(float))
    assert_array_equal(y_proc, y.astype(float))

def test_set_get_styles():
    """Test drawstyle, capstyle, joinstyle."""
    line = Line2D([0], [0])

    # Drawstyle
    line.set_drawstyle('steps-mid')
    assert line.get_drawstyle() == 'steps-mid'
    with pytest.raises(ValueError):
        line.set_drawstyle('invalid-style')

    # Capstyle
    line.set_solid_capstyle('round')
    assert line.get_solid_capstyle() == 'round'
    line.set_dash_capstyle('butt')
    assert line.get_dash_capstyle() == 'butt'
    with pytest.raises(ValueError):
        line.set_solid_capstyle('invalid')

    # Joinstyle
    line.set_solid_joinstyle('miter')
    assert line.get_solid_joinstyle() == 'miter'
    line.set_dash_joinstyle('bevel')
    assert line.get_dash_joinstyle() == 'bevel'
    with pytest.raises(ValueError):
        line.set_solid_joinstyle('invalid')


# Dash pattern tests
# ==================

@pytest.mark.parametrize(
    "style, expected_offset, expected_dashes",
    [
        ('-', 0, None),
        ('solid', 0, None),
        ('None', 0, None),
        ('', 0, None),
        (' ', 0, None),
        ('--', 0, (6.0, 6.0)),  # Default values from rcParams might differ
        ('dashed', 0, (6.0, 6.0)),
        (':', 0, (1.0, 3.0)),
        ('dotted', 0, (1.0, 3.0)),
        ('-.', 0, (8.0, 6.0, 1.0, 6.0)),
        ('dashdot', 0, (8.0, 6.0, 1.0, 6.0)),
        ((0, (5, 5)), 0, (5, 5)),
        ((5, (10, 3)), 5, (10, 3)),
        ((15, (10, 3)), 2, (10, 3)), # Offset wraps around
    ]
)
def test_get_dash_pattern(style, expected_offset, expected_dashes, monkeypatch):
    # Mock rcParams to ensure consistent test results
    if style in ['--', 'dashed']:
        monkeypatch.setitem(mpl.rcParams, 'lines.dashed_pattern', (6.0, 6.0))
    if style in [':', 'dotted']:
        monkeypatch.setitem(mpl.rcParams, 'lines.dotted_pattern', (1.0, 3.0))
    if style in ['-.', 'dashdot']:
        monkeypatch.setitem(mpl.rcParams, 'lines.dashdot_pattern', (8.0, 6.0, 1.0, 6.0))

    offset, dashes = _get_dash_pattern(style)
    assert offset == expected_offset
    assert dashes == expected_dashes

def test_get_dash_pattern_invalid():
    with pytest.raises(ValueError):
        _get_dash_pattern('invalid_style')
    with pytest.raises(ValueError):
        _get_dash_pattern((1,)) # Tuple must have 2 elements
    with pytest.raises(ValueError):
         _get_dash_pattern((None, (1, 1))) # Offset cannot be None

@pytest.mark.parametrize(
    "offset, dashes, lw, scale, expected_offset, expected_dashes",
    [
        (0, None, 2, True, 0, None),
        (0, (5, 5), 2, True, 0, (10, 10)),
        (5, (10, 3), 3, True, 15, (30, 9)),
        (0, (5, 5), 2, False, 0, (5, 5)), # Test scaling disabled
    ]
)
def test_scale_dashes(offset, dashes, lw, scale, expected_offset, expected_dashes, monkeypatch):
    monkeypatch.setitem(mpl.rcParams, 'lines.scale_dashes', scale)
    scaled_offset, scaled_dashes = _scale_dashes(offset, dashes, lw)
    assert scaled_offset == expected_offset
    assert scaled_dashes == expected_dashes

def test_set_dashes():
    line = Line2D([0], [0])
    line.set_dashes((5, 2, 1, 2))
    assert line._unscaled_dash_pattern == (0, (5, 2, 1, 2))
    assert line.get_linestyle() == '--' # Internally sets to dashed

    line.set_dashes(())
    assert line.get_linestyle() == '-' # Empty sequence -> solid
    assert line._unscaled_dash_pattern == (0, None)

    line.set_dashes((None, None))
    assert line.get_linestyle() == '-' # (None, None) -> solid
    assert line._unscaled_dash_pattern == (0, None)

def test_is_dashed():
    line = Line2D([0], [0])
    line.set_linestyle('-')
    assert not line.is_dashed()
    line.set_linestyle('--')
    assert line.is_dashed()
    line.set_linestyle(':')
    assert line.is_dashed()
    line.set_linestyle('-.')
    assert line.is_dashed()
    line.set_linestyle('None')
    assert not line.is_dashed()
    line.set_dashes((5, 5)) # Custom dash is considered dashed
    assert line.is_dashed()


# Marker tests
# ============

def test_marker_styles():
    line = Line2D([0], [0], marker='o', fillstyle='top')
    assert isinstance(line._marker, MarkerStyle)
    assert line.get_marker() == 'o'
    assert line.get_fillstyle() == 'top'

    line.set_marker('s')
    assert line.get_marker() == 's'

    line.set_fillstyle('full')
    assert line.get_fillstyle() == 'full'

    # Test setting marker with MarkerStyle instance
    ms = MarkerStyle('^', 'bottom')
    line.set_marker(ms)
    assert line.get_marker() == '^'
    assert line.get_fillstyle() == 'bottom'
    assert line._marker is ms # Should keep the instance

def test_marker_colors():
    line = Line2D([0], [0], marker='o', color='blue',
                  markeredgecolor='red', markerfacecolor='yellow',
                  markerfacecoloralt='cyan', markeredgewidth=1)

    assert line.get_markeredgecolor() == 'red'
    assert line.get_markerfacecolor() == 'yellow'
    assert line.get_markerfacecoloralt() == 'cyan'

    # Test 'auto' colors
    line.set_markeredgecolor('auto')
    assert line.get_markeredgecolor() == 'blue' # Should take line color
    line.set_markerfacecolor('auto')
    assert line.get_markerfacecolor() == 'blue' # Should take line color
    line.set_markerfacecoloralt('auto')
    assert line.get_markerfacecoloralt() == 'blue' # Should take line color

    # Test 'none' facecolor
    line.set_markerfacecolor('none')
    assert line.get_markerfacecolor() == 'none'
    assert line._get_markerfacecolor(alt=True) == 'blue' # Alt should still be auto/blue

    # Test fillstyle 'none'
    line.set_fillstyle('none')
    assert line._get_markerfacecolor(alt=False) == 'none'
    assert line._get_markerfacecolor(alt=True) == 'none'


# Markevery tests
# ===============

# Mock Axes class needed for float markevery tests
class MockAxes:
    def __init__(self):
        self.transAxes = IdentityTransform() # Simple transform
        self.name = 'rectilinear' # Needed for subslice optimization check
        self.figure = MockFigure()

    def get_xscale(self): return 'linear'
    def get_yscale(self): return 'linear'
    def get_xbound(self): return (0, 10)
    def get_ybound(self): return (0, 10)
    def get_transform(self, which='data'): return IdentityTransform()
    def convert_xunits(self, x): return x
    def convert_yunits(self, y): return y

class MockFigure:
    def __init__(self):
        self.dpi = 100

@pytest.fixture
def mock_ax():
    return MockAxes()

@pytest.mark.parametrize(
    "markevery, x_in, expected_x_out",
    [
        (None, [0, 1, 2, 3, 4], [0, 1, 2, 3, 4]), # None -> plot all
        (2, [0, 1, 2, 3, 4], [0, 2, 4]),         # Every 2nd, starting at 0
        ((1, 2), [0, 1, 2, 3, 4], [1, 3]),       # Every 2nd, starting at 1
        (slice(1, 4, 2), [0, 1, 2, 3, 4], [1, 3]), # Slice notation
        ([0, 3, 4], [0, 1, 2, 3, 4], [0, 3, 4]), # List of indices
        ([True, False, False, True, True], [0, 1, 2, 3, 4], [0, 3, 4]), # Boolean mask
        # Float cases require mock_ax
        (0.25, np.linspace(0, 10, 11), [0., 2., 5., 8., 10.]), # Approx every 0.25 * diagonal
        ((0.1, 0.3), np.linspace(0, 10, 11), [1., 4., 7., 10.]), # Start offset 0.1, step 0.3
    ]
)
def test_mark_every_path(markevery, x_in, expected_x_out, mock_ax):
    y_in = np.zeros_like(x_in)
    verts = np.column_stack([x_in, y_in])
    path = Path(verts)
    affine = IdentityTransform() # Simple transform for testing

    # Use mock_ax only if needed (float cases)
    ax = mock_ax if isinstance(markevery, (float, tuple)) and isinstance(markevery[0] if isinstance(markevery, tuple) else markevery, float) else None

    # Handle cases where ax is required but not provided (should raise error)
    if isinstance(markevery, (float, tuple)) and isinstance(markevery[0] if isinstance(markevery, tuple) else markevery, float) and ax is None:
         with pytest.raises(ValueError, match="markevery is specified relative to the Axes size"):
             _mark_every_path(markevery, path, affine, ax)
         return # Skip rest of test for this case

    result_path = _mark_every_path(markevery, path, affine, ax)
    assert_allclose(result_path.vertices[:, 0], expected_x_out)

def test_mark_every_invalid(mock_ax):
    path = Path(np.array([[0,0], [1,1]]))
    affine = IdentityTransform()
    with pytest.raises(ValueError, match="is a tuple but its len is not 2"):
        _mark_every_path((1, 2, 3), path, affine, mock_ax)
    with pytest.raises(ValueError, match="first element is not an int"):
        _mark_every_path((0.5, 2), path, affine, mock_ax) # Mix float start, int step
    with pytest.raises(ValueError, match="first element is not a float or an int"):
        _mark_every_path(('a', 0.5), path, affine, mock_ax) # Invalid start type for float step
    with pytest.raises(ValueError, match="second element is not an int or a float"):
        _mark_every_path((0, 'a'), path, affine, mock_ax) # Invalid step type
    with pytest.raises(ValueError, match="not a valid numpy fancy index"):
        _mark_every_path([0, 5], path, affine, mock_ax) # Index out of bounds
    with pytest.raises(ValueError, match="not a recognized value"):
        _mark_every_path(object(), path, affine, mock_ax) # Unrecognized type


# Containment test
# ================

class MockMouseEvent:
    def __init__(self, x, y, button=1, key=None, canvas=None):
        self.x = x
        self.y = y
        self.button = button
        self.key = key
        self.canvas = canvas

class MockCanvas:
    def __init__(self, fig):
        self.figure = fig

def test_contains():
    x = np.arange(5.)
    y = x**2
    line = Line2D(x, y, linestyle='-', marker='o', markersize=10, pickradius=5)
    line.set_transform(IdentityTransform()) # Use identity transform for easy coords
    # Mock figure and canvas needed for pixel conversion
    fig = MockFigure()
    canvas = MockCanvas(fig)
    line.figure = fig

    # Point near a vertex (1, 1)
    mouse_event_vertex = MockMouseEvent(1.1, 1.1, canvas=canvas)
    contains, details = line.contains(mouse_event_vertex)
    assert contains
    assert_array_equal(details['ind'], [1]) # Should pick the vertex

    # Point near a line segment between (2, 4) and (3, 9)
    mouse_event_segment = MockMouseEvent(2.5, 6.0, canvas=canvas)
    contains, details = line.contains(mouse_event_segment)
    assert contains
    assert_array_equal(details['ind'], [2]) # Should pick the segment starting at index 2

    # Point far away
    mouse_event_far = MockMouseEvent(10, 10, canvas=canvas)
    contains, details = line.contains(mouse_event_far)
    assert not contains
    assert not details

    # Test with linestyle='None'
    line_nomark = Line2D(x, y, linestyle='None', marker='o', markersize=10, pickradius=5)
    line_nomark.set_transform(IdentityTransform())
    line_nomark.figure = fig
    contains, details = line_nomark.contains(mouse_event_vertex) # Near vertex
    assert contains
    assert_array_equal(details['ind'], [1])
    contains, details = line_nomark.contains(mouse_event_segment) # Near segment (but no line)
    assert not contains # Should not detect segment hit
    assert not details

    # Test with marker='None'
    line_noline = Line2D(x, y, linestyle='-', marker='None', pickradius=5)
    line_noline.set_transform(IdentityTransform())
    line_noline.figure = fig
    contains, details = line_noline.contains(mouse_event_vertex) # Near vertex (but no marker)
    assert contains # Should still hit the line segment near the vertex
    assert details['ind'].size > 0 # Exact index might vary slightly
    contains, details = line_noline.contains(mouse_event_segment) # Near segment
    assert contains
    assert_array_equal(details['ind'], [2])

    # Test empty line
    empty_line = Line2D([], [], pickradius=5)
    empty_line.figure = fig
    contains, details = empty_line.contains(mouse_event_vertex)
    assert not contains
    assert not details


# AxLine tests
# ============

def test_axline_init():
    # Two points
    axline1 = AxLine((0, 0), (1, 1), color='red')
    assert axline1._xy1 == (0, 0)
    assert axline1._xy2 == (1, 1)
    assert axline1._slope is None
    assert axline1.get_color() == 'red'

    # Point and slope
    axline2 = AxLine((0, 0), slope=2, linestyle='--')
    assert axline2._xy1 == (0, 0)
    assert axline2._xy2 is None
    assert axline2._slope == 2
    assert axline2.get_linestyle() == '--'

    # Invalid arguments
    with pytest.raises(TypeError):
        AxLine((0, 0)) # Missing xy2 or slope
    with pytest.raises(TypeError):
        AxLine((0, 0), xy2=(1, 1), slope=1) # Both xy2 and slope

# Note: Testing AxLine.get_transform and draw requires a proper Axes instance setup,
# which is more involved and might be better suited for integration tests.

# Helper function tests
# =====================

def test_segment_hits():
    # Line: (0,0) -> (1,1) -> (2,0) -> (3,1)
    x = np.array([0., 1., 2., 3.])
    y = np.array([0., 1., 0., 1.])
    radius = 0.2

    # Hit near vertex (1,1)
    hits = segment_hits(1.05, 1.05, x, y, radius)
    assert_array_equal(hits, [1]) # Hits vertex 1

    # Hit near segment 0 ((0,0) -> (1,1))
    hits = segment_hits(0.5, 0.45, x, y, radius)
    assert_array_equal(hits, [0]) # Hits segment 0

    # Hit near segment 1 ((1,1) -> (2,0))
    hits = segment_hits(1.5, 0.55, x, y, radius)
    assert_array_equal(hits, [1]) # Hits segment 1

    # Hit near segment 2 ((2,0) -> (3,1))
    hits = segment_hits(2.5, 0.55, x, y, radius)
    assert_array_equal(hits, [2]) # Hits segment 2

    # Hit far away
    hits = segment_hits(5, 5, x, y, radius)
    assert len(hits) == 0

    # Hit near vertex (2,0), should hit segments 1 and 2 if radius is large enough
    hits = segment_hits(2.0, 0.1, x, y, radius)
    # Depending on exact geometry and radius, might hit vertex 2 or segments 1, 2
    assert 2 in hits or 1 in hits

    # Test single point line
    x_single = np.array([1.])
    y_single = np.array([1.])
    hits = segment_hits(1.05, 1.05, x_single, y_single, radius)
    assert_array_equal(hits, [0])
    hits = segment_hits(2, 2, x_single, y_single, radius)
    assert len(hits) == 0

# Visual tests (Optional, require matplotlib setup)
# =================================================
# These tests compare generated images.

@check_figures_equal(extensions=['png'])
def test_drawstyles(fig_test, fig_ref):
    ax_test = fig_test.subplots()
    ax_ref = fig_ref.subplots()

    x = np.linspace(0, 2 * np.pi, 10)
    y = np.sin(x)

    # Reference (default)
    ax_ref.plot(x, y, drawstyle='default', label='default')

    # Test
    ax_test.plot(x, y, drawstyle='steps-pre', label='steps-pre')
    ax_test.plot(x + 0.1, y - 1, drawstyle='steps-mid', label='steps-mid')
    ax_test.plot(x + 0.2, y - 2, drawstyle='steps-post', label='steps-post')
    ax_test.plot(x + 0.3, y - 3, drawstyle='steps', label='steps') # same as pre

    ax_ref.plot(x, y, drawstyle='default', label='steps-pre') # Match ref structure
    ax_ref.plot(x + 0.1, y - 1, drawstyle='default', label='steps-mid')
    ax_ref.plot(x + 0.2, y - 2, drawstyle='default', label='steps-post')
    ax_ref.plot(x + 0.3, y - 3, drawstyle='default', label='steps')

    # Manually draw steps for reference plot to compare against drawstyle
    def draw_steps(ax, x, y, style, **kwargs):
        if style == 'steps-pre' or style == 'steps':
            _x = np.repeat(x[1:], 2)
            _y = np.repeat(y[:-1], 2)
            x_step = np.concatenate([[x[0]], _x])
            y_step = np.concatenate([[y[0]], _y])
        elif style == 'steps-mid':
            x_mid = (x[:-1] + x[1:]) / 2
            _x = np.ravel(np.column_stack([x_mid, x_mid]))
            _y = np.repeat(y[:-1], 2)
            x_step = np.concatenate([[x[0]], _x, [x[-1]]])
            y_step = np.concatenate([[y[0]], _y, [y[-1]]])
        elif style == 'steps-post':
            _x = np.repeat(x[:-1], 2)
            _y = np.repeat(y[1:], 2)
            x_step = np.concatenate([[x[0]], _x, [x[-1]]])
            y_step = np.concatenate([[y[0]], _y, [y[-1]]])
        else: # default
             x_step, y_step = x, y
        ax.plot(x_step, y_step, **kwargs)

    draw_steps(ax_ref, x, y, 'steps-pre', label='steps-pre ref')
    draw_steps(ax_ref, x + 0.1, y - 1, 'steps-mid', label='steps-mid ref')
    draw_steps(ax_ref, x + 0.2, y - 2, 'steps-post', label='steps-post ref')
    draw_steps(ax_ref, x + 0.3, y - 3, 'steps', label='steps ref')

    ax_test.legend()
    ax_ref.legend()


@check_figures_equal(extensions=['png'])
def test_gapcolor(fig_test, fig_ref):
    ax_test = fig_test.subplots()
    ax_ref = fig_ref.subplots()

    x = [0, 1, 2, 3]
    y = [0, 1, 0, 1]

    # Test plot with gapcolor
    ax_test.plot(x, y, linestyle='--', linewidth=5, color='blue', gapcolor='red', label='gapcolor')

    # Reference plot: draw two dashed lines manually interleaved
    line_blue = Line2D(x, y, linestyle='--', linewidth=5, color='blue')
    offset, dashes = line_blue._dash_pattern
    ax_ref.plot(x, y, linestyle=(offset, dashes), linewidth=5, color='blue', label='blue dashes')

    offset_gaps, gaps = mpl.lines._get_inverse_dash_pattern(offset, dashes)
    ax_ref.plot(x, y, linestyle=(offset_gaps, gaps), linewidth=5, color='red', label='red gaps')

    ax_test.legend()
    ax_ref.legend()
