import pytest
from unittest.mock import MagicMock, patch, call
import numpy as np
from numpy.testing import assert_array_equal

import matplotlib as mpl
# Prevent tests from trying to create UI windows
mpl.use('Agg')
from matplotlib import _pylab_helpers, rc_context
from matplotlib.figure import Figure, SubplotParams
from matplotlib.gridspec import (
    GridSpec, GridSpecBase, GridSpecFromSubplotSpec, SubplotSpec
)
from matplotlib.transforms import Bbox
from matplotlib import _tight_layout # Import the module itself for patching

# --- Fixtures ---

@pytest.fixture
def mock_figure():
    """Provides a mock Figure instance."""
    fig = MagicMock(spec=Figure)
    # Use real SubplotParams for realistic behavior
    fig.subplotpars = SubplotParams()
    fig.dpi = 100.0
    fig._axstack = MagicMock() # Mock the axes stack
    fig._axstack.get.return_value = None # Default to no current axes
    fig.axes = [] # Start with no axes
    # Store added subplots in the mock figure's axes list
    added_axes = []
    def mock_add_subplot(*args, **kwargs):
        # Simulate adding an axes object
        ax = MagicMock()
        # Ensure get_gridspec exists and returns something reasonable if needed
        # If the subplot spec is passed, store it
        if args and isinstance(args[0], SubplotSpec):
             ax.get_subplotspec = MagicMock(return_value=args[0])
        else:
             ax.get_subplotspec = MagicMock(return_value=None)
        ax.get_figure = MagicMock(return_value=fig)
        ax._label_outer_xaxis = MagicMock() # Mock methods called by subplots
        ax._label_outer_yaxis = MagicMock()
        added_axes.append(ax)
        fig.axes = added_axes # Update the figure's axes list
        return ax
    fig.add_subplot = MagicMock(side_effect=mock_add_subplot)
    # Mock Gcf handling
    mock_manager = MagicMock()
    mock_manager.canvas.figure = fig
    # Use a dictionary that can be cleared
    original_figs = _pylab_helpers.Gcf.figs.copy()
    _pylab_helpers.Gcf.figs.clear()
    _pylab_helpers.Gcf.figs[0] = mock_manager
    yield fig
    # Clean up Gcf
    _pylab_helpers.Gcf.figs = original_figs


@pytest.fixture
def gs_base():
    """Basic GridSpecBase."""
    return GridSpecBase(3, 2)

@pytest.fixture
def gs(mock_figure):
    """Basic GridSpec attached to a figure."""
    return GridSpec(3, 2, figure=mock_figure)

@pytest.fixture
def ss(gs):
    """Basic SubplotSpec (cell 0,0)."""
    return gs[0, 0]

# --- Test GridSpecBase ---

def test_gridspecbase_init_valid():
    gs = GridSpecBase(2, 3)
    assert gs.nrows == 2
    assert gs.ncols == 3
    assert_array_equal(gs.get_height_ratios(), [1, 1])
    assert_array_equal(gs.get_width_ratios(), [1, 1, 1])

def test_gridspecbase_init_invalid():
    with pytest.raises(ValueError, match="positive integer"):
        GridSpecBase(0, 3)
    with pytest.raises(ValueError, match="positive integer"):
        GridSpecBase(2, -1)
    with pytest.raises(ValueError, match="positive integer"):
        GridSpecBase(2.5, 3)

def test_gridspecbase_repr(gs_base):
    assert repr(gs_base) == "GridSpecBase(3, 2)"
    gs_base.set_height_ratios([1, 2, 1])
    gs_base.set_width_ratios([3, 1])
    assert repr(gs_base) == "GridSpecBase(3, 2, height_ratios=[1, 2, 1], width_ratios=[3, 1])"

def test_gridspecbase_geometry(gs_base):
    assert gs_base.get_geometry() == (3, 2)
    assert gs_base.nrows == 3
    assert gs_base.ncols == 2

def test_gridspecbase_ratios(gs_base):
    # Defaults
    assert gs_base.get_height_ratios() == [1, 1, 1]
    assert gs_base.get_width_ratios() == [1, 1]
    # Setters
    gs_base.set_height_ratios([1, 2, 3])
    assert gs_base.get_height_ratios() == [1, 2, 3]
    gs_base.set_width_ratios([4, 5])
    assert gs_base.get_width_ratios() == [4, 5]
    # Setters with None
    gs_base.set_height_ratios(None)
    assert gs_base.get_height_ratios() == [1, 1, 1]
    gs_base.set_width_ratios(None)
    assert gs_base.get_width_ratios() == [1, 1]
    # Setters validation
    with pytest.raises(ValueError, match="match the number of rows"):
        gs_base.set_height_ratios([1, 2])
    with pytest.raises(ValueError, match="match the number of columns"):
        gs_base.set_width_ratios([1, 2, 3])

def test_gridspecbase_getitem(gs_base):
    ss = gs_base[1, 0]
    assert isinstance(ss, SubplotSpec)
    assert ss.get_gridspec() is gs_base
    assert ss.num1 == 1 * gs_base.ncols + 0 # Row 1, Col 0 -> index 2
    assert ss.num2 == ss.num1

    # Span multiple cells
    ss_span = gs_base[0:2, 0:2] # Rows 0-1, Cols 0-1
    assert isinstance(ss_span, SubplotSpec)
    assert ss_span.num1 == 0 * gs_base.ncols + 0 # Top-left: Row 0, Col 0 -> index 0
    assert ss_span.num2 == 1 * gs_base.ncols + 1 # Bottom-right: Row 1, Col 1 -> index 3
    assert ss_span.rowspan == range(0, 2)
    assert ss_span.colspan == range(0, 2)

    # Single index (flat)
    ss_flat = gs_base[3] # 4th cell -> Row 1, Col 1
    assert isinstance(ss_flat, SubplotSpec)
    assert ss_flat.num1 == 3
    assert ss_flat.num2 == 3

    # Invalid indices
    with pytest.raises(IndexError):
        gs_base[3, 0] # Row index out of bounds
    with pytest.raises(IndexError):
        gs_base[0, 2] # Col index out of bounds
    with pytest.raises(IndexError):
        gs_base[6] # Flat index out of bounds
    with pytest.raises(IndexError):
        gs_base[1:1, 0] # Slice results in no rows

def test_gridspecbase_new_subplotspec(gs_base):
    ss = gs_base.new_subplotspec((1, 0), rowspan=2, colspan=1)
    assert isinstance(ss, SubplotSpec)
    assert ss.get_gridspec() is gs_base
    assert ss.num1 == 1 * gs_base.ncols + 0 # Start: Row 1, Col 0 -> index 2
    assert ss.num2 == (1 + 2 - 1) * gs_base.ncols + (0 + 1 - 1) # End: Row 2, Col 0 -> index 4
    assert ss.rowspan == range(1, 3)
    assert ss.colspan == range(0, 1)

# --- Test GridSpec ---

def test_gridspec_init(mock_figure):
    gs = GridSpec(2, 2, figure=mock_figure, left=0.1, wspace=0.2)
    assert gs.figure is mock_figure
    assert gs.left == 0.1
    assert gs.wspace == 0.2
    # Check defaults inherited from figure/rcParams
    #assert gs.bottom == mock_figure.subplotpars.bottom
   # assert gs.hspace == mock_figure.subplotpars.hspace

def test_gridspec_update(gs, mock_figure):
    # Need to add an axes to the figure for the update to trigger redraw logic
    ax = mock_figure.add_subplot(gs[0, 0])
    ax.get_subplotspec = MagicMock(return_value=gs[0, 0]) # Ensure axes knows its spec
    ax._set_position = MagicMock() # Mock position setting

    gs.update(right=0.8, hspace=0.3)
    assert gs.right == 0.8
    assert gs.hspace == 0.3
    # Check others unchanged
    assert gs.left is None
    assert gs.wspace is None
    # Check that axes position was updated
    ax._set_position.assert_called()
    # Test invalid key
    with pytest.raises(AttributeError):
        gs.update(invalid_key=0.5)

def test_gridspec_get_subplot_params(gs, mock_figure):
    # Test defaults from figure
    params = gs.get_subplot_params(mock_figure)
    assert params.left == mock_figure.subplotpars.left
    assert params.wspace == mock_figure.subplotpars.wspace

    # Test override from GridSpec attributes
    gs.update(left=0.2, wspace=0.3)
    params_updated = gs.get_subplot_params(mock_figure)
    assert params_updated.left == 0.2
    assert params_updated.wspace == 0.3
    assert params_updated.bottom == mock_figure.subplotpars.bottom # Unchanged

    # Test without figure (uses rcParams)
    with rc_context({'figure.subplot.left': 0.15, 'figure.subplot.wspace': 0.25}):
        gs_nofig = GridSpec(2, 2)
        params_nofig = gs_nofig.get_subplot_params()
        assert params_nofig.left == 0.15
        assert params_nofig.wspace == 0.25
        # Override with gs attribute
        gs_nofig.update(left=0.3)
        params_nofig_updated = gs_nofig.get_subplot_params()
        assert params_nofig_updated.left == 0.3
        assert params_nofig_updated.wspace == 0.25 # Unchanged

def test_gridspec_locally_modified(gs):
    assert gs.locally_modified_subplot_params() == []
    gs.update(top=0.8, hspace=0.1)
    assert sorted(gs.locally_modified_subplot_params()) == sorted(['top', 'hspace'])

@patch('matplotlib.gridspec._tight_layout.get_tight_layout_figure')
def test_gridspec_tight_layout(mock_get_tight, gs, mock_figure):
    # Mock the renderer needed by tight_layout
    mock_renderer = MagicMock()
    mock_figure._get_renderer = MagicMock(return_value=mock_renderer)
    # Mock the return value of the helper
    mock_get_tight.return_value = {'left': 0.1, 'right': 0.9, 'hspace': 0.2}
    gs.tight_layout(mock_figure)
    mock_get_tight.assert_called_once()
    # Check that gs parameters were updated
    assert gs.left == 0.1
    assert gs.right == 0.9
    assert gs.hspace == 0.2

@patch('matplotlib.gridspec.GridSpec._check_gridspec_exists')


# --- Test SubplotSpec ---

def test_subplotspec_init(gs):
    ss = SubplotSpec(gs, 1, 3)
    assert ss._gridspec is gs
    assert ss.num1 == 1
    assert ss._num2 == 3 # Check internal storage
    assert ss.num2 == 3 # Check property

def test_subplotspec_geometry(ss):
    assert ss.get_gridspec() is ss._gridspec
    rows, cols, num1, num2 = ss.get_geometry()
    assert rows == 3
    assert cols == 2
    assert num1 == 0 # Cell 0,0
    assert num2 == 0

def test_subplotspec_spans(gs):
    # Single cell
    ss1 = gs[1, 1] # Row 1, Col 1 -> index 3
    assert ss1.rowspan == range(1, 2)
    assert ss1.colspan == range(1, 2)
    # Row span
    ss2 = gs[0:2, 1] # Rows 0-1, Col 1 -> num1=1, num2=3
    assert ss2.rowspan == range(0, 2)
    assert ss2.colspan == range(1, 2)
    # Col span
    ss3 = gs[1, 0:2] # Row 1, Cols 0-1 -> num1=2, num2=3
    assert ss3.rowspan == range(1, 2)
    assert ss3.colspan == range(0, 2)
    # Both span
    ss4 = gs[0:2, 0:2] # Rows 0-1, Cols 0-1 -> num1=0, num2=3
    assert ss4.rowspan == range(0, 2)
    assert ss4.colspan == range(0, 2)

def test_subplotspec_edge_checks(gs):
    ss_tl = gs[0, 0]
    assert ss_tl.is_first_row()
    assert not ss_tl.is_last_row()
    assert ss_tl.is_first_col()
    assert not ss_tl.is_last_col()

    ss_br = gs[2, 1]
    assert not ss_br.is_first_row()
    assert ss_br.is_last_row()
    assert not ss_br.is_first_col()
    assert ss_br.is_last_col()

    ss_span = gs[0:2, 0:2]
    assert ss_span.is_first_row()
    assert not ss_span.is_last_row()
    assert ss_span.is_first_col()
    assert ss_span.is_last_col() # Spans to last col

def test_subplotspec_get_position(ss, mock_figure):
    # Mock get_grid_positions to return predictable values
    # 3 rows, 2 cols
    bottoms = np.array([0.1, 0.4, 0.7])
    tops = np.array([0.3, 0.6, 0.9])
    lefts = np.array([0.1, 0.6])
    rights = np.array([0.5, 0.9])
    ss._gridspec.get_grid_positions = MagicMock(return_value=(bottoms, tops, lefts, rights))

    # Test cell [0, 0] (num1=0)
    pos = ss.get_position(mock_figure)
    assert isinstance(pos, Bbox)
    assert pos.x0 == lefts[0]
    assert pos.y0 == bottoms[0]
    assert pos.x1 == rights[0]
    assert pos.y1 == tops[0]

    # Test cell [1, 1] (num1=3)
    ss_11 = ss._gridspec[1, 1]
    pos_11 = ss_11.get_position(mock_figure)
    assert pos_11.x0 == lefts[1]
    assert pos_11.y0 == bottoms[1]
    assert pos_11.x1 == rights[1]
    assert pos_11.y1 == tops[1]

    # Test span [0:2, 0:2] (num1=0, num2=3)
    ss_span = ss._gridspec[0:2, 0:2]
    pos_span = ss_span.get_position(mock_figure)
    assert pos_span.x0 == lefts[[0, 1]].min() # Col 0, 1 -> min left
    assert pos_span.y0 == bottoms[[0, 1]].min() # Row 0, 1 -> min bottom
    assert pos_span.x1 == rights[[0, 1]].max() # Col 0, 1 -> max right
    assert pos_span.y1 == tops[[0, 1]].max() # Row 0, 1 -> max top

def test_subplotspec_eq_hash(gs):
    ss1a = gs[0, 0]
    ss1b = gs[0, 0]
    ss2 = gs[0, 1]
    gs2 = GridSpec(3, 2)
    ss3 = gs2[0, 0]

    assert ss1a == ss1b
    assert ss1a != ss2
    assert ss1a != ss3 # Different gridspec
    assert ss1a != "string"
    assert hash(ss1a) == hash(ss1b)
    assert hash(ss1a) != hash(ss2)
    assert hash(ss1a) != hash(ss3)

def test_subplotspec_subgridspec(ss):
    subgs = ss.subgridspec(2, 2, wspace=0.1)
    assert isinstance(subgs, GridSpecFromSubplotSpec)
    assert subgs.nrows == 2
    assert subgs.ncols == 2
    assert subgs._subplot_spec is ss
    assert subgs._wspace == 0.1
    assert subgs._hspace is None # Not specified

def test_subplotspec_from_subplot_args(mock_figure):
    # Test 3-int form
    ss1 = SubplotSpec._from_subplot_args(mock_figure, (2, 3, 4)) # 2 rows, 3 cols, 4th subplot
    assert ss1.get_gridspec().get_geometry() == (2, 3)
    assert ss1.num1 == 3 # 4th subplot is index 3
    assert ss1.num2 == 3

    # Test 1-int form
    ss2 = SubplotSpec._from_subplot_args(mock_figure, (234,)) # Same as above
    assert ss2.get_gridspec().get_geometry() == (2, 3)
    assert ss2.num1 == 3
    assert ss2.num2 == 3

    # Test passing existing SubplotSpec
    ss_orig = GridSpec(1, 1)[0, 0]
    ss3 = SubplotSpec._from_subplot_args(mock_figure, (ss_orig,))
    assert ss3 is ss_orig

 

# --- Test GridSpecFromSubplotSpec ---

def test_gridspecfromsubplotspec_init(ss):
    subgs = GridSpecFromSubplotSpec(2, 2, ss, hspace=0.1)
    assert subgs.nrows == 2
    assert subgs.ncols == 2
    assert subgs._subplot_spec is ss
    assert subgs._hspace == 0.1
    assert subgs._wspace is None
    assert subgs.figure is ss.get_gridspec().figure

def test_gridspecfromsubplotspec_get_subplot_params(ss, mock_figure):
    # Mock parent SubplotSpec position
    parent_bbox = Bbox.from_extents(0.1, 0.1, 0.5, 0.5)
    ss.get_position = MagicMock(return_value=parent_bbox)
    # Create subgridspec
    subgs = GridSpecFromSubplotSpec(2, 2, ss, wspace=0.1, hspace=0.2)
    params = subgs.get_subplot_params(mock_figure)
    # Check params match parent bbox and specified spaces
    assert params.left == parent_bbox.x0
    assert params.bottom == parent_bbox.y0
    assert params.right == parent_bbox.x1
    assert params.top == parent_bbox.y1
    assert params.wspace == 0.1
    assert params.hspace == 0.2

def test_gridspecfromsubplotspec_get_topmost(ss):
    subgs1 = ss.subgridspec(2, 2)
    subgs2 = subgs1[0, 0].subgridspec(3, 3)
    assert subgs2.get_topmost_subplotspec() is ss

# --- Test SubplotParams ---

# Corrected TestSubplotParams class definition
class TestSubplotParams:
    """Tests for the SubplotParams class."""

    def test_subplotparams_init(self):
        """Test SubplotParams initialization."""
        # Test defaults from rcParams
        with rc_context({'figure.subplot.left': 0.1, 'figure.subplot.hspace': 0.3}):
            sp = SubplotParams()
            assert sp.left == 0.1
            assert sp.hspace == 0.3
            assert sp.bottom == mpl.rcParams['figure.subplot.bottom'] # Other defaults

        # Test explicit values
        sp_explicit = SubplotParams(left=0.2, bottom=0.2, right=0.8, top=0.8,
                                    wspace=0.1, hspace=0.1)
        assert sp_explicit.left == 0.2
        assert sp_explicit.hspace == 0.1

    def test_subplotparams_update(self):
        """Test SubplotParams update method."""
        sp = SubplotParams(left=0.1, right=0.9, bottom=0.1, top=0.9) # Ensure valid initial state
        sp.update(left=0.15, wspace=0.2)
        assert sp.left == 0.15
        assert sp.right == 0.9 # Unchanged
        assert sp.wspace == 0.2
        # Test validation
        with pytest.raises(ValueError, match="left cannot be >= right"):
            sp.update(left=0.95)
        with pytest.raises(ValueError, match="bottom cannot be >= top"):
            sp.update(bottom=0.95, top=0.9)
