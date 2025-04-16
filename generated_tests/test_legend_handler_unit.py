import pytest
from unittest.mock import MagicMock, patch, call, ANY
import numpy as np
from numpy.testing import assert_array_equal, assert_allclose

import matplotlib as mpl
# Prevent tests from trying to create UI windows
mpl.use('Agg')
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, StepPatch
from matplotlib.collections import (
    LineCollection, PathCollection, RegularPolyCollection, CircleCollection,
    PolyCollection
)
from matplotlib.container import ErrorbarContainer, StemContainer
from matplotlib.offsetbox import DrawingArea
from matplotlib.transforms import IdentityTransform

# Import the module to be tested
import matplotlib.legend_handler as lh

# --- Fixtures ---

@pytest.fixture
def mock_legend():
    """Provides a mock Legend instance."""
    legend = MagicMock(spec=Legend)
    legend.numpoints = 1
    legend.scatterpoints = 3
    legend.markerscale = 1.0
    legend._scatteryoffsets = np.array([0.5]) # Default for 1 point
    legend.borderpad = 0.4 # Default rcParam
    legend._set_artist_props = MagicMock()
    legend.get_figure = MagicMock(return_value=MagicMock(spec=Figure))
    legend.get_legend_handler_map = MagicMock(return_value={}) # Default empty map
    legend.get_legend_handler = MagicMock(side_effect=lambda map, orig: lh.HandlerLine2D()) # Default handler
    return legend

@pytest.fixture
def mock_handlebox():
    """Provides a mock handlebox (DrawingArea)."""
    handlebox = MagicMock(spec=DrawingArea)
    handlebox.xdescent = 0.0
    handlebox.ydescent = 0.0
    handlebox.width = 20.0 # Example width in points/pixels
    handlebox.height = 10.0 # Example height
    handlebox.get_transform = MagicMock(return_value=IdentityTransform())
    handlebox.add_artist = MagicMock()
    return handlebox

@pytest.fixture
def mock_line():
    """Provides a mock Line2D instance."""
    line = MagicMock(spec=Line2D)
    line.get_color = MagicMock(return_value='blue')
    line.get_linestyle = MagicMock(return_value='-')
    line.get_linewidth = MagicMock(return_value=1.0)
    line.get_marker = MagicMock(return_value='o')
    line.get_markersize = MagicMock(return_value=6.0)
    line.get_markerfacecolor = MagicMock(return_value='blue')
    line.get_markeredgecolor = MagicMock(return_value='blue')
    line.get_markeredgewidth = MagicMock(return_value=1.0)
    line.get_drawstyle = MagicMock(return_value='default')
    line.get_fillstyle = MagicMock(return_value='full')
    line.get_transform = MagicMock(return_value=IdentityTransform())
    line.figure = MagicMock(spec=Figure)
    # Mock update_from for HandlerBase._default_update_prop
    line.update_from = MagicMock()
    return line

@pytest.fixture
def mock_patch():
    """Provides a mock Rectangle instance."""
    patch = MagicMock(spec=Rectangle)
    patch.get_facecolor = MagicMock(return_value=(1., 0., 0., 1.)) # Red
    patch.get_edgecolor = MagicMock(return_value=(0., 0., 0., 1.)) # Black
    patch.get_linewidth = MagicMock(return_value=1.0)
    patch.get_linestyle = MagicMock(return_value='solid')
    patch.get_fill = MagicMock(return_value=True)
    patch.get_hatch = MagicMock(return_value=None)
    patch.get_hatch_color = MagicMock(return_value=(0., 0., 0., 1.))
    patch.get_transform = MagicMock(return_value=IdentityTransform())
    patch.figure = MagicMock(spec=Figure)
    patch.update_from = MagicMock()
    return patch

# --- Test HandlerBase ---

def test_handlerbase_init():
    handler = lh.HandlerBase(xpad=1, ypad=2)
    assert handler._xpad == 1
    assert handler._ypad == 2
    assert handler._update_prop_func is None

def test_handlerbase_default_update_prop(mock_line):
    handler = lh.HandlerBase()
    legend_handle = MagicMock(spec=Line2D)
    handler._default_update_prop(legend_handle, mock_line)
    legend_handle.update_from.assert_called_once_with(mock_line)

def test_handlerbase_update_prop(mock_legend, mock_line):
    handler = lh.HandlerBase()
    legend_handle = MagicMock(spec=Line2D)
    legend_handle.set_clip_box = MagicMock()
    legend_handle.set_clip_path = MagicMock()

    with patch.object(handler, '_update_prop') as mock_update:
        handler.update_prop(legend_handle, mock_line, mock_legend)
        mock_update.assert_called_once_with(legend_handle, mock_line)
        mock_legend._set_artist_props.assert_called_once_with(legend_handle)
        legend_handle.set_clip_box.assert_called_once_with(None)
        legend_handle.set_clip_path.assert_called_once_with(None)

def test_handlerbase_adjust_drawing_area(mock_legend):
    handler = lh.HandlerBase(xpad=0.5, ypad=0.2)
    fontsize = 10
    x, y, w, h = handler.adjust_drawing_area(mock_legend, None, 0, 0, 20, 10, fontsize)
    assert x == 0 - 0.5 * fontsize
    assert y == 0 - 0.2 * fontsize
    assert w == 20 - 0.5 * fontsize
    assert h == 10 - 0.2 * fontsize

def test_handlerbase_legend_artist(mock_legend, mock_line, mock_handlebox):
    handler = lh.HandlerBase()
    mock_artist = MagicMock()
    handler.adjust_drawing_area = MagicMock(return_value=(1, 2, 3, 4))
    handler.create_artists = MagicMock(return_value=[mock_artist])

    returned_artist = handler.legend_artist(mock_legend, mock_line, 10, mock_handlebox)

    handler.adjust_drawing_area.assert_called_once_with(
        mock_legend, mock_line, 0.0, 0.0, 20.0, 10.0, 10
    )
    handler.create_artists.assert_called_once_with(
        mock_legend, mock_line, 1, 2, 3, 4, 10, mock_handlebox.get_transform()
    )
    mock_handlebox.add_artist.assert_called_once_with(mock_artist)
    assert returned_artist is mock_artist

def test_handlerbase_create_artists_notimplemented():
    handler = lh.HandlerBase()
    with pytest.raises(NotImplementedError):
        handler.create_artists(None, None, 0, 0, 0, 0, 0, None)

# --- Test HandlerNpoints ---

def test_handlernpoints_init():
    handler = lh.HandlerNpoints(marker_pad=0.5, numpoints=2)
    assert handler._marker_pad == 0.5
    assert handler._numpoints == 2

def test_handlernpoints_get_numpoints(mock_legend):
    # Default from legend
    handler1 = lh.HandlerNpoints()
    mock_legend.numpoints = 3
    assert handler1.get_numpoints(mock_legend) == 3
    # Explicit numpoints
    handler2 = lh.HandlerNpoints(numpoints=5)
    assert handler2.get_numpoints(mock_legend) == 5

def test_handlernpoints_get_xdata(mock_legend):
    handler = lh.HandlerNpoints(marker_pad=0.3, numpoints=3)
    xdescent, ydescent, width, height, fontsize = 0, 0, 30, 10, 10
    pad = 0.3 * fontsize # 3
    xdata, xdata_marker = handler.get_xdata(mock_legend, xdescent, ydescent, width, height, fontsize)
    assert_allclose(xdata, np.linspace(pad, width - pad, 3))
    assert_allclose(xdata_marker, xdata)

    # Test numpoints = 1
    handler.numpoints = 1
    xdata, xdata_marker = handler.get_xdata(mock_legend, xdescent, ydescent, width, height, fontsize)
    assert_allclose(xdata, [0, width])
    assert_allclose(xdata_marker, [0.5 * width])

# --- Test HandlerNpointsYoffsets ---

def test_handlernpointsyoffsets_init():
    handler = lh.HandlerNpointsYoffsets(numpoints=2, yoffsets=[0.1, 0.9])
    assert handler._numpoints == 2
    assert_allclose(handler._yoffsets, [0.1, 0.9])

def test_handlernpointsyoffsets_get_ydata(mock_legend):
    height = 10
    # Default from legend
    handler1 = lh.HandlerNpointsYoffsets(numpoints=1)
    mock_legend._scatteryoffsets = np.array([0.6])
    assert_allclose(handler1.get_ydata(mock_legend, 0, 0, 0, height, 0), height * np.array([0.6]))
    # Explicit yoffsets
    handler2 = lh.HandlerNpointsYoffsets(numpoints=2, yoffsets=[0.2, 0.8])
    assert_allclose(handler2.get_ydata(mock_legend, 0, 0, 0, height, 0), height * np.array([0.2, 0.8]))

# --- Test HandlerLine2D ---

def test_handlerline2d_create_artists(mock_legend, mock_line, mock_handlebox):
    handler = lh.HandlerLine2D(numpoints=2)
    fontsize = 10
    artists = handler.create_artists(mock_legend, mock_line, 0, 0, 20, 10, fontsize, IdentityTransform())
    assert len(artists) == 1
    legline = artists[0]
    assert isinstance(legline, Line2D)
    # Check properties were updated
    mock_line.update_from.assert_called_once()
    assert legline.get_transform() == IdentityTransform()
    # Check marker scale applied
    mock_legend.markerscale = 2.0
    artists = handler.create_artists(mock_legend, mock_line, 0, 0, 20, 10, fontsize, IdentityTransform())
    assert artists[0].get_markersize() == mock_line.get_markersize() * 2.0

def test_handlerline2d_create_artists_numpoints1(mock_legend, mock_line, mock_handlebox):
    handler = lh.HandlerLine2D(numpoints=1)
    fontsize = 10
    artists = handler.create_artists(mock_legend, mock_line, 0, 0, 20, 10, fontsize, IdentityTransform())
    legline = artists[0]
    assert isinstance(legline, Line2D)
    # Check xdata has 3 points and markevery is [1]
    assert len(legline.get_xdata()) == 3
    assert legline.get_markevery() == [1]

# --- Test HandlerPatch ---

def test_handlerpatch_create_artists_default(mock_legend, mock_patch, mock_handlebox):
    handler = lh.HandlerPatch()
    artists = handler.create_artists(mock_legend, mock_patch, 0, 0, 20, 10, 10, IdentityTransform())
    assert len(artists) == 1
    p = artists[0]
    assert isinstance(p, Rectangle)
    assert p.get_width() == 20
    assert p.get_height() == 10
    assert p.get_x() == 0
    assert p.get_y() == 0
    mock_patch.update_from.assert_called_once()

def test_handlerpatch_create_artists_custom_func(mock_legend, mock_patch, mock_handlebox):
    custom_patch = MagicMock(spec=Rectangle)
    patch_func = MagicMock(return_value=custom_patch)
    handler = lh.HandlerPatch(patch_func=patch_func)
    artists = handler.create_artists(mock_legend, mock_patch, 1, 2, 20, 10, 10, IdentityTransform())
    patch_func.assert_called_once_with(legend=mock_legend, orig_handle=mock_patch,
                                       xdescent=1, ydescent=2, width=20, height=10, fontsize=10)
    assert artists[0] is custom_patch
    mock_patch.update_from.assert_called_once() # update_prop called on custom_patch

# --- Test HandlerStepPatch ---

def test_handlersteppatch_create_artists_filled(mock_legend, mock_handlebox):
    mock_step_patch = MagicMock(spec=StepPatch)
    mock_step_patch.get_fill.return_value = True
    mock_step_patch.get_hatch.return_value = None
    mock_step_patch.get_facecolor.return_value = (0, 1, 0, 1) # Green
    mock_step_patch.update_from = MagicMock() # Mock update_from

    handler = lh.HandlerStepPatch()
    artists = handler.create_artists(mock_legend, mock_step_patch, 0, 0, 20, 10, 10, IdentityTransform())
    assert len(artists) == 1
    p = artists[0]
    assert isinstance(p, Rectangle)
    assert p.get_facecolor() == (0, 1, 0, 1)
    mock_step_patch.update_from.assert_called_once()

def test_handlersteppatch_create_artists_unfilled(mock_legend, mock_handlebox):
    mock_step_patch = MagicMock(spec=StepPatch)
    mock_step_patch.get_fill.return_value = False
    mock_step_patch.get_hatch.return_value = None
    mock_step_patch.get_edgecolor.return_value = (0, 0, 1, 1) # Blue
    mock_step_patch.get_linestyle.return_value = '--'
    mock_step_patch.get_linewidth.return_value = 2.0
    mock_step_patch.update_from = MagicMock() # Mock update_from

    handler = lh.HandlerStepPatch()
    artists = handler.create_artists(mock_legend, mock_step_patch, 0, 0, 20, 10, 10, IdentityTransform())
    assert len(artists) == 1
    p = artists[0]
    assert isinstance(p, Line2D)
    assert p.get_color() == (0, 0, 1, 1)
    assert p.get_linestyle() == '--'
    assert p.get_linewidth() == 2.0
    assert p.get_marker() == ""
    # update_prop is not called directly on the line in this case

# --- Test HandlerLineCollection ---

def test_handlerlinecollection_get_numpoints(mock_legend):
    handler = lh.HandlerLineCollection()
    mock_legend.scatterpoints = 5
    assert handler.get_numpoints(mock_legend) == 5

def test_handlerlinecollection_default_update_prop():
    handler = lh.HandlerLineCollection()
    legend_handle = MagicMock(spec=Line2D)
    legend_handle.set_color = MagicMock()
    legend_handle.set_linestyle = MagicMock()
    legend_handle.set_linewidth = MagicMock()

    mock_lc = MagicMock(spec=LineCollection)
    mock_lc.get_linewidths.return_value = [2.0]
    mock_lc._us_linestyles = [':']
    mock_lc.get_colors.return_value = [(1., 0., 0., 1.)] # Red

    handler._default_update_prop(legend_handle, mock_lc)
    legend_handle.set_color.assert_called_once_with((1., 0., 0., 1.))
    legend_handle.set_linestyle.assert_called_once_with(':')
    legend_handle.set_linewidth.assert_called_once_with(2.0)

# --- Test HandlerRegularPolyCollection ---

def test_handlerregularpolycollection_get_sizes(mock_legend):
    mock_rpc = MagicMock(spec=RegularPolyCollection)
    mock_rpc.get_sizes.return_value = [10, 40, 90] # min=10, max=90
    handler = lh.HandlerRegularPolyCollection(numpoints=3)
    mock_legend.markerscale = 1.0
    sizes = handler.get_sizes(mock_legend, mock_rpc, 0, 0, 0, 0, 0)
    # Expects [mid, max, min] for numpoints=3
    assert_allclose(sizes, [0.5 * (90 + 10), 90, 10])

    # Test explicit sizes
    handler_explicit = lh.HandlerRegularPolyCollection(sizes=[50, 100])
    sizes_explicit = handler_explicit.get_sizes(mock_legend, mock_rpc, 0, 0, 0, 0, 0)
    assert_allclose(sizes_explicit, [50, 100])

# --- Test HandlerErrorbar ---

def test_handlererrorbar_create_artists(mock_legend, mock_handlebox):
    # Mock the errorbar container structure
    mock_plotline = MagicMock(spec=Line2D)
    mock_plotline.update_from = MagicMock()
    mock_capline = MagicMock(spec=Line2D)
    mock_capline.update_from = MagicMock()
    mock_barlinecol = MagicMock(spec=LineCollection)
    mock_barlinecol.update_from = MagicMock()
    mock_ebcontainer = MagicMock(spec=ErrorbarContainer)
    mock_ebcontainer.__getitem__.side_effect = [mock_plotline, (mock_capline,), (mock_barlinecol,)]
    mock_ebcontainer.has_xerr = True
    mock_ebcontainer.has_yerr = True

    handler = lh.HandlerErrorbar(numpoints=1, xerr_size=0.4, yerr_size=0.6)
    fontsize = 10
    artists = handler.create_artists(mock_legend, mock_ebcontainer, 0, 0, 20, 10, fontsize, IdentityTransform())

    # Expected artists: 2 barlinecols, 4 caplines, 1 legline, 1 legline_marker
    assert len(artists) == 8
    assert isinstance(artists[0], LineCollection) # x bar
    assert isinstance(artists[1], LineCollection) # y bar
    assert isinstance(artists[2], Line2D) # x cap left
    assert isinstance(artists[3], Line2D) # x cap right
    assert isinstance(artists[4], Line2D) # y cap bottom
    assert isinstance(artists[5], Line2D) # y cap top
    assert isinstance(artists[6], Line2D) # legline (plotline copy)
    assert isinstance(artists[7], Line2D) # legline_marker (plotline copy)

    # Check err sizes used (approx)
    xerr_s, yerr_s = handler.get_err_size(mock_legend, 0, 0, 20, 10, fontsize)
    assert xerr_s == 0.4 * fontsize
    assert yerr_s == 0.6 * fontsize

# --- Test HandlerStem ---

def test_handlerstem_create_artists(mock_legend, mock_handlebox):
    mock_markerline = MagicMock(spec=Line2D)
    mock_markerline.update_from = MagicMock()
    mock_stemlines = MagicMock(spec=LineCollection) # Test LineCollection case
    mock_stemlines.get_color.return_value = [(0,1,0,1)] # Green stems
    mock_stemlines.get_linestyle.return_value = [':']
    mock_baseline = MagicMock(spec=Line2D)
    mock_baseline.update_from = MagicMock()
    mock_stemcontainer = MagicMock(spec=StemContainer)
    mock_stemcontainer.__getitem__.side_effect = [mock_markerline, mock_stemlines, mock_baseline]

    handler = lh.HandlerStem(numpoints=2, bottom=1.0)
    fontsize = 10
    artists = handler.create_artists(mock_legend, mock_stemcontainer, 0, 0, 20, 10, fontsize, IdentityTransform())

    # Expected artists: 2 stemlines, 1 baseline, 1 markerline
    assert len(artists) == 4
    assert isinstance(artists[0], Line2D) # Stem 1
    assert isinstance(artists[1], Line2D) # Stem 2
    assert isinstance(artists[2], Line2D) # Baseline
    assert isinstance(artists[3], Line2D) # Markerline

    # Check stem properties copied from LineCollection
    assert artists[0].get_color() == (0,1,0,1)
    assert artists[0].get_linestyle() == ':'
    # Check baseline position
    assert artists[2].get_ydata()[0] == 1.0 # Bottom value

# --- Test HandlerTuple ---

def test_handlertuple_create_artists(mock_legend, mock_handlebox):
    mock_line1 = MagicMock(spec=Line2D)
    mock_line2 = MagicMock(spec=Line2D)
    orig_handle = (mock_line1, mock_line2)

    # Mock get_legend_handler to return different handlers if needed,
    # but default HandlerLine2D is fine for this structure test.
    mock_handler1 = MagicMock(spec=lh.HandlerLine2D)
    mock_artist1 = MagicMock()
    mock_handler1.create_artists.return_value = [mock_artist1]
    mock_handler2 = MagicMock(spec=lh.HandlerLine2D)
    mock_artist2 = MagicMock()
    mock_handler2.create_artists.return_value = [mock_artist2]
    mock_legend.get_legend_handler.side_effect = [mock_handler1, mock_handler2]

    handler = lh.HandlerTuple(ndivide=2, pad=0.5)
    fontsize = 10
    width = 30
    pad_px = 0.5 * fontsize # 5
    expected_sub_width = (width - pad_px * (2 - 1)) / 2 # (30 - 5)/2 = 12.5

    artists = handler.create_artists(mock_legend, orig_handle, 0, 0, width, 10, fontsize, IdentityTransform())

    assert len(artists) == 2
    assert artists[0] is mock_artist1
    assert artists[1] is mock_artist2

    # Check create_artists called with correct divided geometry
    mock_handler1.create_artists.assert_called_once()
    args1, kwargs1 = mock_handler1.create_artists.call_args
    assert args1[2] == 0 # xdescent for first item
    assert args1[5] == expected_sub_width # width for first item

    mock_handler2.create_artists.assert_called_once()
    args2, kwargs2 = mock_handler2.create_artists.call_args
    assert args2[2] == 0 - (expected_sub_width + pad_px) # xdescent for second item
    assert args2[5] == expected_sub_width # width for second item

# --- Test HandlerPolyCollection ---

def test_handlerpolycollection_update_prop(mock_patch):
    handler = lh.HandlerPolyCollection()
    legend_handle = mock_patch # Use the mock patch as the legend handle
    mock_pc = MagicMock(spec=PolyCollection)
    mock_pc.get_facecolor.return_value = np.array([[0, 0, 1, 1]]) # Blue
    mock_pc.get_edgecolor.return_value = np.array([[1, 1, 0, 1]]) # Yellow
    mock_pc.get_hatchcolor.return_value = np.array([[0, 1, 1, 1]]) # Cyan
    mock_pc._original_facecolor = 'face'
    mock_pc._original_edgecolor = 'edge'
    mock_pc.get_fill.return_value = False
    mock_pc.get_hatch.return_value = '/'
    mock_pc.get_linewidths.return_value = [3.0]
    mock_pc.get_linestyles.return_value = ['dashed']
    mock_pc.get_transforms.return_value = [IdentityTransform()]
    mock_pc.get_figure.return_value = MagicMock(spec=Figure)

    handler._update_prop(legend_handle, mock_pc)

    assert legend_handle._facecolor == (0, 0, 1, 1)
    assert legend_handle._edgecolor == (1, 1, 0, 1)
    assert legend_handle._hatch_color == (0, 1, 1, 1)
    assert legend_handle._original_facecolor == 'face'
    assert legend_handle._original_edgecolor == 'edge'
    assert legend_handle._fill is False
    assert legend_handle._hatch == '/'
    legend_handle.set_linewidth.assert_called_once_with(3.0)
    legend_handle.set_linestyle.assert_called_once_with('dashed')
    legend_handle.set_transform.assert_called_once_with(IdentityTransform())
    legend_handle.set_figure.assert_called_once()

def test_handlerpolycollection_create_artists(mock_legend, mock_handlebox):
    handler = lh.HandlerPolyCollection()
    mock_pc = MagicMock(spec=PolyCollection)
    # Add necessary methods for update_prop to work
    mock_pc.get_facecolor = MagicMock(return_value=np.array([[0,0,0,0]]))
    mock_pc.get_edgecolor = MagicMock(return_value=np.array([[0,0,0,0]]))
    mock_pc.get_hatchcolor = MagicMock(return_value=np.array([[0,0,0,0]]))
    mock_pc._original_facecolor = 'none'
    mock_pc._original_edgecolor = 'none'
    mock_pc.get_fill = MagicMock(return_value=True)
    mock_pc.get_hatch = MagicMock(return_value=None)
    mock_pc.get_linewidths = MagicMock(return_value=[1.0])
    mock_pc.get_linestyles = MagicMock(return_value=['solid'])
    mock_pc.get_transforms = MagicMock(return_value=[IdentityTransform()])
    mock_pc.get_figure = MagicMock(return_value=MagicMock(spec=Figure))
    mock_pc.update_from = MagicMock() # Mock update_from

    artists = handler.create_artists(mock_legend, mock_pc, 0, 0, 20, 10, 10, IdentityTransform())
    assert len(artists) == 1
    p = artists[0]
    assert isinstance(p, Rectangle)
    # Check update_prop was called (indirectly via the mocks above)
    assert p.set_linewidth.call_count > 0 # Example check
