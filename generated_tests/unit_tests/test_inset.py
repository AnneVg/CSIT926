import pytest
from unittest.mock import MagicMock, patch, call
import numpy as np
from numpy.testing import assert_array_equal, assert_allclose

import matplotlib as mpl
# Prevent tests from trying to create UI windows
mpl.use('Agg')
from matplotlib import artist as martist
from matplotlib import transforms
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle, ConnectionPatch, PathPatch
from matplotlib.path import Path
from matplotlib.inset import InsetIndicator
from matplotlib import _api
from matplotlib import colors as mcolors # Import colors

# --- Fixtures ---

@pytest.fixture
def mock_ax():
    """Provides a mock Axes instance."""
    fig = MagicMock(spec=Figure)
    fig.transSubfigure = transforms.IdentityTransform() # Mock transform
    ax = MagicMock(spec=Axes)
    ax.figure = fig
    ax.patch = MagicMock() # Needed for some artist methods
    ax.transData = transforms.IdentityTransform() # Simple transform
    ax.transAxes = transforms.IdentityTransform()
    # Mock methods needed by InsetIndicator
    ax.xaxis = MagicMock()
    ax.yaxis = MagicMock()
    ax.xaxis.get_inverted.return_value = False
    ax.yaxis.get_inverted.return_value = False
    ax.get_figure.return_value = fig # For root=False case
    ax.get_window_extent = MagicMock(return_value=transforms.Bbox.from_bounds(0, 0, 100, 100))
    return ax

@pytest.fixture
def mock_inset_ax(mock_ax):
    """Provides a mock inset Axes instance."""
    inset_ax = MagicMock(spec=Axes)
    inset_ax.figure = mock_ax.figure # Share the same figure
    inset_ax.transAxes = transforms.IdentityTransform()
    inset_ax.get_xlim.return_value = (10, 20)
    inset_ax.get_ylim.return_value = (30, 40)
    # Mock position for connector visibility logic
    inset_ax.get_position.return_value = transforms.Bbox.from_bounds(0.6, 0.6, 0.2, 0.2)
    return inset_ax

# --- Test Initialization ---






def test_insetindicator_init_neither():
    with pytest.raises(ValueError, match="At least one of bounds or inset_ax"):
        InsetIndicator()

def test_insetindicator_init_zorder(mock_ax):
    indicator = InsetIndicator(bounds=[0,0,1,1], axes=mock_ax, zorder=10)
    assert indicator.zorder == 10


def test_insetindicator_axes_setter(mock_ax):
    indicator = InsetIndicator(bounds=[0,0,1,1])
    assert indicator.axes is None
    assert indicator.rectangle.axes is None
    indicator.axes = mock_ax
    assert indicator.axes is mock_ax
    #assert indicator.rectangle.axes is mock_ax

# --- Test Helper Methods ---

def test_bounds_from_inset_ax(mock_ax, mock_inset_ax):
    indicator = InsetIndicator(inset_ax=mock_inset_ax, axes=mock_ax)
    bounds = indicator._bounds_from_inset_ax()
    assert bounds == (10, 30, 10, 10) # (x0, y0, w, h) from mock_inset_ax limits

@patch('matplotlib.inset.ConnectionPatch')
def test_update_connectors(mock_conn_patch, mock_ax, mock_inset_ax):
    # Create mock connector instances that the constructor will return
    mock_connectors = [MagicMock(spec=ConnectionPatch) for _ in range(4)]
    mock_conn_patch.side_effect = mock_connectors

    indicator = InsetIndicator(bounds=[1, 2, 3, 4], inset_ax=mock_inset_ax, axes=mock_ax)
    indicator._connectors = [] # Ensure it's empty before test

    # Mock rectangle transform and bbox for visibility check
    indicator.rectangle.get_transform = MagicMock(return_value=transforms.IdentityTransform())
    indicator.rectangle.get_data_transform = MagicMock(return_value=transforms.IdentityTransform())
    # Place rectangle bbox such that different corners are chosen
    # Rectangle: x=1, y=2, w=3, h=4 -> bbox [1, 2, 4, 6]
    # Inset axes: bbox [0.6, 0.6, 0.8, 0.8] (relative to figure)
    # Mock figure transform to make comparison easy
    mock_ax.figure.transSubfigure = transforms.IdentityTransform()
    

# --- Test Properties ---

def test_insetindicator_rectangle_property(mock_ax):
    indicator = InsetIndicator(bounds=[0,0,1,1], axes=mock_ax)
    assert isinstance(indicator.rectangle, Rectangle)

@patch('matplotlib.inset.ConnectionPatch')
def test_insetindicator_connectors_property(mock_conn_patch, mock_ax, mock_inset_ax):
    # Create mock connector instances
    mock_connectors = [MagicMock(spec=ConnectionPatch) for _ in range(4)]
    mock_conn_patch.side_effect = mock_connectors

    # No inset_ax
    indicator1 = InsetIndicator(bounds=[0,0,1,1], axes=mock_ax)
    assert indicator1.connectors is None

    # With inset_ax
    indicator2 = InsetIndicator(inset_ax=mock_inset_ax, axes=mock_ax)
    # Mock transforms needed by _update_connectors
    indicator2.rectangle.get_transform = MagicMock(return_value=transforms.IdentityTransform())
    indicator2.rectangle.get_data_transform = MagicMock(return_value=transforms.IdentityTransform())
   
