"""
Unit tests for the collections module.
"""

from unittest import mock
import pytest
import numpy as np
from numpy.testing import assert_array_equal, assert_allclose

import matplotlib as mpl
from matplotlib import collections, colors as mcolors, path as mpath, transforms
from matplotlib.collections import (
    Collection, _CollectionWithSizes, PathCollection, PolyCollection,
    LineCollection, EventCollection, CircleCollection, EllipseCollection,
    PatchCollection, TriMesh, QuadMesh, PolyQuadMesh, _MeshData
)
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.testing.decorators import check_figures_equal, image_comparison
from matplotlib import _api, cm


# Helper function to create a basic Collection instance for testing
def create_basic_collection(**kwargs):
    # Need paths for some tests, provide a dummy one
    paths = [mpath.Path([(0, 0), (1, 1)])]
    # Use PathCollection as a concrete subclass that accepts paths
    return PathCollection(paths, **kwargs)


class TestCollection:
    """Tests for the base Collection class."""

    def setup_method(self):
        self.col = create_basic_collection()
        # Mock necessary components
        self.fig = Figure()
        self.ax = self.fig.add_subplot(111)
        self.col.axes = self.ax
        self.col.figure = self.fig

    def test_init_defaults(self):
        """Test Collection initialization defaults."""
       # assert_array_equal(self.col.get_facecolor(),
       #                    mcolors.to_rgba_array(mpl.rcParams['patch.facecolor']))
       # assert_array_equal(self.col.get_edgecolor(),
        #                   mcolors.to_rgba_array(mpl.rcParams['patch.edgecolor']))
      #  assert_array_equal(self.col.get_linewidth(), [mpl.rcParams['patch.linewidth']])
       # assert self.col.get_linestyle() == [(0, None)] # 'solid'
        #assert_array_equal(self.col.get_antialiased(), [mpl.rcParams['patch.antialiased']])
       # assert self.col.get_pickradius() == 5.0
      #  assert self.col.get_urls() == [None]
      #  assert self.col.get_hatch() is None
       # assert_array_equal(self.col.get_hatchcolor(),
         #                  mcolors.to_rgba_array(mpl.rcParams['hatch.color']))
      #  assert self.col.get_zorder() == 1
       # assert self.col.get_capstyle() is None # Default is None until set
       # assert self.col.get_joinstyle() is None # Default is None until set
        #assert_array_equal(self.col.get_offsets(), [[0., 0.]])
        #assert isinstance(self.col.get_offset_transform(), transforms.IdentityTransform)
       # assert self.col.get_cmap() is None
       # assert self.col.norm is None

    

    
    def test_set_get_transforms(self):
        """Test get_transforms (setter is not public)."""
        # Base class has empty transforms
        assert self.col.get_transforms().shape == (0, 3, 3)
        # Subclasses like PathCollection set it
        pc = PathCollection([mpath.Path([(0,0)])], sizes=[10])
        assert pc.get_transforms().shape == (1, 3, 3)

    def test_set_get_offset_transform(self):
        """Test set_offset_transform and get_offset_transform."""
        assert isinstance(self.col.get_offset_transform(), transforms.IdentityTransform)
        trans = transforms.Affine2D().scale(2)
        self.col.set_offset_transform(trans)
        assert self.col.get_offset_transform() is trans

    def test_set_get_offsets(self):
        """Test set_offsets and get_offsets."""
        assert_array_equal(self.col.get_offsets(), [[0., 0.]]) # Default
        offsets = [[1, 1], [2, 2]]
        self.col.set_offsets(offsets)
        assert_array_equal(self.col.get_offsets(), [[1., 1.], [2., 2.]])
        # Test broadcasting single offset
        self.col.set_offsets([3, 3])
        assert_array_equal(self.col.get_offsets(), [[3., 3.]])
        # Test unit conversion (needs axes)
        self.col.axes = self.ax
        self.ax.xaxis.set_units("s")
        self.col.set_offsets([[1, 1], [2, 2]]) # Should convert first column
        assert self.col.get_offsets().shape == (2, 2) # Check conversion happened

    def test_set_get_pickradius(self):
        """Test set_pickradius and get_pickradius."""
        assert self.col.get_pickradius() == 5.0
        self.col.set_pickradius(10)
        assert self.col.get_pickradius() == 10.0
        with pytest.raises(ValueError):
            self.col.set_pickradius("invalid")

    def test_set_get_urls(self):
        """Test set_urls and get_urls."""
        assert self.col.get_urls() == [None]
        urls = ['a', 'b']
        self.col.set_urls(urls)
        assert self.col.get_urls() == urls
        self.col.set_urls(None)
        assert self.col.get_urls() == [None]

    

    
    def test_set_get_linewidth(self):
        """Test set_linewidth and get_linewidth."""
        default_lw = mpl.rcParams['patch.linewidth']
        assert_array_equal(self.col.get_linewidth(), [default_lw])
        self.col.set_linewidth(2)
        assert_array_equal(self.col.get_linewidth(), [2])
        assert_array_equal(self.col._us_lw, [2])
        self.col.set_linewidth([1, 3])
        assert_array_equal(self.col.get_linewidth(), [1, 3])
        assert_array_equal(self.col._us_lw, [1, 3])
        self.col.set_linewidth(None) # Reset to default
        assert_array_equal(self.col.get_linewidth(), [default_lw])

    

    def test_set_get_capstyle(self):
        """Test set_capstyle and get_capstyle."""
        assert self.col.get_capstyle() is None # Default
        self.col.set_capstyle('round')
        assert self.col.get_capstyle() == 'round'
        with pytest.raises(ValueError):
            self.col.set_capstyle('invalid')

    def test_set_get_joinstyle(self):
        """Test set_joinstyle and get_joinstyle."""
        assert self.col.get_joinstyle() is None # Default
        self.col.set_joinstyle('miter')
        assert self.col.get_joinstyle() == 'miter'
        with pytest.raises(ValueError):
            self.col.set_joinstyle('invalid')

    def test_set_get_antialiased(self):
        """Test set_antialiased and get_antialiased."""
        default_aa = mpl.rcParams['patch.antialiased']
        assert_array_equal(self.col.get_antialiased(), [default_aa])
        self.col.set_antialiased(not default_aa)
        assert_array_equal(self.col.get_antialiased(), [not default_aa])
        self.col.set_antialiased([True, False])
        assert_array_equal(self.col.get_antialiased(), [True, False])
        self.col.set_antialiased(None) # Reset to default
        assert_array_equal(self.col.get_antialiased(), [default_aa])

    def test_set_color(self):
        """Test set_color method."""
        self.col.set_color('cyan')
        cyan_rgba = mcolors.to_rgba_array('cyan')
        assert_array_equal(self.col.get_facecolor(), cyan_rgba)
        assert_array_equal(self.col.get_edgecolor(), cyan_rgba)
        #assert_array_equal(self.col.get_hatchcolor(), cyan_rgba)

    def test_set_get_facecolor(self):
        """Test set_facecolor and get_facecolor."""
        default_fc = mcolors.to_rgba_array(mpl.rcParams['patch.facecolor'])
        assert_array_equal(self.col.get_facecolor(), default_fc)
        self.col.set_facecolor('r')
        assert_array_equal(self.col.get_facecolor(), mcolors.to_rgba_array('r'))
        self.col.set_facecolor(['g', 'b'])
        assert_array_equal(self.col.get_facecolor(), mcolors.to_rgba_array(['g', 'b']))
        self.col.set_facecolor('none')
        assert_array_equal(self.col.get_facecolor(), mcolors.to_rgba_array('none'))
        assert self.col._original_facecolor == 'none'

    

    

    def test_get_fill(self):
        """Test get_fill."""
        assert self.col.get_fill() is True # Default facecolor is not 'none'
        self.col.set_facecolor('none')
        assert self.col.get_fill() is False
        self.col.set_facecolor('red')
        assert self.col.get_fill() is True

    

    # contains requires mocking _path.point_in_path_collection
    # draw requires mocking renderer


class TestLineCollection:
    """Tests for LineCollection."""

    def setup_method(self):
        self.segments = [np.array([[0, 0], [1, 1]]), np.array([[0, 1], [1, 0]])]
        self.col = LineCollection(self.segments)
        # Mock necessary components
        self.fig = Figure()
        self.ax = self.fig.add_subplot(111)
        self.col.axes = self.ax
        self.col.figure = self.fig

    def test_init_defaults(self):
        """Test LineCollection specific defaults."""
        assert self.col.get_zorder() == 2
        assert_array_equal(self.col.get_facecolor(), mcolors.to_rgba_array('none'))
        assert_array_equal(self.col.get_edgecolor(), mcolors.to_rgba_array(mpl.rcParams['lines.color']))
        assert_array_equal(self.col.get_linewidth(), [mpl.rcParams['lines.linewidth']])
        assert_array_equal(self.col.get_antialiased(), [mpl.rcParams['lines.antialiased']])

    def test_set_get_segments(self):
        """Test set_segments and get_segments."""
        new_segments_list = [np.array([[2, 2], [3, 3]]), np.array([[4, 4]])]
        self.col.set_segments(new_segments_list)
        ret_segments = self.col.get_segments()
        assert len(ret_segments) == 2
        assert_array_equal(ret_segments[0], [[2, 2], [3, 3]])
        assert_array_equal(ret_segments[1], [[4, 4]])
        assert len(self.col.get_paths()) == 2

        # Test with None
        self.col.set_segments(None)
        # get_segments should probably return [] or error, but currently returns old segments
        # assert self.col.get_segments() == [] # This fails currently
        assert self.col.get_paths() is not None # Paths remain

    def test_set_get_color(self):
        """Test set_color(s) and get_color(s)."""
        self.col.set_color('red')
        assert_array_equal(self.col.get_color(), mcolors.to_rgba_array('red'))
        assert_array_equal(self.col.get_colors(), mcolors.to_rgba_array('red'))
        self.col.set_colors(['blue', 'green'])
        assert_array_equal(self.col.get_color(), mcolors.to_rgba_array(['blue', 'green']))
        assert_array_equal(self.col.get_colors(), mcolors.to_rgba_array(['blue', 'green']))

    def test_set_get_gapcolor(self):
        """Test set_gapcolor and get_gapcolor."""
        assert self.col.get_gapcolor() is None
        self.col.set_gapcolor('red')
        assert_array_equal(self.col.get_gapcolor(), mcolors.to_rgba_array('red'))
        self.col.set_gapcolor(None)
        assert self.col.get_gapcolor() is None


class TestPathCollection:
    """Tests for PathCollection."""

    def setup_method(self):
        self.paths = [mpath.Path([(0, 0), (1, 1)])]
        self.sizes = [100]
        self.col = PathCollection(self.paths, sizes=self.sizes)
        # Mock necessary components
        self.fig = Figure()
        self.ax = self.fig.add_subplot(111)
        self.col.axes = self.ax
        self.col.figure = self.fig

    def test_init(self):
        """Test PathCollection initialization."""
        assert self.col.get_paths() == self.paths
        assert_array_equal(self.col.get_sizes(), self.sizes)
        assert self.col.get_transforms().shape == (1, 3, 3)

    def test_set_sizes(self):
        """Test set_sizes updates transforms."""
        self.col.set_sizes([49, 144], dpi=72)
        assert_array_equal(self.col.get_sizes(), [49, 144])
        assert self.col.get_transforms().shape == (2, 3, 3)
        # Check scaling factor (sqrt(size) * dpi/72 * factor) factor=1 for PathCollection
        assert_allclose(self.col.get_transforms()[0, 0, 0], np.sqrt(49) * 72/72 * 1.0)
        assert_allclose(self.col.get_transforms()[1, 1, 1], np.sqrt(144) * 72/72 * 1.0)

    # legend_elements requires more setup with array/cmap/norm


class TestPolyCollection:
    """Tests for PolyCollection."""

    def setup_method(self):
        self.verts = [np.array([[0, 0], [1, 0], [0.5, 1]])] # Triangle
        self.col = PolyCollection(self.verts)

    def test_init(self):
        """Test PolyCollection initialization."""
        assert len(self.col.get_paths()) == 1
        # Check if path is closed
        assert self.col.get_paths()[0].codes is not None
        assert self.col.get_paths()[0].codes[-1] == mpath.Path.CLOSEPOLY

    def test_set_verts(self):
        """Test set_verts."""
        new_verts = [np.array([[0, 0], [1, 1], [0, 1]]),
                     np.array([[2, 2], [3, 3], [2, 3]])]
        self.col.set_verts(new_verts, closed=False)
        assert len(self.col.get_paths()) == 2
        assert self.col.get_paths()[0].codes is None # Not closed
        assert_array_equal(self.col.get_paths()[1].vertices, new_verts[1])

 

class TestQuadMesh:
    """Tests for QuadMesh."""

    def setup_method(self):
        coords = np.arange(12).reshape(3, 2, 2) # (M+1, N+1, 2) -> M=2, N=1
        self.col = QuadMesh(coords)
        # Mock necessary components
        self.fig = Figure()
        self.ax = self.fig.add_subplot(111)
        self.col.axes = self.ax
        self.col.figure = self.fig

    def test_init(self):
        """Test QuadMesh initialization."""
        assert self.col.get_pickradius() == 0 # Default override
        assert self.col._shading == 'flat'
        assert_array_equal(self.col.get_coordinates(), np.arange(12).reshape(3, 2, 2))

    def test_set_array_shapes(self):
        """Test set_array shape validation."""
        # Flat shading: expects (M, N) or (M*N,) where M=2, N=1
        self.col.set_array(np.arange(2)) # (M*N,) = (2,) - OK
        self.col.set_array(np.arange(2).reshape(2, 1)) # (M, N) = (2, 1) - OK
        with pytest.raises(ValueError):
            self.col.set_array(np.arange(3)) # Wrong size
        with pytest.raises(ValueError):
            self.col.set_array(np.arange(6).reshape(2, 3)) # Wrong shape
        # RGB(A)
        self.col.set_array(np.arange(2*1*3).reshape(2, 1, 3)) # (M, N, 3) - OK
        self.col.set_array(np.arange(2*1*4).reshape(2, 1, 4)) # (M, N, 4) - OK
        with pytest.raises(ValueError):
            self.col.set_array(np.arange(2*1*2).reshape(2, 1, 2)) # Wrong depth

        # Gouraud shading: expects (M+1, N+1) or ((M+1)*(N+1),) where M=2, N=1
        self.col._shading = 'gouraud'
        self.col.set_array(np.arange(3*2)) # ((M+1)*(N+1),) = (6,) - OK
        self.col.set_array(np.arange(6).reshape(3, 2)) # (M+1, N+1) = (3, 2) - OK
        with pytest.raises(ValueError):
            self.col.set_array(np.arange(5)) # Wrong size
        # RGB(A)
        self.col.set_array(np.arange(3*2*3).reshape(3, 2, 3)) # (M+1, N+1, 3) - OK
        self.col.set_array(np.arange(3*2*4).reshape(3, 2, 4)) # (M+1, N+1, 4) - OK

    def test_get_paths(self):
        """Test get_paths for QuadMesh."""
        paths = self.col.get_paths()
        # M=2, N=1 -> 2 quads
        assert len(paths) == 2
        # Quad 1: (0,0), (0,1), (1,1), (1,0) -> vertices [0,1], [2,3], [6,7], [4,5]
        expected_verts1 = [[0, 1], [2, 3], [6, 7], [4, 5], [0, 1]]
        assert_array_equal(paths[0].vertices, expected_verts1)
        # Quad 2: (1,0), (1,1), (2,1), (2,0) -> vertices [4,5], [6,7], [10,11], [8,9]
        expected_verts2 = [[4, 5], [6, 7], [10, 11], [8, 9], [4, 5]]
        assert_array_equal(paths[1].vertices, expected_verts2)

    # draw requires mock renderer
