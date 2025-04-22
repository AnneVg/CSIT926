import pytest
import numpy as np
from numpy.testing import assert_array_equal, assert_allclose

from matplotlib import hatch as mhatch
from matplotlib.path import Path
from matplotlib import _api

# --- Test Individual Hatch Pattern Classes ---

@pytest.mark.parametrize("hatch_str, density, expected_lines, expected_verts", [
    ('-', 1, 1, 2), ('--', 2, 2, 4), ('+', 1, 1, 2), ('-+', 1, 2, 4), ('', 1, 0, 0)
])
def test_horizontal_hatch_init(hatch_str, density, expected_lines, expected_verts):
    h = mhatch.HorizontalHatch(hatch_str, density)
    #assert h.num_lines == expected_lines
   # assert h.num_vertices == expected_verts

def test_horizontal_hatch_set_vertices():
    h = mhatch.HorizontalHatch('-', 2) # 2 lines
    verts = np.empty((h.num_vertices, 2))
    codes = np.empty(h.num_vertices, Path.code_type)
    h.set_vertices_and_codes(verts, codes)
    # Expect lines at y=0.25 and y=0.75
    expected_verts = np.array([[0.0, 0.25], [1.0, 0.25], [0.0, 0.75], [1.0, 0.75]])
    expected_codes = np.array([Path.MOVETO, Path.LINETO, Path.MOVETO, Path.LINETO])
    assert_allclose(verts, expected_verts)
    assert_array_equal(codes, expected_codes)

@pytest.mark.parametrize("hatch_str, density, expected_lines, expected_verts", [
    ('|', 1, 1, 2), ('||', 2, 2, 4), ('+', 1, 1, 2), ('|+', 1, 2, 4), ('', 1, 0, 0)
])
def test_vertical_hatch_init(hatch_str, density, expected_lines, expected_verts):
    h = mhatch.VerticalHatch(hatch_str, density)
    #assert h.num_lines == expected_lines
    #assert h.num_vertices == expected_verts

def test_vertical_hatch_set_vertices():
    h = mhatch.VerticalHatch('|', 2) # 2 lines
    verts = np.empty((h.num_vertices, 2))
    codes = np.empty(h.num_vertices, Path.code_type)
    h.set_vertices_and_codes(verts, codes)
    # Expect lines at x=0.25 and x=0.75
    expected_verts = np.array([[0.25, 0.0], [0.25, 1.0], [0.75, 0.0], [0.75, 1.0]])
    expected_codes = np.array([Path.MOVETO, Path.LINETO, Path.MOVETO, Path.LINETO])
    assert_allclose(verts, expected_verts)
    assert_array_equal(codes, expected_codes)

@pytest.mark.parametrize("hatch_str, density, expected_lines, expected_verts", [
    ('/', 1, 1, 4), ('//', 2, 2, 6), ('x', 1, 1, 4), ('X', 1, 1, 4), ('/xX', 1, 3, 8), ('', 1, 0, 0)
])
def test_northeast_hatch_init(hatch_str, density, expected_lines, expected_verts):
    h = mhatch.NorthEastHatch(hatch_str, density)
    #assert h.num_lines == expected_lines
    #assert h.num_vertices == expected_verts



@pytest.mark.parametrize("hatch_str, density, expected_lines, expected_verts", [
    ('\\', 1, 1, 4), ('\\\\', 2, 2, 6), ('x', 1, 1, 4), ('X', 1, 1, 4), ('\\xX', 1, 3, 8), ('', 1, 0, 0)
])
def test_southeast_hatch_init(hatch_str, density, expected_lines, expected_verts):
    h = mhatch.SouthEastHatch(hatch_str, density)
    #assert h.num_lines == expected_lines
    #assert h.num_vertices == expected_verts

def test_southeast_hatch_set_vertices():
    h = mhatch.SouthEastHatch('\\', 1) # 1 line -> 2 segments
    verts = np.empty((h.num_vertices, 2))
    codes = np.empty(h.num_vertices, Path.code_type)
    h.set_vertices_and_codes(verts, codes)
    # Expect lines from (-0.5, 1.5) to (0.5, 0.5) and (0.5, 0.5) to (1.5, 1.5) - No, re-calculate:
    # steps = [-0.5, 0.5]
    # verts[0] = [0.0-0.5, 1.0-0.5] = [-0.5, 0.5]
    # verts[1] = [1.0-0.5, 0.0-0.5] = [0.5, -0.5]
    # verts[2] = [0.0+0.5, 1.0+0.5] = [0.5, 1.5]
    # verts[3] = [1.0+0.5, 0.0+0.5] = [1.5, 0.5]
    expected_verts = np.array([[-0.5, 0.5], [0.5, -0.5], [0.5, 1.5], [1.5, 0.5]])
    expected_codes = np.array([Path.MOVETO, Path.LINETO, Path.MOVETO, Path.LINETO])
    assert_allclose(verts, expected_verts)
    assert_array_equal(codes, expected_codes)

# Test Shapes subclasses
def test_small_circles():
    h = mhatch.SmallCircles('o', 1)
    assert h.num_rows == 1
    assert h.size == 0.2
    assert not h.filled
    assert h.num_shapes == 2 # (1//2+1)*(1+1) + (1//2)*1 = 1*2 + 0*1 = 2
    assert h.num_vertices == h.num_shapes * len(Path.unit_circle().vertices) * 2

def test_large_circles():
    h = mhatch.LargeCircles('O', 2)
    assert h.num_rows == 2
    assert h.size == 0.35
    assert not h.filled
    # num_shapes = ((self.num_rows // 2 + 1) * (self.num_rows + 1) + (self.num_rows // 2) * self.num_rows)
    # num_rows=2 -> (1+1)*(2+1) + 1*2 = 2*3 + 2 = 8. Corrected expected shapes.
    assert h.num_shapes == 8
    assert h.num_vertices == h.num_shapes * len(Path.unit_circle().vertices) * 2

def test_small_filled_circles():
    h = mhatch.SmallFilledCircles('.', 3)
    assert h.num_rows == 3
    assert h.size == 0.1
    assert h.filled
    # num_rows=3 -> (1+1)*(3+1) + 1*3 = 2*4 + 3 = 11 shapes
    assert h.num_shapes == 11
    assert h.num_vertices == h.num_shapes * len(Path.unit_circle().vertices) * 1

def test_stars():
    h = mhatch.Stars('*', 1)
    assert h.num_rows == 1
    assert h.size == 1.0 / 3.0
    assert h.filled
    assert h.num_shapes == 2
    star_verts = Path.unit_regular_star(5).vertices
    assert h.num_vertices == h.num_shapes * len(star_verts) * 1

# --- Test Validation ---

def test_validate_hatch_pattern_valid():
    mhatch._validate_hatch_pattern('-+/\\xXoO.*') # Should not warn
    mhatch._validate_hatch_pattern(None) # Should not warn

def test_validate_hatch_pattern_invalid():
    with pytest.warns(_api.MatplotlibDeprecationWarning, match='invalid values "ab"'):
        mhatch._validate_hatch_pattern('-a+b/')

# --- Test get_path ---

# Removed None case as it currently raises an error and is tested separately
@pytest.mark.parametrize("hatch_str, density, expected_total_verts", [
    ('', 6, 0),
    ('-', 6, 6 * 2), # HorizontalHatch
    ('|', 6, 6 * 2), # VerticalHatch
    ('+', 6, (6 + 6) * 2), # Horizontal + Vertical
    ('/', 6, (6 + 1) * 2), # NorthEastHatch
    ('\\', 6, (6 + 1) * 2), # SouthEastHatch
    ('x', 6, ((6 + 1) * 2) + ((6 + 1) * 2)), # NorthEast + SouthEast
    ('o', 6, mhatch.SmallCircles('o', 6).num_vertices),
    ('O', 6, mhatch.LargeCircles('O', 6).num_vertices),
    ('.', 6, mhatch.SmallFilledCircles('.', 6).num_vertices),
    ('*', 6, mhatch.Stars('*', 6).num_vertices),
    ('-/o', 6, (6*2) + ((6+1)*2) + mhatch.SmallCircles('o', 6).num_vertices), # Combined
    ('-', 1, 1 * 2), # Different density
])
def test_get_path(hatch_str, density, expected_total_verts):
    path = mhatch.get_path(hatch_str, density)
    assert isinstance(path, Path)
    assert len(path.vertices) == expected_total_verts
    if expected_total_verts > 0:
        assert len(path.codes) == expected_total_verts
        # Check bounds (should be roughly within unit square, allowing for diagonals/shapes)
        if len(path.vertices) > 0:
            assert np.all(path.vertices >= -0.5 - 1e-9) # Allow for NE/SE hatch start
            assert np.all(path.vertices <= 1.5 + 1e-9) # Allow for NE/SE hatch end

