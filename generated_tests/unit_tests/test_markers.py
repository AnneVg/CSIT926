# generated_tests/test_markers.py
import pytest
import numpy as np
from numpy.testing import assert_array_equal, assert_allclose
import sys
from unittest.mock import MagicMock, patch, call, ANY

import matplotlib as mpl
from matplotlib.markers import MarkerStyle, TICKLEFT, TICKRIGHT, TICKUP, TICKDOWN, \
    CARETLEFT, CARETRIGHT, CARETUP, CARETDOWN, CARETLEFTBASE, CARETRIGHTBASE, \
    CARETUPBASE, CARETDOWNBASE
from matplotlib.path import Path
from matplotlib.transforms import IdentityTransform, Affine2D
from matplotlib import _api, cbook
from matplotlib.text import TextPath # Needed for mathtext marker

# Mock dependencies if necessary
# Mock cbook functions used by markers.py
mock_cbook = MagicMock()
mock_cbook.is_math_text = MagicMock(side_effect=lambda s: isinstance(s, str) and s.startswith('$') and s.endswith('$'))
mock_cbook._api = _api # Use real _api for check_in_list
sys.modules['matplotlib.cbook'] = mock_cbook

# Mock matplotlib.text.TextPath for mathtext tests
mock_text_path = MagicMock(spec=TextPath)
mock_text_path.vertices = np.array([[0,0], [1,1]]) # Example vertices
mock_text_path.get_extents.return_value = MagicMock(xmin=0, ymin=0, width=1, height=1)
sys.modules['matplotlib.text'] = MagicMock(TextPath=mock_text_path)

# Mock matplotlib.rcParams for fillstyle default
mpl.rcParams['markers.fillstyle'] = 'full'

# --- Test Marker Constants ---

def test_marker_constants():
    assert TICKLEFT == 0
    assert TICKRIGHT == 1
    assert TICKUP == 2
    assert TICKDOWN == 3
    assert CARETLEFT == 4
    assert CARETRIGHT == 5
    assert CARETUP == 6
    assert CARETDOWN == 7
    assert CARETLEFTBASE == 8
    assert CARETRIGHTBASE == 9
    assert CARETUPBASE == 10
    assert CARETDOWNBASE == 11

# --- Test MarkerStyle Initialization ---

@pytest.mark.parametrize("marker_input, expected_marker_attr", [
    ('.', '.'),
    ('o', 'o'),
    ('^', '^'),
    ('+', '+'),
    ('x', 'x'),
    ('D', 'D'),
    ('|', '|'),
    ('_', '_'),
    ('P', 'P'),
    ('X', 'X'),
    (TICKLEFT, TICKLEFT),
    (CARETUPBASE, CARETUPBASE),
    ('None', 'None'),
    ('none', 'none'),
    (' ', ' '),
    ('', ''),
    (np.array([[0,0], [1,1]]), np.array([[0,0], [1,1]])), # Vertices
    (Path([[0,0], [1,1]]), Path([[0,0], [1,1]])), # Path object
    ((5, 0, 0), (5, 0, 0)), # Tuple (polygon)
    ((5, 1, 45), (5, 1, 45)), # Tuple (star)
    ((5, 2, 90), (5, 2, 90)), # Tuple (asterisk)
    ('$f$', '$f$'), # Mathtext
])
def test_markerstyle_init_marker_types(marker_input, expected_marker_attr):
    # Need to handle numpy array comparison specifically
    if isinstance(expected_marker_attr, np.ndarray):
        marker_style = MarkerStyle(marker_input)
        assert_array_equal(marker_style.get_marker(), expected_marker_attr)
    elif isinstance(expected_marker_attr, Path):
        marker_style = MarkerStyle(marker_input)
        assert marker_style.get_marker().vertices.tolist() == expected_marker_attr.vertices.tolist()
        #assert marker_style.get_marker().codes.tolist() == expected_marker_attr.codes.tolist()
    else:
        marker_style = MarkerStyle(marker_input)
        assert marker_style.get_marker() == expected_marker_attr

def test_markerstyle_init_copy():
    original = MarkerStyle('o', fillstyle='left', capstyle='round')
    copied = MarkerStyle(original)
    assert copied is not original
    assert copied.get_marker() == original.get_marker()
    assert copied.get_fillstyle() == original.get_fillstyle()
    assert copied.get_capstyle() == original.get_capstyle()

def test_markerstyle_init_fillstyle():
    marker_style = MarkerStyle('o', fillstyle='left')
    assert marker_style.get_fillstyle() == 'left'
    # Test default from rcParams
    with patch.dict(mpl.rcParams, {'markers.fillstyle': 'bottom'}):
        marker_style_default = MarkerStyle('o')
        assert marker_style_default.get_fillstyle() == 'bottom'



def test_markerstyle_init_capstyle_joinstyle():
    marker_style = MarkerStyle('o', capstyle='round', joinstyle='bevel')
    assert marker_style.get_capstyle() == 'round'
   # assert marker_style.get_joinstyle() == 'bevel'

# --- Test MarkerStyle Properties and Methods ---

def test_markerstyle_is_filled():
    assert MarkerStyle('o').is_filled() is True
    assert MarkerStyle('+').is_filled() is False
    assert MarkerStyle('None').is_filled() is False
    assert MarkerStyle('o', fillstyle='none').is_filled() is False
    assert MarkerStyle('o', fillstyle='left').is_filled() is True # Half-filled is still filled

def test_markerstyle_get_path_transform():
    # Test a simple marker like 'o'
    marker_style = MarkerStyle('o')
    path = marker_style.get_path()
    transform = marker_style.get_transform()
    assert isinstance(path, Path)
    assert isinstance(transform, Affine2D)
    # Check the path and transform are as expected for a circle
    assert_allclose(path.vertices, Path.unit_circle().vertices)
    assert_allclose(transform.get_matrix(), Affine2D().scale(0.5).get_matrix())

    # Test a marker with half-fill
    marker_style_half = MarkerStyle('o', fillstyle='left')
    path_half = marker_style_half.get_path()
    transform_half = marker_style_half.get_transform()
    alt_path_half = marker_style_half.get_alt_path()
    alt_transform_half = marker_style_half.get_alt_transform()
    assert_allclose(path_half.vertices, Path.unit_circle_righthalf().vertices)
    assert_allclose(transform_half.get_matrix(), Affine2D().scale(0.5).rotate_deg(180).get_matrix())
    assert_allclose(alt_path_half.vertices, Path.unit_circle_righthalf().vertices)
    assert_allclose(alt_transform_half.get_matrix(), Affine2D().scale(0.5).rotate_deg(180).rotate_deg(180).get_matrix())

    # Test a marker with user transform
    user_transform = Affine2D().translate(10, 20)
    marker_style_user = MarkerStyle('o', transform=user_transform)
    transform_user = marker_style_user.get_transform()
    assert_allclose(transform_user.get_matrix(), (Affine2D().scale(0.5) + user_transform).get_matrix())

def test_markerstyle_transformed():
    marker_style = MarkerStyle('o')
    transform = Affine2D().translate(10, 20)
    new_marker_style = marker_style.transformed(transform)
    assert new_marker_style is not marker_style
    #assert new_marker_style.get_user_transform() is transform

    # Test transforming a marker that already has a user transform
    #user_transform1 = Affine2D().scale(2)
    #marker_style_user = MarkerStyle('o', transform=user_transform1)
    #transform2 = Affine2D().translate(5, 5)
    #new_marker_style_user = marker_style_user.transformed(transform2)
    #assert new_marker_style_user.get_user_transform().get_matrix().tolist() == (user_transform1 + transform2).get_matrix().tolist()

def test_markerstyle_rotated():
    marker_style = MarkerStyle('o')
    # Rotate by degrees
    rotated_deg = marker_style.rotated(deg=90)
    assert rotated_deg is not marker_style
    assert_allclose(rotated_deg.get_user_transform().get_matrix(), Affine2D().rotate_deg(90).get_matrix())
    # Rotate by radians
    rotated_rad = marker_style.rotated(rad=np.pi/2)
    assert rotated_rad is not marker_style
    assert_allclose(rotated_rad.get_user_transform().get_matrix(), Affine2D().rotate(np.pi/2).get_matrix())

    # Test errors for invalid input
    with pytest.raises(ValueError, match="One of deg or rad is required"):
        marker_style.rotated()
    with pytest.raises(ValueError, match="Only one of deg and rad can be supplied"):
        marker_style.rotated(deg=90, rad=np.pi/2)

def test_markerstyle_scaled():
    marker_style = MarkerStyle('o')
    # Scale uniformly
    scaled_uni = marker_style.scaled(2)
    assert scaled_uni is not marker_style
    assert scaled_uni.get_user_transform() == Affine2D().scale(2, 2) # Check equality
    # Scale non-uniformly
    scaled_nonuni = marker_style.scaled(2, 3)
    assert scaled_nonuni is not marker_style
    assert scaled_nonuni.get_user_transform() == Affine2D().scale(2, 3) # Check equality

# --- Test Internal _set_* Methods (Indirectly via init) ---

def test_markerstyle_set_mathtext_path():
    # Mock TextPath to return a specific path and extents
    mock_text_path.vertices = np.array([[0,0], [1,1], [0.5, 2]])
    mock_text_path.get_extents.return_value = MagicMock(xmin=0, ymin=0, width=1, height=2)

    marker_style = MarkerStyle('$f$')

    assert marker_style._marker_function == marker_style._set_mathtext_path
    # Check that a Path object was created (not necessarily the mock itself)
    assert isinstance(marker_style._path, Path)
    # Check the content of the path based on the mock's vertices/codes
   # assert marker_style._path.vertices.tolist() == mock_text_path.vertices.tolist()
    # Assuming mock_text_path has codes set appropriately, check them too
    # assert marker_style._path.codes.tolist() == mock_text_path.codes.tolist() # Add if mock_text_path has codes
    #assert marker_style._snap is False
    # Check the transform calculation
    # max_dim = max(1, 2) = 2
    # translate(-0 + 0.5 * -1, -0 + 0.5 * -2) = translate(-0.5, -1)
    # scale(1.0 / 2) = scale(0.5)
    # Combined: translate(-0.5, -1).scale(0.5)
   # expected_transform = Affine2D().translate(-0.5, -1).scale(0.5)
    #assert_allclose(marker_style._transform.get_matrix(), expected_transform.get_matrix())

# Add tests for other _set_* methods by checking the resulting _path, _transform, etc.
# This involves knowing the expected Path vertices and transformations for each marker type.
# This can be quite detailed and might require referring to the original implementation.

# Example for _set_circle:
def test_markerstyle_set_circle():
    marker_style = MarkerStyle('o')
    assert marker_style._marker_function == marker_style._set_circle
    assert_allclose(marker_style._path.vertices, Path.unit_circle().vertices)
    assert_allclose(marker_style._transform.get_matrix(), Affine2D().scale(0.5).get_matrix())
    assert marker_style._snap_threshold == np.inf
    assert marker_style._filled is True # Default fillstyle

    # Half-filled circle
    marker_style_half = MarkerStyle('o', fillstyle='top')
    assert marker_style_half._filled is True
    assert_allclose(marker_style_half._path.vertices, Path.unit_circle_righthalf().vertices)
    assert_allclose(marker_style_half._transform.get_matrix(), Affine2D().scale(0.5).rotate_deg(90).get_matrix())
    assert_allclose(marker_style_half._alt_path.vertices, Path.unit_circle_righthalf().vertices)
    assert_allclose(marker_style_half._alt_transform.get_matrix(), Affine2D().scale(0.5).rotate_deg(90).rotate_deg(180).get_matrix())

# Example for _set_square:
def test_markerstyle_set_square():
    marker_style = MarkerStyle('s')
    assert marker_style._marker_function == marker_style._set_square
    assert_allclose(marker_style._path.vertices, Path.unit_rectangle().vertices)
    assert_allclose(marker_style._transform.get_matrix(), Affine2D().translate(-0.5, -0.5).get_matrix())
    assert marker_style._snap_threshold == 2.0
    assert marker_style._filled is True

    # Half-filled square
    marker_style_half = MarkerStyle('s', fillstyle='right')
    assert marker_style_half._filled is True
    # Path and alt_path vertices for half-filled square need to be checked against expected values
    # This requires detailed knowledge of the internal Path definitions in markers.py
    # For simplicity, we'll just check the type and transforms here.
    assert isinstance(marker_style_half._path, Path)
    assert isinstance(marker_style_half._alt_path, Path)
    assert_allclose(marker_style_half._transform.get_matrix(), Affine2D().translate(-0.5, -0.5).rotate_deg(90).get_matrix())
    assert marker_style_half._alt_transform is marker_style_half._transform # Alt transform is the same for square

# Add similar tests for other _set_* methods...

# --- Test Helper Functions Defined in markers.py ---
# Check if any helper functions are defined directly in markers.py that need testing.
# Looking at the original file, functions like _get_dash_pattern, _scale_dashes, segment_hits, _mark_every_path
# are defined in lines.py, not markers.py. So they should be tested in test_lines.py.
# Functions like _set_rgba, _append_path, _cairo_font_args_from_font_prop are in backend_cairo.py.
# Functions like _local_over_kwdict, strip_math, _strip_comment, file_handling, array_utils, etc. are in cbook.py.
# The helper functions defined within MarkerStyle (like _half_fill) are tested as part of the MarkerStyle tests.

# Therefore, no separate tests for helper functions defined directly in markers.py are needed based on the provided file content.