pytest"""
Unit tests for the bezier module.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
import warnings # Import warnings module
import math # Import math module

from matplotlib.bezier import (
    _comb, NonIntersectingPathException, get_intersection, get_normal_points,
    _de_casteljau1, split_de_casteljau,
    find_bezier_t_intersecting_with_closedpath, BezierSegment,
    split_bezier_intersecting_with_closedpath, split_path_inout,
    inside_circle, get_cos_sin, check_if_parallel, get_parallels,
    find_control_points, make_wedged_bezier2
)
from matplotlib.path import Path
from matplotlib import _api # Import _api


# Test helper functions first
def test_comb():
    """Test the _comb helper function."""
    assert _comb(5, 2) == 10
    assert _comb(5, 0) == 1
    assert _comb(5, 5) == 1
    assert _comb(5, 6) == 0
    assert _comb(10, 3) == 120
    # Test vectorized nature
    assert_array_equal(_comb(np.array([5, 6]), 2), np.array([10, 15]))


def test_get_intersection():
    """Test get_intersection function."""
    # Simple case: x=1 and y=1 intersection
    x, y = get_intersection(0, 1, 1, 0, 1, 0, 0, 1)
    assert_allclose((x, y), (1, 1))

    # Rotated case
    sqrt2_inv = 1 / np.sqrt(2)
    x, y = get_intersection(0, 0, sqrt2_inv, sqrt2_inv, 2, 0, -sqrt2_inv, sqrt2_inv)
    assert_allclose((x, y), (1, 1))

    # Parallel lines - should raise ValueError
    with pytest.raises(ValueError, match="Given lines do not intersect"):
        get_intersection(0, 0, 1, 0, 0, 1, 1, 0)

    # Anti-parallel lines - should raise ValueError
    with pytest.raises(ValueError, match="Given lines do not intersect"):
        get_intersection(0, 0, 1, 0, 0, 1, -1, 0)


def test_get_normal_points():
    """Test get_normal_points function."""
    # Line along x-axis
    x1, y1, x2, y2 = get_normal_points(1, 1, 1, 0, 2)
    assert_allclose((x1, y1, x2, y2), (1, 3, 1, -1))

    # Line along y-axis
    x1, y1, x2, y2 = get_normal_points(1, 1, 0, 1, 3)
    assert_allclose((x1, y1, x2, y2), (4, 1, -2, 1))

    # Line at 45 degrees
    sqrt2_inv = 1 / np.sqrt(2)
    x1, y1, x2, y2 = get_normal_points(0, 0, sqrt2_inv, sqrt2_inv, np.sqrt(2))
    assert_allclose((x1, y1, x2, y2), (-1, 1, 1, -1), atol=1e-15)

    # Zero length
    x1, y1, x2, y2 = get_normal_points(1, 2, 1, 0, 0)
    assert_allclose((x1, y1, x2, y2), (1, 2, 1, 2))


def test_de_casteljau1():
    """Test _de_casteljau1 helper function."""
    beta = np.array([[0, 0], [1, 1], [2, 0]])
    t = 0.5
    expected = np.array([[0.5, 0.5], [1.5, 0.5]])
    assert_allclose(_de_casteljau1(beta, t), expected)


def test_split_de_casteljau():
    """Test split_de_casteljau function."""
    # Quadratic Bezier
    beta = np.array([[0, 0], [1, 1], [2, 0]])
    t = 0.5
    left_expected = [[0, 0], [0.5, 0.5], [1, 0.5]]
    right_expected = [[1, 0.5], [1.5, 0.5], [2, 0]]
    left, right = split_de_casteljau(beta, t)
    assert_allclose(left, left_expected)
    assert_allclose(right, right_expected)

    # Cubic Bezier
    beta_cubic = np.array([[0, 0], [1, 1.5], [2, 1.5], [3, 0]])
    t = 0.5
    left_cubic_expected = [[0, 0], [0.5, 0.75], [1, 1.125], [1.5, 1.125]]
    right_cubic_expected = [[1.5, 1.125], [2, 1.125], [2.5, 0.75], [3, 0]]
    left_cubic, right_cubic = split_de_casteljau(beta_cubic, t)
    assert_allclose(left_cubic, left_cubic_expected)
    assert_allclose(right_cubic, right_cubic_expected)

    # Test t=0 and t=1
    left_t0, right_t0 = split_de_casteljau(beta, 0)
    assert_allclose(left_t0, [beta[0]] * 3)
    assert_allclose(right_t0, beta)

    left_t1, right_t1 = split_de_casteljau(beta, 1)
    assert_allclose(left_t1, beta)
    assert_allclose(right_t1, [beta[-1]] * 3)


class TestBezierSegment:
    """Test the BezierSegment class."""

    def test_init_and_properties(self):
        """Test initialization and basic properties."""
        points = np.array([[0, 0], [1, 1], [2, 0]])
        bz = BezierSegment(points)
        assert bz.degree == 2
        assert bz.dimension == 2
        assert_array_equal(bz.control_points, points)

        points_3d = np.array([[0, 0, 0], [1, 1, 1]])
        bz_3d = BezierSegment(points_3d)
        assert bz_3d.degree == 1
        assert bz_3d.dimension == 3
        assert_array_equal(bz_3d.control_points, points_3d)

    def test_call(self):
        """Test evaluating the Bezier curve."""
        # Linear
        points_lin = np.array([[0, 0], [2, 4]])
        bz_lin = BezierSegment(points_lin)
        assert_allclose(bz_lin(0), [0, 0])
        assert_allclose(bz_lin(1), [2, 4])
        assert_allclose(bz_lin(0.5), [1, 2])
        assert_allclose(bz_lin([0, 0.5, 1]), [[0, 0], [1, 2], [2, 4]])

        # Quadratic
        points_quad = np.array([[0, 0], [1, 2], [2, 0]])
        bz_quad = BezierSegment(points_quad)
        assert_allclose(bz_quad(0), [0, 0])
        assert_allclose(bz_quad(1), [2, 0])
        assert_allclose(bz_quad(0.5), [1, 1]) # B(0.5) = (P0 + 2P1 + P2)/4
        assert_allclose(bz_quad([0, 0.5, 1]), [[0, 0], [1, 1], [2, 0]])

        # Cubic
        points_cubic = np.array([[0, 0], [1, 3], [2, -3], [3, 0]])
        bz_cubic = BezierSegment(points_cubic)
        assert_allclose(bz_cubic(0), [0, 0])
        assert_allclose(bz_cubic(1), [3, 0])
        # B(0.5) = (P0 + 3P1 + 3P2 + P3)/8
        assert_allclose(bz_cubic(0.5), [1.5, 0])

    def test_point_at_t(self):
        """Test evaluating at a single point."""
        points_quad = np.array([[0, 0], [1, 2], [2, 0]])
        bz_quad = BezierSegment(points_quad)
        assert_allclose(bz_quad.point_at_t(0.5), (1, 1))

    def test_polynomial_coefficients(self):
        """Test polynomial_coefficients property."""
        # Linear: B(t) = (1-t)P0 + tP1 = P0 + t(P1-P0)
        points_lin = np.array([[1, 2], [3, 5]])
        bz_lin = BezierSegment(points_lin)
        expected_lin = np.array([[1, 2], [2, 3]]) # C0=P0, C1=P1-P0
        assert_allclose(bz_lin.polynomial_coefficients, expected_lin)

        # Quadratic: B(t) = (1-t)^2 P0 + 2(1-t)t P1 + t^2 P2
        # = (1-2t+t^2)P0 + (2t-2t^2)P1 + t^2 P2
        # = P0 + t(-2P0+2P1) + t^2(P0-2P1+P2)
        points_quad = np.array([[0, 0], [1, 2], [3, 0]])
        bz_quad = BezierSegment(points_quad)
        P0, P1, P2 = points_quad
        C0 = P0
        C1 = -2*P0 + 2*P1
        C2 = P0 - 2*P1 + P2
        expected_quad = np.array([C0, C1, C2])
        assert_allclose(bz_quad.polynomial_coefficients, expected_quad)

        # Test high order warning
        with pytest.warns(RuntimeWarning, match="Polynomial coefficients formula unstable"):
            points_high = np.random.rand(12, 2) # degree 11
            bz_high = BezierSegment(points_high)
            bz_high.polynomial_coefficients

    def test_axis_aligned_extrema(self):
        """Test axis_aligned_extrema method."""
        # Quadratic with max at t=0.5 for y-axis
        points_quad = np.array([[0, 0], [1, 2], [2, 0]])
        bz_quad = BezierSegment(points_quad)
        dims, dzeros = bz_quad.axis_aligned_extrema()
        assert_allclose(dims, [1]) # y-dimension
        assert_allclose(dzeros, [0.5])

        # Quadratic with min at t=0.5 for x-axis (rotated)
        points_quad_rot = np.array([[0, 0], [-2, 1], [0, 2]])
        bz_quad_rot = BezierSegment(points_quad_rot)
        dims_rot, dzeros_rot = bz_quad_rot.axis_aligned_extrema()
        assert_allclose(dims_rot, [0]) # x-dimension
        assert_allclose(dzeros_rot, [0.5])

        # Linear - no interior extrema
        points_lin = np.array([[0, 0], [2, 4]])
        bz_lin = BezierSegment(points_lin)
        dims_lin, dzeros_lin = bz_lin.axis_aligned_extrema()
        assert len(dims_lin) == 0
        assert len(dzeros_lin) == 0

        # Cubic - potentially two extrema per dimension
        points_cubic = np.array([[0, 0], [1, 3], [2, -3], [3, 0]])
        bz_cubic = BezierSegment(points_cubic)
        # Derivative coeffs: dCj = j * Cj[j]
        # dP/dt = 3(P1-P0) + 6t(P0-2P1+P2) + 3t^2(-P0+3P1-3P2+P3)
        # x': 3(1) + 6t(0-2+3) + 3t^2(0+3-9+3) = 3 + 6t - 9t^2 = 3(1+2t-3t^2) = -3(3t+1)(t-1) -> t=1 (not interior)
        # y': 3(3) + 6t(0-6-3) + 3t^2(0+9+9+0) = 9 - 54t + 54t^2 = 9(1-6t+6t^2)
        # roots of 6t^2-6t+1=0 are (6 +/- sqrt(36-24))/12 = (6 +/- sqrt(12))/12 = (6 +/- 2*sqrt(3))/12 = (3 +/- sqrt(3))/6
        # t approx (3 +/- 1.732)/6 -> 0.788, 0.211
        dims_cubic, dzeros_cubic = bz_cubic.axis_aligned_extrema()
        assert_array_equal(dims_cubic, [1, 1])
        assert_allclose(sorted(dzeros_cubic), sorted([(3 - np.sqrt(3)) / 6, (3 + np.sqrt(3)) / 6]))


def test_find_bezier_t_intersecting_with_closedpath():
    """Test find_bezier_t_intersecting_with_closedpath function."""
    # Simple linear bezier (line segment)
    bz = BezierSegment(np.array([[0, 0.5], [2, 0.5]]))
    # Circle centered at (1, 0.5) with radius 0.5
    inside = inside_circle(1, 0.5, 0.5)

    # Test normal intersection
    t0, t1 = find_bezier_t_intersecting_with_closedpath(
        bz.point_at_t, inside, 0., 1., tolerance=1e-6)
    # Intersection should be at x=0.5 and x=1.5, which corresponds to t=0.25 and t=0.75
    # Since it finds one intersection, let's check if the midpoint is close to 0.25 or 0.75
    mid_t = (t0 + t1) / 2
    assert np.isclose(mid_t, 0.25, atol=1e-5) or np.isclose(mid_t, 0.75, atol=1e-5)

    # Test when both points are inside
    with pytest.raises(NonIntersectingPathException):
        find_bezier_t_intersecting_with_closedpath(
            bz.point_at_t, inside, 0.3, 0.7, tolerance=1e-6)

    # Test when both points are outside
    with pytest.raises(NonIntersectingPathException):
        find_bezier_t_intersecting_with_closedpath(
            bz.point_at_t, inside, 0., 0.2, tolerance=1e-6)

    # Test edge case where start == middle or end == middle might occur
    # Use a large coordinate range and small tolerance
    bz_large = BezierSegment(np.array([[0, 0.5], [20000, 0.5]]))
    inside_large = inside_circle(10000, 0.5, 1)
    t0_large, t1_large = find_bezier_t_intersecting_with_closedpath(
        bz_large.point_at_t, inside_large, 0., 1., tolerance=1e-9)
    # Intersection at x=9999 and x=10001 -> t = 9999/20000 = 0.49995 and t = 10001/20000 = 0.50005
    mid_t_large = (t0_large + t1_large) / 2
    assert np.isclose(mid_t_large, 0.49995, atol=1e-8) or np.isclose(mid_t_large, 0.50005, atol=1e-8)


def test_split_bezier_intersecting_with_closedpath():
    """Test split_bezier_intersecting_with_closedpath function."""
    bezier = np.array([[0, 0.5], [1, 1.5], [2, 0.5]]) # Quadratic
    inside = inside_circle(1, 0.5, 0.5) # Circle center (1, 0.5), radius 0.5

    left, right = split_bezier_intersecting_with_closedpath(
        bezier, inside, tolerance=1e-6)

    # The intersection t should be where y=1 (top of circle)
    # B(t) = (1-t)^2 * [0, 0.5] + 2t(1-t) * [1, 1.5] + t^2 * [2, 0.5]
    # y(t) = 0.5(1-t)^2 + 3t(1-t) + 0.5t^2 = 0.5(1-2t+t^2) + 3t-3t^2 + 0.5t^2
    #      = 0.5 - t + 0.5t^2 + 3t - 3t^2 + 0.5t^2
    #      = 0.5 + 2t - 2t^2
    # Want y(t) = 1 => 0.5 + 2t - 2t^2 = 1 => 2t^2 - 2t + 0.5 = 0
    # => 4t^2 - 4t + 1 = 0 => (2t - 1)^2 = 0 => t = 0.5
    # So the split should happen near t=0.5
    bz = BezierSegment(bezier)
    # Calculate the midpoint t value from the split control points
    # For quadratic, the split point is left[-1] or right[0]
    # The t value corresponds to the average of the t values found by the intersection algorithm
    # We can approximate the intersection point by averaging the last point of left and first of right
    intersection_approx_x = (left[-1][0] + right[0][0]) / 2
    intersection_approx_y = (left[-1][1] + right[0][1]) / 2
    assert_allclose((intersection_approx_x, intersection_approx_y), [1.0, 1.0], atol=1e-5) # Check intersection point

    # Check control points (should match split_de_casteljau at t=0.5)
    left_expected, right_expected = split_de_casteljau(bezier, 0.5)
    assert_allclose(left, left_expected, atol=1e-5)
    assert_allclose(right, right_expected, atol=1e-5)


def test_split_path_inout():
    """Test split_path_inout function."""
    # Simple path intersecting a circle
    verts = np.array([[0., 0.5], [1., 1.5], [2., 0.5]])
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3] # Quadratic Bezier
    path = Path(verts, codes)
    inside = inside_circle(1., 0.5, 0.5) # Circle center (1, 0.5), radius 0.5

    path_in, path_out = split_path_inout(path, inside, tolerance=1e-6)

    # Expected split point is near (1, 1) (t=0.5 for the quadratic segment)
    # Path_in should go from (0, 0.5) to approx (1, 1)
    # Path_out should go from approx (1, 1) to (2, 0.5)

    assert path_in.codes[0] == Path.MOVETO
    assert len(path_in.codes) == 3 # MOVETO, CURVE3, CURVE3
    assert_allclose(path_in.vertices[0], [0, 0.5])
    assert_allclose(path_in.vertices[-1], [1.0, 1.0], atol=1e-5) # End near intersection

    assert path_out.codes[0] == Path.MOVETO
    assert len(path_out.codes) == 3 # MOVETO, CURVE3, CURVE3
    assert_allclose(path_out.vertices[0], [1.0, 1.0], atol=1e-5) # Start near intersection
    assert_allclose(path_out.vertices[-1], [2, 0.5])

    # Test reorder_inout=True (start point is outside)
    path_in_reorder, path_out_reorder = split_path_inout(
        path, inside, tolerance=1e-6, reorder_inout=True)
    # path_in should now be the segment originally outside
    assert_allclose(path_in_reorder.vertices[0], [1.0, 1.0], atol=1e-5)
    assert_allclose(path_in_reorder.vertices[-1], [2, 0.5])
    # path_out should now be the segment originally inside
    assert_allclose(path_out_reorder.vertices[0], [0, 0.5])
    assert_allclose(path_out_reorder.vertices[-1], [1.0, 1.0], atol=1e-5)

    # Test path with no codes
    path_nocode = Path(verts)
    path_in_nc, path_out_nc = split_path_inout(path_nocode, inside, tolerance=1e-6)
    assert path_in_nc.codes is None
    assert path_out_nc.codes is None
    assert_allclose(path_in_nc.vertices[-1], [1.0, 1.0], atol=1e-5)
    assert_allclose(path_out_nc.vertices[0], [1.0, 1.0], atol=1e-5)

    # Test path that doesn't intersect
    verts_nointersect = np.array([[0., 2.0], [1., 2.5], [2., 2.0]])
    path_nointersect = Path(verts_nointersect, codes)
    with pytest.raises(ValueError, match="The path does not intersect"):
        split_path_inout(path_nointersect, inside)


def test_inside_circle():
    """Test inside_circle function."""
    is_inside = inside_circle(1, 1, 2) # Center (1, 1), radius 2
    assert is_inside((1, 1)) is True  # Center
    assert is_inside((1, 2)) is True  # Inside
    assert is_inside((3, 1)) is False # On boundary (uses < r^2)
    assert is_inside((1, 3)) is False # On boundary
    assert is_inside((4, 1)) is False # Outside


def test_get_cos_sin():
    """Test get_cos_sin function."""
    # Horizontal line
    cos_t, sin_t = get_cos_sin(0, 0, 2, 0)
    assert_allclose((cos_t, sin_t), (1, 0))

    # Vertical line
    cos_t, sin_t = get_cos_sin(0, 0, 0, 3)
    assert_allclose((cos_t, sin_t), (0, 1))

    # Diagonal line
    cos_t, sin_t = get_cos_sin(0, 0, 1, 1)
    sqrt2_inv = 1 / np.sqrt(2)
    assert_allclose((cos_t, sin_t), (sqrt2_inv, sqrt2_inv))

    # Zero length line
    cos_t, sin_t = get_cos_sin(1, 1, 1, 1)
    assert_allclose((cos_t, sin_t), (0, 0))


def test_check_if_parallel():
    """Test check_if_parallel function."""
    # Parallel, same direction
    assert check_if_parallel(1, 1, 2, 2) == 1
    assert check_if_parallel(1, 0, 2, 0) == 1
    assert check_if_parallel(0, 1, 0, 2) == 1

    # Parallel, opposite direction
    assert check_if_parallel(1, 1, -1, -1) == -1
    assert check_if_parallel(1, 0, -2, 0) == -1
    assert check_if_parallel(0, 1, 0, -2) == -1

    # Not parallel
    assert check_if_parallel(1, 0, 0, 1) is False
    assert check_if_parallel(1, 1, 1, -1) is False

    # Tolerance
    tol = 1e-6
    assert check_if_parallel(1, 0, 1, tol/2, tolerance=tol) == 1
    assert check_if_parallel(1, 0, 1, tol*2, tolerance=tol) is False
    assert check_if_parallel(1, 0, -1, tol/2, tolerance=tol) == -1
    assert check_if_parallel(1, 0, -1, tol*2, tolerance=tol) is False


def test_get_parallels():
    """Test get_parallels function."""
    # Simple quadratic Bezier: (0,0) -> (1,1) -> (2,0)
    bezier2 = np.array([[0, 0], [1, 1], [2, 0]])
    width = 0.5

    path_left, path_right = get_parallels(bezier2, width)

    # Expected tangents at ends: (1,1)/sqrt(2) and (1,-1)/sqrt(2)
    # Expected normals: (-1,1)/sqrt(2) and (1,1)/sqrt(2)
    sqrt2_inv = 1 / np.sqrt(2)
    w_sqrt2 = width * sqrt2_inv

    # Check start points
    assert_allclose(path_left[0], [-w_sqrt2, w_sqrt2])
    assert_allclose(path_right[0], [w_sqrt2, -w_sqrt2])

    # Check end points
    assert_allclose(path_left[2], [2 + w_sqrt2, w_sqrt2])
    assert_allclose(path_right[2], [2 - w_sqrt2, -w_sqrt2])

    # Check middle control point (intersection of tangents from shifted points)
    # Line 1 (left): through (-w_sqrt2, w_sqrt2) with angle atan2(1,1)
    # Line 2 (left): through (2+w_sqrt2, w_sqrt2) with angle atan2(-1,1)
    # Intersection should be at x=1, y = w_sqrt2 + w_sqrt2 = 2*w_sqrt2 = width*sqrt(2)
    assert_allclose(path_left[1], [1, width * np.sqrt(2)])
    # Line 1 (right): through (w_sqrt2, -w_sqrt2) with angle atan2(1,1)
    # Line 2 (right): through (2-w_sqrt2, -w_sqrt2) with angle atan2(-1,1)
    # Intersection should be at x=1, y = -w_sqrt2 - w_sqrt2 = -width*sqrt(2)
    assert_allclose(path_right[1], [1, -width * np.sqrt(2)])

    # Test straight line case (collinear control points)
    bezier_straight = np.array([[0, 0], [1, 0], [2, 0]])
    with pytest.warns(_api.MatplotlibDeprecationWarning, match="Lines do not intersect"):
        pl_straight, pr_straight = get_parallels(bezier_straight, width)
    # Should produce parallel lines shifted vertically
    assert_allclose(pl_straight, [[0, width], [1, width], [2, width]])
    assert_allclose(pr_straight, [[0, -width], [1, -width], [2, -width]])


def test_find_control_points():
    """Test find_control_points function."""
    # Define points at t=0, 0.5, 1
    p0 = (0, 0)
    p05 = (1, 1)
    p1 = (2, 0)

    control_points = find_control_points(*p0, *p05, *p1)
    expected_control_points = [(0, 0), (1, 2), (2, 0)] # Matches the quadratic used elsewhere
    assert_allclose(control_points, expected_control_points)

    # Test another set
    p0 = (1, 1)
    p05 = (3, 0.5)
    p1 = (4, 2)
    # cmx = 0.5 * (4*3 - (1+4)) = 0.5 * (12 - 5) = 3.5
    # cmy = 0.5 * (4*0.5 - (1+2)) = 0.5 * (2 - 3) = -0.5
    control_points_2 = find_control_points(*p0, *p05, *p1)
    expected_control_points_2 = [(1, 1), (3.5, -0.5), (4, 2)]
    assert_allclose(control_points_2, expected_control_points_2)


def test_make_wedged_bezier2():
    """Test make_wedged_bezier2 function."""
    bezier2 = np.array([[0, 0], [1, 1], [2, 0]])
    width = 1.0
    w1, wm, w2 = 1.0, 0.5, 0.0 # Full width at start, half at mid, zero at end

    path_left, path_right = make_wedged_bezier2(bezier2, width, w1, wm, w2)

    # Check start points (width=1.0 * w1 = 1.0)
    sqrt2_inv = 1 / np.sqrt(2)
    assert_allclose(path_left[0], [-sqrt2_inv, sqrt2_inv])
    assert_allclose(path_right[0], [sqrt2_inv, -sqrt2_inv])

    # Check end points (width=1.0 * w2 = 0.0)
    assert_allclose(path_left[2], [2, 0])
    assert_allclose(path_right[2], [2, 0])

    # Check middle control point (derived from point at t=0.5 with width=1.0*wm=0.5)
    # Midpoint of curve at t=0.5 is (1, 1) for this Bezier.
    # Midpoint of segment (0,0)-(1,1) is (0.5, 0.5)
    # Midpoint of segment (1,1)-(2,0) is (1.5, 0.5)
    # Midpoint of midpoints (c123) is (1, 0.5)
    # Tangent at c123 is horizontal (angle 0)
    # Normal points at (1, 0.5) with width*wm = 0.5 are (1, 1) and (1, 0)
    # find_control_points(left_start, left_mid_normal, left_end)
    # find_control_points([-sqrt2_inv, sqrt2_inv], [1, 1], [2, 0])
    cmx_l = 0.5 * (4*1 - (-sqrt2_inv + 2)) # = 0.5 * (2 + sqrt2_inv) = 1 + sqrt2_inv/2
    cmy_l = 0.5 * (4*1 - (sqrt2_inv + 0)) # = 2 - sqrt2_inv/2
    assert_allclose(path_left[1], [1 + sqrt2_inv/2, 2 - sqrt2_inv/2])

    # find_control_points(right_start, right_mid_normal, right_end)
    # find_control_points([sqrt2_inv, -sqrt2_inv], [1, 0], [2, 0])
    cmx_r = 0.5 * (4*1 - (sqrt2_inv + 2)) # = 1 - sqrt2_inv/2
    cmy_r = 0.5 * (4*0 - (-sqrt2_inv + 0)) # = sqrt2_inv/2
    assert_allclose(path_right[1], [1 - sqrt2_inv/2, sqrt2_inv/2])
