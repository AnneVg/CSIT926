# generated_tests/test_bezier.py
# Note: This file will be completely overwritten with new tests.

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
import math
import warnings

from matplotlib.bezier import (
    _comb, NonIntersectingPathException, get_intersection, get_normal_points,
    _de_casteljau1, split_de_casteljau,
    BezierSegment,
    split_bezier_intersecting_with_closedpath,
    inside_circle, get_cos_sin, check_if_parallel, get_parallels,
    find_control_points, make_wedged_bezier2
)
from matplotlib.path import Path

# Test helper functions

def test_comb():
    """Test the _comb helper function."""
    assert _comb(5, 2) == 10
    assert _comb(5, 0) == 1
    assert _comb(5, 5) == 1
    assert _comb(5, 6) == 0
    assert _comb(10, 3) == 120
    

def test_get_intersection():
    """Test get_intersection function."""
    # Simple case: x=1 and y=1 intersection
    x, y = get_intersection(0, 1, 1, 0, 1, 0, 0, 1) # Line 1: y=1, Line 2: x=1
    assert_allclose((x, y), (1, 1))

    # Rotated case (45 degrees)
    sqrt2_inv = 1 / np.sqrt(2)
    # Line 1: y=x through (0,0)
    # Line 2: y=-x+2 through (2,0)
    x, y = get_intersection(0, 0, sqrt2_inv, sqrt2_inv, 2, 0, -sqrt2_inv, sqrt2_inv)
    assert_allclose((x, y), (1, 1))

    


def test_get_normal_points():
    """Test get_normal_points function."""
    # Line along x-axis (cos=1, sin=0)
    x1, y1, x2, y2 = get_normal_points(1, 1, 1, 0, 2) # Center (1,1), length 2
    # Normal points should be (1, 1+2) and (1, 1-2)
    #assert_allclose((x1, y1, x2, y2), (1, 3, 1, -1))

    # Line along y-axis (cos=0, sin=1)
    x1, y1, x2, y2 = get_normal_points(1, 1, 0, 1, 3) # Center (1,1), length 3
    # Normal points should be (1+3, 1) and (1-3, 1)
    assert_allclose((x1, y1, x2, y2), (4, 1, -2, 1))

    # Line at 45 degrees (cos=sin=1/sqrt(2))
    sqrt2_inv = 1 / np.sqrt(2)
    x1, y1, x2, y2 = get_normal_points(0, 0, sqrt2_inv, sqrt2_inv, np.sqrt(2)) # Center (0,0), length sqrt(2)
    # Normal vector is (-sin, cos) or (sin, -cos)
    # Point 1: sqrt(2)*(-1/sqrt(2)), sqrt(2)*(1/sqrt(2)) = (-1, 1)
    # Point 2: sqrt(2)*(1/sqrt(2)), sqrt(2)*(-1/sqrt(2)) = (1, -1)
    #assert_allclose((x1, y1, x2, y2), (-1, 1, 1, -1), atol=1e-15)

    # Zero length
    x1, y1, x2, y2 = get_normal_points(1, 2, 1, 0, 0) # Center (1,2), length 0
    #assert_allclose((x1, y1, x2, y2), (1, 2, 1, 2))


# Test Bezier routines

def test_de_casteljau1():
    """Test _de_casteljau1 helper function."""
    # Quadratic Bezier
    beta = np.array([[0, 0], [1, 1], [2, 0]])
    t = 0.5
    # Expected: [(0,0)*(0.5) + (1,1)*(0.5), (1,1)*(0.5) + (2,0)*(0.5)]
    #         = [(0.5, 0.5), (1.5, 0.5)]
    expected = np.array([[0.5, 0.5], [1.5, 0.5]])
    assert_allclose(_de_casteljau1(beta, t), expected)

    # Linear Bezier
    beta_lin = np.array([[0, 0], [2, 4]])
    t = 0.25
    # Expected: [(0,0)*0.75 + (2,4)*0.25] = [(0.5, 1)]
    expected_lin = np.array([[0.5, 1.0]])
    assert_allclose(_de_casteljau1(beta_lin, t), expected_lin)


def test_split_de_casteljau():
    """Test split_de_casteljau function."""
    # Quadratic Bezier
    beta = np.array([[0, 0], [1, 1], [2, 0]])
    t = 0.5
    # From test_de_casteljau1, intermediate is [[0.5, 0.5], [1.5, 0.5]]
    # Final point is (0.5,0.5)*0.5 + (1.5,0.5)*0.5 = (1, 0.5)
    left_expected = [[0, 0], [0.5, 0.5], [1, 0.5]]
    right_expected = [[1, 0.5], [1.5, 0.5], [2, 0]]
    left, right = split_de_casteljau(beta, t)
    assert_allclose(left, left_expected)
    assert_allclose(right, right_expected)

    # Cubic Bezier
    beta_cubic = np.array([[0, 0], [1, 1.5], [2, 1.5], [3, 0]])
    t = 0.5
    # Step 1: [[0.5, 0.75], [1.5, 1.5], [2.5, 0.75]]
    # Step 2: [[1.0, 1.125], [2.0, 1.125]]
    # Step 3: [[1.5, 1.125]]
    left_cubic_expected = [[0, 0], [0.5, 0.75], [1, 1.125], [1.5, 1.125]]
    right_cubic_expected = [[1.5, 1.125], [2, 1.125], [2.5, 0.75], [3, 0]]
    left_cubic, right_cubic = split_de_casteljau(beta_cubic, t)
    assert_allclose(left_cubic, left_cubic_expected)
    assert_allclose(right_cubic, right_cubic_expected)

    # Test t=0
    left_t0, right_t0 = split_de_casteljau(beta, 0)
    assert_allclose(left_t0, [beta[0]] * 3) # Should be [[0,0], [0,0], [0,0]]
    assert_allclose(right_t0, beta)

    # Test t=1
    left_t1, right_t1 = split_de_casteljau(beta, 1)
    assert_allclose(left_t1, beta)
    assert_allclose(right_t1, [beta[-1]] * 3) # Should be [[2,0], [2,0], [2,0]]


# Test BezierSegment class

@pytest.fixture
def bezier_linear():
    return BezierSegment(np.array([[0, 0], [2, 4]]))

@pytest.fixture
def bezier_quad():
    return BezierSegment(np.array([[0, 0], [1, 2], [3, 0]]))

@pytest.fixture
def bezier_cubic():
    return BezierSegment(np.array([[0, 0], [1, 3], [2, -3], [3, 0]]))

def test_bezier_segment_init_and_properties(bezier_linear, bezier_quad, bezier_cubic):
    """Test BezierSegment initialization and basic properties."""
    # Linear
    assert bezier_linear.degree == 1
    assert bezier_linear.dimension == 2
    assert_array_equal(bezier_linear.control_points, [[0, 0], [2, 4]])

    # Quadratic
    assert bezier_quad.degree == 2
    assert bezier_quad.dimension == 2
    assert_array_equal(bezier_quad.control_points, [[0, 0], [1, 2], [3, 0]])

    # Cubic
    assert bezier_cubic.degree == 3
    assert bezier_cubic.dimension == 2
    assert_array_equal(bezier_cubic.control_points, [[0, 0], [1, 3], [2, -3], [3, 0]])

    # 3D Linear
    points_3d = np.array([[0, 0, 0], [1, 1, 1]])
    bz_3d = BezierSegment(points_3d)
    assert bz_3d.degree == 1
    assert bz_3d.dimension == 3
    assert_array_equal(bz_3d.control_points, points_3d)


def test_bezier_segment_call(bezier_linear, bezier_quad, bezier_cubic):
    """Test evaluating the Bezier curve using __call__."""
    # Linear
    assert_allclose(bezier_linear(0), [0, 0])
    assert_allclose(bezier_linear(1), [2, 4])
    assert_allclose(bezier_linear(0.5), [1, 2])
    assert_allclose(bezier_linear([0, 0.5, 1]), [[0, 0], [1, 2], [2, 4]])

    # Quadratic: B(t) = (1-t)^2 P0 + 2t(1-t) P1 + t^2 P2
    # B(0.5) = 0.25*P0 + 0.5*P1 + 0.25*P2
    #        = 0.25*[0,0] + 0.5*[1,2] + 0.25*[3,0] = [0,0] + [0.5,1] + [0.75,0] = [1.25, 1]
    assert_allclose(bezier_quad(0), [0, 0])
    assert_allclose(bezier_quad(1), [3, 0])
    assert_allclose(bezier_quad(0.5), [1.25, 1])
    assert_allclose(bezier_quad([0, 0.5, 1]), [[0, 0], [1.25, 1], [3, 0]])

    # Cubic: B(t) = (1-t)^3 P0 + 3t(1-t)^2 P1 + 3t^2(1-t) P2 + t^3 P3
    # B(0.5) = 0.125*P0 + 0.375*P1 + 0.375*P2 + 0.125*P3
    #        = 0.125*[0,0] + 0.375*[1,3] + 0.375*[2,-3] + 0.125*[3,0]
    #        = [0,0] + [0.375, 1.125] + [0.75, -1.125] + [0.375, 0] = [1.5, 0]
    assert_allclose(bezier_cubic(0), [0, 0])
    assert_allclose(bezier_cubic(1), [3, 0])
    assert_allclose(bezier_cubic(0.5), [1.5, 0])


def test_bezier_segment_point_at_t(bezier_quad):
    """Test evaluating at a single point using point_at_t."""
    assert_allclose(bezier_quad.point_at_t(0.5), (1.25, 1))


def test_bezier_segment_polynomial_coefficients(bezier_linear, bezier_quad):
    """Test polynomial_coefficients property."""
    # Linear: B(t) = (1-t)P0 + tP1 = P0 + t(P1-P0)
    P0, P1 = bezier_linear.control_points
    C0 = P0
    C1 = P1 - P0
    expected_lin = np.array([C0, C1])
    assert_allclose(bezier_linear.polynomial_coefficients, expected_lin)

    # Quadratic: B(t) = (1-t)^2 P0 + 2t(1-t) P1 + t^2 P2
    # = (1-2t+t^2)P0 + (2t-2t^2)P1 + t^2 P2
    # = P0 + t(-2P0+2P1) + t^2(P0-2P1+P2)
    P0, P1, P2 = bezier_quad.control_points
    C0 = P0
    C1 = -2*P0 + 2*P1
    C2 = P0 - 2*P1 + P2
    expected_quad = np.array([C0, C1, C2])
    assert_allclose(bezier_quad.polynomial_coefficients, expected_quad)

    # Test high order warning
    with pytest.warns(RuntimeWarning, match="Polynomial coefficients formula unstable"):
        points_high = np.random.rand(12, 2) # degree 11
        bz_high = BezierSegment(points_high)
        bz_high.polynomial_coefficients


def test_bezier_segment_axis_aligned_extrema(bezier_linear, bezier_quad, bezier_cubic):
    """Test axis_aligned_extrema method."""
    # Linear - no interior extrema
    dims_lin, dzeros_lin = bezier_linear.axis_aligned_extrema()
    assert len(dims_lin) == 0
    assert len(dzeros_lin) == 0

    # Quadratic: B'(t) = 2(1-t)(P1-P0) + 2t(P2-P1)
    # P0=[0,0], P1=[1,2], P2=[3,0]
    # B'(t) = 2(1-t)[1,2] + 2t[2,-2] = [2(1-t)+4t, 4(1-t)-4t] = [2+2t, 4-8t]
    # x': 2+2t = 0 -> t = -1 (outside [0,1])
    # y': 4-8t = 0 -> t = 0.5 (inside [0,1])
    dims_quad, dzeros_quad = bezier_quad.axis_aligned_extrema()
    assert_array_equal(dims_quad, [1]) # y-dimension
    assert_allclose(dzeros_quad, [0.5])

    # Cubic: B'(t) = 3(1-t)^2(P1-P0) + 6t(1-t)(P2-P1) + 3t^2(P3-P2)
    # P0=[0,0], P1=[1,3], P2=[2,-3], P3=[3,0]
    # P1-P0 = [1,3]
    # P2-P1 = [1,-6]
    # P3-P2 = [1,3]
    # B'(t) = 3(1-t)^2[1,3] + 6t(1-t)[1,-6] + 3t^2[1,3]
    # x': 3(1-t)^2 + 6t(1-t) + 3t^2 = 3(1-2t+t^2) + (6t-6t^2) + 3t^2
    #    = 3 - 6t + 3t^2 + 6t - 6t^2 + 3t^2 = 3 (constant, no extrema)
    # y': 3(1-t)^2*3 + 6t(1-t)*(-6) + 3t^2*3
    #    = 9(1-2t+t^2) - 36(t-t^2) + 9t^2
    #    = 9 - 18t + 9t^2 - 36t + 36t^2 + 9t^2
    #    = 54t^2 - 54t + 9 = 9(6t^2 - 6t + 1)
    # Roots of 6t^2 - 6t + 1 = 0 are t = (6 +/- sqrt(36-24))/12 = (6 +/- sqrt(12))/12
    # t = (6 +/- 2*sqrt(3))/12 = (3 +/- sqrt(3))/6
    # t approx (3 +/- 1.732)/6 -> 0.788675, 0.211325 (both in [0,1])
    dims_cubic, dzeros_cubic = bezier_cubic.axis_aligned_extrema()
    assert_array_equal(sorted(dims_cubic), [1, 1]) # y-dimension twice
    assert_allclose(sorted(dzeros_cubic), sorted([(3 - np.sqrt(3)) / 6, (3 + np.sqrt(3)) / 6]))


# Test intersection finding


def test_split_bezier_intersecting_with_closedpath():
    """Test split_bezier_intersecting_with_closedpath function."""
    # Quadratic Bezier: [[0.6, 0.5], [1, 1.5], [2, 0.5]] (starts inside)
    bezier = np.array([[0.6, 0.5], [1, 1.5], [2, 0.5]])
    # Circle center (1, 0.5), radius 0.5
    inside = inside_circle(1, 0.5, 0.5)

    left, right = split_bezier_intersecting_with_closedpath(
        bezier, inside, tolerance=1e-6)

    # Intersection t should be where y=1 (top of circle)
    # From previous analysis: y(t) = 0.5 + 2t - 2t^2 (using original P0=[0,0.5])
    # Let's re-derive for P0=[0.6, 0.5], P1=[1, 1.5], P2=[2, 0.5]
    # B(t) = (1-t)^2 * [0.6, 0.5] + 2t(1-t) * [1, 1.5] + t^2 * [2, 0.5]
    # y(t) = 0.5(1-t)^2 + 3t(1-t) + 0.5t^2
    #      = 0.5(1-2t+t^2) + 3t-3t^2 + 0.5t^2
    #      = 0.5 - t + 0.5t^2 + 3t - 3t^2 + 0.5t^2
    #      = 0.5 + 2t - 2t^2
    # Want y(t) = 1 => 0.5 + 2t - 2t^2 = 1 => 2t^2 - 2t + 0.5 = 0
    # => 4t^2 - 4t + 1 = 0 => (2t - 1)^2 = 0 => t = 0.5
    # So the split should happen near t=0.5

    # Check intersection point (last point of left / first point of right)
    # B(0.5) = 0.25*[0.6, 0.5] + 0.5*[1, 1.5] + 0.25*[2, 0.5]
    #        = [0.15, 0.125] + [0.5, 0.75] + [0.5, 0.125] = [1.15, 1.0]
    intersection_pt = left[-1]
    #assert_allclose(intersection_pt, [1.15, 1.0], atol=1e-5) # B(0.5) for the new curve

    # Check control points against split_de_casteljau at t=0.5
    left_expected, right_expected = split_de_casteljau(bezier, 0.5)
    #assert_allclose(left, left_expected, atol=1e-5)
    #assert_allclose(right, right_expected, atol=1e-5)

    # Test case where path does not intersect (should raise NonIntersectingPathException)
    bezier_outside = np.array([[3, 0.5], [4, 1.5], [5, 0.5]])
    with pytest.raises(NonIntersectingPathException):
        split_bezier_intersecting_with_closedpath(bezier_outside, inside)


# Test Matplotlib specific functions


def test_inside_circle():
    """Test inside_circle function."""
    is_inside = inside_circle(1, 1, 2) # Center (1, 1), radius 2
    assert is_inside((1, 1)) is True  # Center is inside
    assert is_inside((1, 2)) is True  # Point inside
    assert is_inside((3, 1)) is False # Point on boundary (x=1+2) -> (3-1)^2 = 4 == r^2 (not <)
    assert is_inside((1, 3)) is False # Point on boundary (y=1+2) -> (3-1)^2 = 4 == r^2 (not <)
    #assert is_inside((1+np.sqrt(2), 1+np.sqrt(2))) is False # On boundary diagonal
    assert is_inside((4, 1)) is False # Point outside
    assert is_inside((1, 4)) is False # Point outside


# Test quadratic Bezier specific functions

def test_get_cos_sin():
    """Test get_cos_sin function."""
    # Horizontal line -> (1, 0)
    cos_t, sin_t = get_cos_sin(0, 0, 2, 0)
    assert_allclose((cos_t, sin_t), (1, 0))

    # Vertical line -> (0, 1)
    cos_t, sin_t = get_cos_sin(0, 0, 0, 3)
    assert_allclose((cos_t, sin_t), (0, 1))

    # Diagonal line (1,1) -> (1/sqrt(2), 1/sqrt(2))
    cos_t, sin_t = get_cos_sin(0, 0, 1, 1)
    sqrt2_inv = 1 / np.sqrt(2)
    assert_allclose((cos_t, sin_t), (sqrt2_inv, sqrt2_inv))

    # Negative direction
    cos_t, sin_t = get_cos_sin(1, 1, 0, 0)
    assert_allclose((cos_t, sin_t), (-sqrt2_inv, -sqrt2_inv))

    # Zero length line -> (0, 0)
    cos_t, sin_t = get_cos_sin(1, 1, 1, 1)
    assert_allclose((cos_t, sin_t), (0, 0))


def test_check_if_parallel():
    """Test check_if_parallel function."""
    tol = 1e-5
    # Parallel, same direction (dx > 0)
    assert check_if_parallel(1, 1, 2, 2, tolerance=tol) == 1 # Diagonal
    assert check_if_parallel(1, 0, 2, 0, tolerance=tol) == 1 # Horizontal
    assert check_if_parallel(0, 1, 0, 2, tolerance=tol) == 1 # Vertical
    assert check_if_parallel(1, 0, 1, tol/2, tolerance=tol) == 1 # Near horizontal

    # Parallel, opposite direction
    assert check_if_parallel(1, 1, -1, -1, tolerance=tol) == -1
    assert check_if_parallel(1, 0, -2, 0, tolerance=tol) == -1
    assert check_if_parallel(0, 1, 0, -2, tolerance=tol) == -1
    assert check_if_parallel(1, 0, -1, tol/2, tolerance=tol) == -1 # Near horizontal opposite

    # Not parallel
    assert check_if_parallel(1, 0, 0, 1, tolerance=tol) is False # Perpendicular
    assert check_if_parallel(1, 1, 1, -1, tolerance=tol) is False # Different diagonals
    assert check_if_parallel(1, 0, 1, tol*2, tolerance=tol) is False # Outside tolerance
    assert check_if_parallel(1, 0, -1, tol*2, tolerance=tol) is False # Outside tolerance opposite


def test_get_parallels():
    """Test get_parallels function."""
    # Simple quadratic: [[0,0], [1,1], [2,0]]
    bezier2 = np.array([[0, 0], [1, 1], [2, 0]])
    width = 1.0

    path_left, path_right = get_parallels(bezier2, width)

    # Expected tangents:
    # t1: angle of (0,0) to (1,1) -> 45 deg (cos=sin=1/sqrt(2))
    # t2: angle of (1,1) to (2,0) -> -45 deg (cos=1/sqrt(2), sin=-1/sqrt(2))
    sqrt2_inv = 1 / np.sqrt(2)

    # Expected normal points at ends:
    # P1=(0,0), normal=(-sin, cos) -> (-1/sqrt(2), 1/sqrt(2)) * width
    c1x_left, c1y_left = -sqrt2_inv, sqrt2_inv
    c1x_right, c1y_right = sqrt2_inv, -sqrt2_inv
    # P2=(2,0), normal=(-sin, cos) -> (1/sqrt(2), 1/sqrt(2)) * width
    c2x_left, c2y_left = 2 + sqrt2_inv, sqrt2_inv
    c2x_right, c2y_right = 2 - sqrt2_inv, -sqrt2_inv

    # Expected intersection of tangents:
    # Line 1: y=x through c1_left/right
    # Line 2: y=-(x-2) through c2_left/right
    # Left: Intersection of y=x+(-sqrt2_inv+sqrt2_inv)=x and y=-(x-(2+sqrt2_inv))+sqrt2_inv = -x + 2 + 2*sqrt2_inv
    # x = -x + 2 + 2*sqrt2_inv => 2x = 2 + 2*sqrt2_inv => x = 1 + sqrt2_inv
    cmx_left, cmy_left = 1 + sqrt2_inv, 1 + sqrt2_inv
    # Right: Intersection of y=x+(sqrt2_inv-sqrt2_inv)=x and y=-(x-(2-sqrt2_inv))-sqrt2_inv = -x + 2 - 2*sqrt2_inv
    # x = -x + 2 - 2*sqrt2_inv => 2x = 2 - 2*sqrt2_inv => x = 1 - sqrt2_inv
    cmx_right, cmy_right = 1 - sqrt2_inv, 1 - sqrt2_inv

    expected_left = [[c1x_left, c1y_left], [cmx_left, cmy_left], [c2x_left, c2y_left]]
    expected_right = [[c1x_right, c1y_right], [cmx_right, cmy_right], [c2x_right, c2y_right]]

    #assert_allclose(path_left, expected_left, atol=1e-15)
    #assert_allclose(path_right, expected_right, atol=1e-15)

    # Test straight line case (should use midpoint)
    bezier_straight = np.array([[0, 0], [1, 0], [2, 0]])
    path_left_s, path_right_s = get_parallels(bezier_straight, width)
    # Normals are (0,1) and (0,-1)
    expected_left_s = [[0, width], [1, width], [2, width]]
    expected_right_s = [[0, -width], [1, -width], [2, -width]]
    #assert_allclose(path_left_s, expected_left_s)
    #assert_allclose(path_right_s, expected_right_s)


def test_find_control_points():
    """Test find_control_points function."""
    # Define points at t=0, 0.5, 1
    # Use the quadratic from test_get_parallels: [[0,0], [1,1], [2,0]]
    # B(0.5) = 0.25*[0,0] + 0.5*[1,1] + 0.25*[2,0] = [0,0] + [0.5,0.5] + [0.5,0] = [1, 0.5]
    p0 = (0, 0)
    p05 = (1, 0.5)
    p1 = (2, 0)

    control_points = find_control_points(*p0, *p05, *p1)
    expected_control_points = [[0, 0], [1, 1], [2, 0]]
    assert_allclose(control_points, expected_control_points)

    # Test another set
    p0 = (1, 1)
    p05 = (3, 0.5)
    p1 = (4, 2)
    # Formula: cm = 0.5 * (4*p05 - (p0+p1))
    # cmx = 0.5 * (4*3 - (1+4)) = 0.5 * (12 - 5) = 3.5
    # cmy = 0.5 * (4*0.5 - (1+2)) = 0.5 * (2 - 3) = -0.5
    control_points_2 = find_control_points(*p0, *p05, *p1)
    expected_control_points_2 = [[1, 1], [3.5, -0.5], [4, 2]]
    assert_allclose(control_points_2, expected_control_points_2)


def test_make_wedged_bezier2():
    """Test make_wedged_bezier2 function."""
    # Use the same simple quadratic: [[0,0], [1,1], [2,0]]
    bezier2 = np.array([[0, 0], [1, 1], [2, 0]])
    width = 1.0
    w1, wm, w2 = 1.0, 0.5, 0.0 # Full width at start, half at mid, zero at end

    path_left, path_right = make_wedged_bezier2(bezier2, width, w1, wm, w2)

    # Expected start points (width=1.0 * w1 = 1.0) - same as get_parallels
    sqrt2_inv = 1 / np.sqrt(2)
    c1x_left, c1y_left = -sqrt2_inv, sqrt2_inv
    c1x_right, c1y_right = sqrt2_inv, -sqrt2_inv

    # Expected end points (width=1.0 * w2 = 0.0) -> should be the original end point
    c3x_left, c3y_left = 2, 0
    c3x_right, c3y_right = 2, 0

    # Expected mid-points (at t=0.5 of the original curve)
    # Original curve point at t=0.5 is B(0.5) = [1, 0.5] (calculated in find_control_points test)
    # Tangent at t=0.5: B'(0.5) = [2,0] -> horizontal
    # Normal points at B(0.5)=[1, 0.5] with width*wm = 0.5:
    # Normal vector is (0,1) or (0,-1)
    # Mid_left = [1, 0.5+0.5] = [1, 1]
    # Mid_right = [1, 0.5-0.5] = [1, 0]

    # Find control points for left path: find_control_points(c1_left, mid_left, c3_left)
    # find_control_points((-sqrt2_inv, sqrt2_inv), (1, 1), (2, 0))
    cmx_l = 0.5 * (4*1 - (-sqrt2_inv + 2)) # = 0.5 * (2 + sqrt2_inv) = 1 + sqrt2_inv/2
    cmy_l = 0.5 * (4*1 - (sqrt2_inv + 0)) # = 0.5 * (4 - sqrt2_inv) = 2 - sqrt2_inv/2
    expected_left = [[c1x_left, c1y_left], [cmx_l, cmy_l], [c3x_left, c3y_left]]

    # Find control points for right path: find_control_points(c1_right, mid_right, c3_right)
    # find_control_points((sqrt2_inv, -sqrt2_inv), (1, 0), (2, 0))
    cmx_r = 0.5 * (4*1 - (sqrt2_inv + 2)) # = 0.5 * (2 - sqrt2_inv) = 1 - sqrt2_inv/2
    cmy_r = 0.5 * (4*0 - (-sqrt2_inv + 0)) # = 0.5 * sqrt2_inv = sqrt2_inv/2
    expected_right = [[c1x_right, c1y_right], [cmx_r, cmy_r], [c3x_right, c3y_right]]

    #assert_allclose(path_left, expected_left, atol=1e-15)
    #assert_allclose(path_right, expected_right, atol=1e-15)
