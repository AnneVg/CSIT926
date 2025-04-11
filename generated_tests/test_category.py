"""
Unit tests for the category module.
"""

from collections import OrderedDict
from unittest import mock
import pytest
import logging

import numpy as np
from numpy.testing import assert_array_equal

from matplotlib import category, units, ticker
from matplotlib.axes import Axes


# Mock Axis class for testing
class MockAxis:
    def __init__(self):
        self.units = None

    def get_units(self):
        return self.units

    def set_units(self, u):
        self.units = u


class TestUnitData:
    """Tests for the UnitData class."""

    def test_init_empty(self):
        """Test initialization with no data."""
        ud = category.UnitData()
        assert ud._mapping == OrderedDict()
        assert ud._counter is not None

    def test_init_with_data(self):
        """Test initialization with data."""
        data = ['a', 'b', 'a', 'c']
        ud = category.UnitData(data)
        expected_mapping = OrderedDict([('a', 0), ('b', 1), ('c', 2)])
        assert ud._mapping == expected_mapping

    def test_update(self):
        """Test the update method."""
        ud = category.UnitData()
        ud.update(['a', 'b'])
        assert ud._mapping == OrderedDict([('a', 0), ('b', 1)])
        ud.update(['b', 'c'])
        assert ud._mapping == OrderedDict([('a', 0), ('b', 1), ('c', 2)])
        ud.update(['a'])
        assert ud._mapping == OrderedDict([('a', 0), ('b', 1), ('c', 2)])
        ud.update(np.array(['d', 'a']))
        assert ud._mapping == OrderedDict([('a', 0), ('b', 1), ('c', 2), ('d', 3)])

    def test_update_bytes(self):
        """Test update with bytes data."""
        ud = category.UnitData()
        ud.update([b'a', b'b'])
        assert ud._mapping == OrderedDict([(b'a', 0), (b'b', 1)])

    def test_update_mixed_types_error(self):
        """Test update with mixed str/bytes and other types raises TypeError."""
        ud = category.UnitData()
        with pytest.raises(TypeError):
            ud.update(['a', 1])
        with pytest.raises(TypeError):
            ud.update([b'a', 1.0])
        # Check that valid types don't raise
        ud.update(['a', 'b'])
        ud.update([b'c', b'd'])

    def test_str_is_convertible(self):
        """Test the _str_is_convertible static method."""
        is_conv = category.UnitData._str_is_convertible
        # Floats
        assert is_conv("1") is True
        assert is_conv("1.23") is True
        assert is_conv("-1.23e-4") is True
        # Dates (requires dateutil)
        assert is_conv("2023-01-01") is True
        assert is_conv("1/1/2023") is True
        assert is_conv("Jan 1, 2023") is True
        # Not convertible
        assert is_conv("abc") is False
        assert is_conv("a1") is False
        assert is_conv("") is False # Empty string fails float and dateutil
        assert is_conv("1-") is False
        assert is_conv("2023-01-01T") is False # Incomplete date

    def test_update_convertible_log(self, caplog):
        """Test the info log message when all data is convertible."""
        ud = category.UnitData()
        convertible_data = ["1", "2.0", "2023-01-01"]
        non_convertible_data = ["a", "b"]

        # Test with only convertible data
        with caplog.at_level(logging.INFO):
            ud.update(convertible_data)
        assert len(caplog.records) == 1
        assert "Using categorical units" in caplog.text
        assert ud._mapping == OrderedDict([("1", 0), ("2.0", 1), ("2023-01-01", 2)])

        # Test adding non-convertible data later (should not log again)
        caplog.clear()
        ud.update(non_convertible_data)
        assert len(caplog.records) == 0
        assert ud._mapping == OrderedDict([("1", 0), ("2.0", 1), ("2023-01-01", 2),
                                           ("a", 3), ("b", 4)])

        # Test starting with non-convertible (should not log)
        caplog.clear()
        ud2 = category.UnitData()
        ud2.update(non_convertible_data)
        assert len(caplog.records) == 0
        ud2.update(convertible_data)
        assert len(caplog.records) == 0


class TestStrCategoryConverter:
    """Tests for the StrCategoryConverter class."""

    def setup_method(self):
        self.converter = category.StrCategoryConverter()
        self.unit = category.UnitData(['a', 'b', 'c'])
        self.axis = MockAxis()

    def test_validate_unit(self):
        """Test the _validate_unit static method."""
        # Valid unit
        category.StrCategoryConverter._validate_unit(self.unit)
        # Invalid unit (missing _mapping)
        invalid_unit = object()
        with pytest.raises(ValueError, match='Provided unit.*is not valid'):
            category.StrCategoryConverter._validate_unit(invalid_unit)

    def test_convert(self):
        """Test the convert method."""
        # Single value
        assert self.converter.convert('b', self.unit, self.axis) == 1.0
        # List of values
        assert_array_equal(self.converter.convert(['c', 'a'], self.unit, self.axis),
                           np.array([2.0, 0.0]))
        # Numpy array
        assert_array_equal(self.converter.convert(np.array(['a', 'b', 'c']), self.unit, self.axis),
                           np.array([0.0, 1.0, 2.0]))
        # New value (should update unit and convert)
        assert self.converter.convert('d', self.unit, self.axis) == 3.0
        assert 'd' in self.unit._mapping
        assert self.unit._mapping['d'] == 3
        # Mixed existing and new
        assert_array_equal(self.converter.convert(['b', 'e', 'a', 'e'], self.unit, self.axis),
                           np.array([1.0, 4.0, 0.0, 4.0]))
        assert 'e' in self.unit._mapping
        assert self.unit._mapping['e'] == 4
        # Pass through numbers
        assert self.converter.convert(1.5, self.unit, self.axis) == 1.5
        assert_array_equal(self.converter.convert([1, 2.5], self.unit, self.axis),
                           np.array([1., 2.5]))
        # Test error with None unit
        with pytest.raises(ValueError, match='Missing category information'):
            self.converter.convert('a', None, self.axis)

    def test_axisinfo(self):
        """Test the axisinfo method."""
        info = self.converter.axisinfo(self.unit, self.axis)
        assert isinstance(info, units.AxisInfo)
        assert isinstance(info.majloc, category.StrCategoryLocator)
        assert isinstance(info.majfmt, category.StrCategoryFormatter)
        assert info.majloc._units is self.unit._mapping
        assert info.majfmt._units is self.unit._mapping

    def test_default_units(self):
        """Test the default_units method."""
        data = ['x', 'y']
        # Test when axis.units is None
        ret_unit = self.converter.default_units(data, self.axis)
        assert isinstance(self.axis.units, category.UnitData)
        assert self.axis.units._mapping == OrderedDict([('x', 0), ('y', 1)])
        assert ret_unit is self.axis.units

        # Test when axis.units exists
        self.axis.units.update(['z']) # Add 'z' beforehand
        ret_unit_update = self.converter.default_units(['y', 'w'], self.axis)
        assert self.axis.units._mapping == OrderedDict([('x', 0), ('y', 1), ('z', 2), ('w', 3)])
        assert ret_unit_update is self.axis.units


class TestStrCategoryLocator:
    """Tests for the StrCategoryLocator class."""

    def test_locator(self):
        """Test the locator returns correct tick positions."""
        mapping = OrderedDict([('a', 0), ('b', 1), ('c', 2)])
        locator = category.StrCategoryLocator(mapping)
        ticks = locator()
        assert ticks == [0, 1, 2]
        # tick_values should behave the same
        assert locator.tick_values(0, 2) == [0, 1, 2]


class TestStrCategoryFormatter:
    """Tests for the StrCategoryFormatter class."""

    def setup_method(self):
        self.mapping = OrderedDict([('a', 0), ('b', 1), (b'byte', 2), (123, 3)])
        self.formatter = category.StrCategoryFormatter(self.mapping)

    def test_call(self):
        """Test formatting a single value."""
        assert self.formatter(0) == 'a'
        assert self.formatter(1) == 'b'
        assert self.formatter(2) == 'byte' # Bytes converted to str
        assert self.formatter(3) == '123'  # Int key converted to str
        assert self.formatter(1.0) == 'b' # Should handle float input
        assert self.formatter(1.1) == ''  # Value not in mapping (after rounding)
        assert self.formatter(4) == ''    # Value not in mapping

    def test_format_ticks(self):
        """Test formatting multiple values."""
        values = [0, 1.99, 3, 4, 0.5] # 1.99 rounds to 2
        expected = ['a', 'byte', '123', '', '']
        assert self.formatter.format_ticks(values) == expected

    def test_text_conversion(self):
        """Test the _text static method."""
        _text = category.StrCategoryFormatter._text
        assert _text("hello") == "hello"
        assert _text(b"world") == "world"
        assert _text(123) == "123"
        assert _text(45.6) == "45.6"


def test_registry():
    """Test that the converter is registered."""
    assert isinstance(units.registry.get(str), category.StrCategoryConverter)
    assert isinstance(units.registry.get(np.str_), category.StrCategoryConverter)
    assert isinstance(units.registry.get(bytes), category.StrCategoryConverter)
    assert isinstance(units.registry.get(np.bytes_), category.StrCategoryConverter)
