"""
Unit tests for the cm module.
"""

from unittest import mock
import pytest
import numpy as np

import matplotlib as mpl
from matplotlib import cm, colors, _api
from matplotlib.testing.decorators import check_figures_equal, image_comparison


# Test the helper function first
def test_gen_cmap_registry():
    """Test the _gen_cmap_registry helper function."""
    registry_dict = cm._gen_cmap_registry()
    assert isinstance(registry_dict, dict)
    # Check some standard maps
    assert 'viridis' in registry_dict
    assert isinstance(registry_dict['viridis'], colors.Colormap)
    assert 'jet' in registry_dict # From datad
    assert isinstance(registry_dict['jet'], colors.Colormap)
    assert 'binary' in registry_dict # Listed map
    assert isinstance(registry_dict['binary'], colors.Colormap)
    # Check reversed maps
    assert 'viridis_r' in registry_dict
    assert registry_dict['viridis_r'].name == 'viridis_r'
    # Check aliases
    assert 'grey' in registry_dict
    assert registry_dict['grey'].name == 'grey'
    assert 'gray' in registry_dict
    # Check lutsize (for LinearSegmentedColormap)
    # Find a known LinearSegmentedColormap to check LUT size
    linear_cmap_name = 'jet' # Example, could be others
    if isinstance(registry_dict[linear_cmap_name], colors.LinearSegmentedColormap):
        assert registry_dict[linear_cmap_name]._lut.shape[0] == cm._LUTSIZE


class TestColormapRegistry:
    """Tests for the ColormapRegistry class."""

    def setup_method(self):
        # Create a fresh registry for testing, independent of the global one
        self.cmaps_dict = cm._gen_cmap_registry()
        # Pass a copy to avoid modifying the original dict used by other tests
        self.registry = cm.ColormapRegistry(self.cmaps_dict.copy())

    def test_init(self):
        """Test initialization."""
        assert len(self.registry._cmaps) > 0
        assert len(self.registry._builtin_cmaps) == len(self.registry._cmaps)
        assert 'viridis' in self.registry._builtin_cmaps

    def test_getitem(self):
        """Test __getitem__."""
        cmap_viridis = self.registry['viridis']
        assert isinstance(cmap_viridis, colors.Colormap)
        assert cmap_viridis.name == 'viridis'
        # Check it's a copy
        assert cmap_viridis is not self.registry._cmaps['viridis']
        cmap_viridis.set_bad('red')
        # Access internal _cmaps for comparison, ensure original is unchanged
        assert self.registry._cmaps['viridis']._bad != colors.to_rgba('red')

        # Test reversed
        cmap_viridis_r = self.registry['viridis_r']
        assert isinstance(cmap_viridis_r, colors.Colormap)
        assert cmap_viridis_r.name == 'viridis_r'

        # Test alias
        cmap_grey = self.registry['grey']
        assert isinstance(cmap_grey, colors.Colormap)
        assert cmap_grey.name == 'grey'

        # Test non-existent
        with pytest.raises(KeyError, match="'nonexistent' is not a known colormap name"):
            self.registry['nonexistent']

    def test_iter(self):
        """Test __iter__."""
        names = list(self.registry)
        assert 'viridis' in names
        assert 'viridis_r' in names
        assert 'jet' in names
        assert len(names) == len(self.registry._cmaps)

    def test_len(self):
        """Test __len__."""
        assert len(self.registry) == len(self.cmaps_dict)

    def test_str(self):
        """Test __str__."""
        s = str(self.registry)
        assert s.startswith('ColormapRegistry; available colormaps:')
        assert "'viridis'" in s
        assert "'jet'" in s

    def test_call(self):
        """Test __call__."""
        names = self.registry()
        assert isinstance(names, list)
        assert names == list(self.registry)

    def test_register(self):
        """Test register method."""
        my_cmap = colors.LinearSegmentedColormap.from_list('mycmap', ['red', 'blue'])
        self.registry.register(my_cmap)
        assert 'mycmap' in self.registry
        retrieved_cmap = self.registry['mycmap']
        assert retrieved_cmap.name == 'mycmap'
        assert retrieved_cmap is not my_cmap # Should be a copy
        assert 'mycmap' not in self.registry._builtin_cmaps

        # Register with explicit name
        self.registry.register(my_cmap, name='another_name')
        assert 'another_name' in self.registry
        assert self.registry['another_name'].name == 'another_name'

        # Register existing custom map without force (error)
        with pytest.raises(ValueError, match='"mycmap" is already registered'):
            self.registry.register(my_cmap)

        # Register existing custom map with force (warning)
        new_cmap = colors.LinearSegmentedColormap.from_list('mycmap', ['green', 'yellow'])
        with pytest.warns(_api.MatplotlibDeprecationWarning, match="Overwriting the cmap 'mycmap'"):
            self.registry.register(new_cmap, force=True)
        assert self.registry['mycmap'](0.0) == colors.to_rgba('green') # Check it was updated

        # Register existing builtin map without force (error)
        with pytest.raises(ValueError, match='"viridis" is already registered'):
            self.registry.register(self.registry['viridis'])

        # Register existing builtin map with force (error)
        with pytest.raises(ValueError, match="Re-registering the builtin cmap 'viridis'"):
            self.registry.register(self.registry['viridis'], force=True)

        # Register non-Colormap (error)
        with pytest.raises(TypeError):
            self.registry.register("not a colormap")

        # Register cmap whose name doesn't match registration name
        cmap_orig_name = colors.LinearSegmentedColormap.from_list('orig_name', ['black', 'white'])
        self.registry.register(cmap_orig_name, name='registered_name')
        assert self.registry['registered_name'].name == 'registered_name'

    def test_unregister(self):
        """Test unregister method."""
        # Register a custom map
        my_cmap = colors.LinearSegmentedColormap.from_list('mycmap', ['red', 'blue'])
        self.registry.register(my_cmap)
        assert 'mycmap' in self.registry

        # Unregister it
        self.registry.unregister('mycmap')
        assert 'mycmap' not in self.registry

        # Unregister non-existent (no error)
        self.registry.unregister('nonexistent')

        # Unregister builtin (error)
        with pytest.raises(ValueError, match="cannot unregister 'viridis'"):
            self.registry.unregister('viridis')

    def test_get_cmap(self):
        """Test get_cmap method."""
        # Get by name
        cmap_v = self.registry.get_cmap('viridis')
        assert isinstance(cmap_v, colors.Colormap)
        assert cmap_v.name == 'viridis'

        # Get Colormap instance
        my_cmap = colors.LinearSegmentedColormap.from_list('mycmap', ['red', 'blue'])
        ret_cmap = self.registry.get_cmap(my_cmap)
        assert ret_cmap is my_cmap # Should return the same instance

        # Get None (default)
        with mpl.rc_context({'image.cmap': 'plasma'}):
            default_cmap = self.registry.get_cmap(None)
        assert default_cmap.name == 'plasma'

        # Get invalid type
        with pytest.raises(TypeError, match="expects None or an instance of a str or Colormap"):
            self.registry.get_cmap(123)

        # Get invalid name (KeyError because it's checked after type check)
        with pytest.raises(KeyError):
             self.registry.get_cmap('nonexistent')


# Test the deprecated get_cmap function separately
def test_deprecated_get_cmap():
    """Test the deprecated cm.get_cmap function."""
    with pytest.warns(_api.MatplotlibDeprecationWarning):
        cmap_v = cm.get_cmap('viridis')
    assert isinstance(cmap_v, colors.Colormap)
    assert cmap_v.name == 'viridis'

    # Test lut argument
    with pytest.warns(_api.MatplotlibDeprecationWarning):
        cmap_v_lut = cm.get_cmap('viridis', lut=10)
    assert isinstance(cmap_v_lut, colors.Colormap)
    assert cmap_v_lut.N == 10

    # Test None
    with mpl.rc_context({'image.cmap': 'plasma'}), \
         pytest.warns(_api.MatplotlibDeprecationWarning):
        default_cmap = cm.get_cmap(None)
    assert default_cmap.name == 'plasma'

    # Test passing Colormap instance
    my_cmap = colors.LinearSegmentedColormap.from_list('mycmap', ['red', 'blue'])
    with pytest.warns(_api.MatplotlibDeprecationWarning):
        ret_cmap = cm.get_cmap(my_cmap)
    assert ret_cmap is my_cmap


def test_ensure_cmap():
    """Test the _ensure_cmap internal helper."""
    # Pass Colormap
    my_cmap = colors.LinearSegmentedColormap.from_list('mycmap', ['red', 'blue'])
    assert cm._ensure_cmap(my_cmap) is my_cmap

    # Pass name
    cmap_v = cm._ensure_cmap('viridis')
    assert isinstance(cmap_v, colors.Colormap)
    assert cmap_v.name == 'viridis'

    # Pass None
    with mpl.rc_context({'image.cmap': 'plasma'}):
        default_cmap = cm._ensure_cmap(None)
    assert default_cmap.name == 'plasma'

    # Pass invalid name (should raise ValueError due to _api.check_in_list)
    with pytest.raises(ValueError):
        cm._ensure_cmap('nonexistent')

    # Pass invalid type (should raise ValueError due to _api.check_in_list)
    with pytest.raises(ValueError, match="123 is not a valid value for cmap"):
        cm._ensure_cmap(123)


def test_global_registries():
    """Test that the global registries exist and are populated."""
    assert isinstance(cm.colormaps, cm.ColormapRegistry)
    assert 'viridis' in cm.colormaps
    assert len(cm.colormaps) > 100 # Should have many builtins

    assert isinstance(cm._multivar_colormaps, cm.ColormapRegistry)
    assert 'phase' in cm._multivar_colormaps # Example multivar map

    assert isinstance(cm._bivar_colormaps, cm.ColormapRegistry)
    assert 'BlueRed' in cm._bivar_colormaps # Example bivar map
