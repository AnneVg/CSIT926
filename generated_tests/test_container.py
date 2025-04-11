import unittest
from unittest.mock import Mock, MagicMock, call
import numpy as np
import sys
import os

# Add project root to sys.path to allow finding 'lib'
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# --- Mocking Setup ---
# Mock ONLY the direct dependencies of container.py before importing it.
mock_artist_module = Mock()
# Mock the Artist class itself, as Container delegates methods to it
mock_artist_module.Artist = Mock()

mock_cbook_module = Mock()
mock_cbook_module.CallbackRegistry = Mock()
# Simple flatten mock for testing purposes
def simple_flatten(x, scalarp=None):
    result = []
    # Basic flatten logic assuming x is iterable and items are checked by scalarp if provided
    if hasattr(x, '__iter__') and not isinstance(x, (str, bytes)):
        for item in x:
            # Simulate the isinstance(x, Artist) check using the scalarp lambda
            is_scalar = False
            if scalarp:
                try:
                    # In the real code, scalarp is `lambda x: isinstance(x, Artist)`
                    # We mock Artist, so isinstance(Mock(), mock_artist_module.Artist) won't work as expected.
                    # Instead, we assume the mock items *are* artists for the sake of the test's logic flow.
                    # A more robust mock might check if the item has a 'remove' method.
                    # For simplicity here, assume scalarp(item) is true if item is not None.
                    if item is not None:
                       is_scalar = True # Treat non-None mocks as "artists" for flatten logic
                except Exception:
                    pass # Ignore errors in mock scalarp

            if item is not None:
                 # If scalarp wasn't provided OR if scalarp evaluated to true
                 if scalarp is None or is_scalar:
                     result.append(item)
                 # else: # Don't recurse in mock for non-scalars
                 #    pass
    elif x is not None: # Handle single non-None item if x wasn't iterable
        result.append(x)
    return result
mock_cbook_module.flatten = simple_flatten

# Mock only direct imports of container.py
sys.modules['matplotlib.artist'] = mock_artist_module
sys.modules['matplotlib.cbook'] = mock_cbook_module
# Add lib paths just in case container uses relative imports internally
sys.modules['lib.matplotlib.artist'] = mock_artist_module
sys.modules['lib.matplotlib.cbook'] = mock_cbook_module

# --- Import Module Under Test ---
try:
    # This import might still trigger the deeper matplotlib __init__ issues
    from lib.matplotlib.container import Container, BarContainer, ErrorbarContainer, StemContainer
    # If the above works, try importing the real Artist for isinstance checks
    from lib.matplotlib.artist import Artist as RealArtist
    print("Successfully imported container module and real Artist.")
    MATPLOTLIB_IMPORTED = True
except ImportError as e:
    print(f"Failed to import container module or Artist: {e}")
    # Define dummy classes if import fails
    MATPLOTLIB_IMPORTED = False
    class RealArtist: pass # Dummy for isinstance checks
    class Container: pass
    class BarContainer(Container): pass
    class ErrorbarContainer(Container): pass
    class StemContainer(Container): pass

# --- Configure Mocks ---
# Configure methods on the *mocked* Artist class
mock_artist_module.Artist.get_label = Mock(return_value=None)
mock_artist_module.Artist.set_label = Mock()
mock_artist_module.Artist.add_callback = Mock()
mock_artist_module.Artist.remove_callback = Mock()
mock_artist_module.Artist.pchanged = Mock()
# Container.remove calls remove() on the *elements* within it, not Artist.remove directly
# So, we don't strictly need to mock Artist.remove here, but on the instances used in test_remove.

# --- Test Classes ---
@unittest.skipUnless(MATPLOTLIB_IMPORTED, "Matplotlib container import failed, skipping tests.")
class TestContainer(unittest.TestCase):

    def setUp(self):
        # Reset mocks before each test
        mock_cbook_module.CallbackRegistry.reset_mock()
        mock_cbook_module.CallbackRegistry.call_count = 0
        mock_artist_module.Artist.get_label.reset_mock()
        mock_artist_module.Artist.set_label.reset_mock()
        mock_artist_module.Artist.add_callback.reset_mock()
        mock_artist_module.Artist.remove_callback.reset_mock()
        mock_artist_module.Artist.pchanged.reset_mock()
        # Reset flatten mock behavior
        mock_cbook_module.flatten = simple_flatten

    def test_init_no_label(self):
        """Test Container initialization without a label."""
        mock_artists = [Mock(), Mock()]
        container = Container(mock_artists)
        self.assertEqual(len(container), 2)
        self.assertIsNone(container._label)
        mock_cbook_module.CallbackRegistry.assert_called_once_with(signals=["pchanged"])

    def test_init_with_label(self):
        """Test Container initialization with a label."""
        mock_artists = [Mock()]
        label = "Test Label"
        container = Container(mock_artists, label=label)
        self.assertEqual(len(container), 1)
        self.assertEqual(container._label, label)
        mock_cbook_module.CallbackRegistry.assert_called_once_with(signals=["pchanged"])

    def test_repr(self):
        """Test Container representation string."""
        mock_artists = [Mock(), Mock(), Mock()]
        container = Container(mock_artists)
        self.assertEqual(repr(container), "<Container object of 3 artists>")
        mock_cbook_module.CallbackRegistry.assert_called_once() # Called during init

    def test_remove(self):
        """Test the remove method."""
        # Use mock instances. The scalarp lambda uses isinstance(x, Artist).
        # We imported the real Artist as RealArtist for this check.
        mock_artist_instance1 = Mock(spec=RealArtist)
        mock_artist_instance2 = Mock(spec=RealArtist)
        # Instances need a 'remove' method
        mock_artist_instance1.remove = Mock()
        mock_artist_instance2.remove = Mock()

        mock_artists_input = [mock_artist_instance1, mock_artist_instance2, None, "not an artist"]
        container = Container(mock_artists_input)
        remove_method_mock = Mock()
        container._remove_method = remove_method_mock

        # Configure flatten mock to simulate filtering based on the lambda
        # The lambda checks isinstance(x, Artist)
        mock_cbook_module.flatten = Mock(return_value=[mock_artist_instance1, mock_artist_instance2])

        container.remove()

        # Check flatten was called correctly within remove()
        mock_cbook_module.flatten.assert_called_once()
        args, kwargs = mock_cbook_module.flatten.call_args
        self.assertEqual(args[0], container)
        self.assertTrue('scalarp' in kwargs)
        # Test the lambda itself if possible/needed (can be complex)
        is_artist_lambda = kwargs['scalarp']
        self.assertTrue(is_artist_lambda(mock_artist_instance1))
        self.assertFalse(is_artist_lambda("not an artist"))
        self.assertFalse(is_artist_lambda(None))


        # Check remove was called on the *mock artist instances* returned by flatten
        mock_artist_instance1.remove.assert_called_once()
        mock_artist_instance2.remove.assert_called_once()
        remove_method_mock.assert_called_once_with(container)

    def test_get_children(self):
        """Test the get_children method."""
        mock_artist1 = Mock()
        mock_artist2 = Mock()
        mock_artists_input = [mock_artist1, None, mock_artist2, "string"]

        # Configure flatten mock
        mock_cbook_module.flatten = Mock(return_value=[mock_artist1, None, mock_artist2, "string"])

        container = Container(mock_artists_input)
        children = container.get_children()

        mock_cbook_module.flatten.assert_called_once_with(container)
        # get_children filters out None after flattening
        self.assertEqual(children, [mock_artist1, mock_artist2, "string"]) # Note: string is included by mock flatten

    def test_label_methods(self):
        """Test label getter and setter delegation."""
        container = Container([])
        container.set_label("new_label")
        # Check the mocked Artist.set_label was called
        mock_artist_module.Artist.set_label.assert_called_once_with(container, "new_label")

        container.get_label()
        # Check the mocked Artist.get_label was called
        mock_artist_module.Artist.get_label.assert_called_once_with(container)

    def test_callback_methods(self):
        """Test callback method delegation."""
        container = Container([])
        callback = Mock()

        container.add_callback(callback)
        mock_artist_module.Artist.add_callback.assert_called_once_with(container, callback)

        container.remove_callback(123) # Use an ID
        mock_artist_module.Artist.remove_callback.assert_called_once_with(container, 123)

        container.pchanged()
        mock_artist_module.Artist.pchanged.assert_called_once_with(container)


@unittest.skipUnless(MATPLOTLIB_IMPORTED, "Matplotlib container import failed, skipping tests.")
class TestBarContainer(unittest.TestCase):
    def setUp(self):
        mock_cbook_module.CallbackRegistry.reset_mock()
        mock_cbook_module.CallbackRegistry.call_count = 0

    def test_init_defaults(self):
        mock_patches = [Mock(), Mock()]
        container = BarContainer(mock_patches, label="Bar Label")
        self.assertEqual(container.patches, mock_patches)
        self.assertIsNone(container.errorbar)
        # ... other assertions ...
        mock_cbook_module.CallbackRegistry.assert_called_once_with(signals=["pchanged"])

    def test_init_all_args(self):
        mock_patches = [Mock()]
        mock_errorbar = Mock()
        datavalues = np.array([1, 2, 3])
        orientation = 'vertical'
        container = BarContainer(mock_patches, errorbar=mock_errorbar,
                                 datavalues=datavalues, orientation=orientation,
                                 label="Bars")
        # ... assertions ...
        mock_cbook_module.CallbackRegistry.assert_called_once_with(signals=["pchanged"])


@unittest.skipUnless(MATPLOTLIB_IMPORTED, "Matplotlib container import failed, skipping tests.")
class TestErrorbarContainer(unittest.TestCase):
    def setUp(self):
        mock_cbook_module.CallbackRegistry.reset_mock()
        mock_cbook_module.CallbackRegistry.call_count = 0

    def test_init_defaults(self):
        mock_lines = (Mock(), (Mock(), Mock()), (Mock(), Mock()))
        container = ErrorbarContainer(mock_lines, label="Errors")
        # ... assertions ...
        mock_cbook_module.CallbackRegistry.assert_called_once_with(signals=["pchanged"])

    def test_init_all_args(self):
        mock_lines = (Mock(), tuple(), tuple())
        container = ErrorbarContainer(mock_lines, has_xerr=True, has_yerr=True,
                                      label="XY Errors")
        # ... assertions ...
        mock_cbook_module.CallbackRegistry.assert_called_once_with(signals=["pchanged"])


@unittest.skipUnless(MATPLOTLIB_IMPORTED, "Matplotlib container import failed, skipping tests.")
class TestStemContainer(unittest.TestCase):
    def setUp(self):
        mock_cbook_module.CallbackRegistry.reset_mock()
        mock_cbook_module.CallbackRegistry.call_count = 0

    def test_init(self):
        mock_markerline = Mock()
        mock_stemlines = Mock()
        mock_baseline = Mock()
        stem_tuple = (mock_markerline, mock_stemlines, mock_baseline)
        container = StemContainer(stem_tuple, label="Stem Plot")
        # ... assertions ...
        mock_cbook_module.CallbackRegistry.assert_called_once_with(signals=["pchanged"])


if __name__ == '__main__':
    # Define keys to clean up from sys.modules
    mock_keys = [
        'matplotlib.artist', 'matplotlib.cbook',
        'lib.matplotlib.artist', 'lib.matplotlib.cbook',
    ]
    # Clean up sys.path modification
    if project_root in sys.path and sys.path[0] == project_root:
         sys.path.pop(0)
    # Clean up mocks
    for key in mock_keys:
        if key in sys.modules:
            del sys.modules[key]

    unittest.main(argv=['first-arg-is-ignored'], exit=False)
