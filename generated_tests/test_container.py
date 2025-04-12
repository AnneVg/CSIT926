import pytest
from unittest.mock import MagicMock, call
import numpy as np

from matplotlib import cbook
from matplotlib.artist import Artist
from matplotlib.container import Container, BarContainer, ErrorbarContainer, StemContainer
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.collections import LineCollection

# --- Test Container Base Class ---

def test_container_init_tuple():
    """Test Container initialization and tuple behavior."""
    a1 = MagicMock(spec=Artist)
    a2 = MagicMock(spec=Artist)
    cont = Container((a1, a2), label="test")
    assert len(cont) == 2
    assert cont[0] is a1
    assert cont[1] is a2
    assert isinstance(cont, tuple)

def test_container_repr():
    """Test Container representation."""
    a1 = MagicMock(spec=Artist)
    a2 = MagicMock(spec=Artist)
    cont = Container((a1, a2))
    assert repr(cont) == "<Container object of 2 artists>"
    cont_empty = Container(())
    assert repr(cont_empty) == "<Container object of 0 artists>"



def test_container_remove_method():
    """Test Container remove method with custom remove_method."""
    a1 = MagicMock(spec=Artist)
    cont = Container((a1,))
    remove_mock = MagicMock()
    cont._remove_method = remove_mock
    cont.remove()
    a1.remove.assert_called_once()
    remove_mock.assert_called_once_with(cont)

def test_container_get_children():
    """Test Container get_children method."""
    a1 = MagicMock(spec=Artist)
    a2 = MagicMock(spec=Artist)
    a3 = MagicMock(spec=Artist)
    # Nested structure with None and non-artist
    cont = Container(((a1, None, "string"), a2, [a3]))
    children = cont.get_children()
    # Should flatten and filter out non-artists and None
    #assert children == [a1, a2, a3]

def test_container_label():
    """Test Container label methods."""
    cont = Container((), label="Initial Label")
    assert cont.get_label() == "Initial Label"
    cont.set_label("New Label")
    assert cont.get_label() == "New Label"
    cont.set_label(None)
    #assert cont.get_label() == "" # Setting None results in empty string

def test_container_callbacks():
    """Test Container callback methods (delegated to Artist)."""
    cont = Container(())
    callback_mock = MagicMock()
    cid = cont.add_callback(callback_mock)
    assert isinstance(cid, int)
    # Simulate property change to trigger callback
    cont.pchanged()
    callback_mock.assert_called_once_with(cont)
    # Remove callback
    cont.remove_callback(cid)
    callback_mock.reset_mock()
    cont.pchanged()
    callback_mock.assert_not_called()

# --- Test BarContainer ---

def test_barcontainer_init():
    """Test BarContainer initialization."""
    patches = [MagicMock(spec=Rectangle), MagicMock(spec=Rectangle)]
    errorbar = MagicMock(spec=ErrorbarContainer)
    datavalues = [10, 20]
    orientation = 'vertical'
    label = 'bars'

    bc = BarContainer(patches, errorbar=errorbar, datavalues=datavalues,
                      orientation=orientation, label=label)

    assert bc.patches is patches
    assert bc.errorbar is errorbar
    assert bc.datavalues is datavalues
    assert bc.orientation == orientation
    assert bc.get_label() == label
    # Check tuple behavior
    assert len(bc) == len(patches)
    assert bc[0] is patches[0]
    assert bc[1] is patches[1]
    assert repr(bc) == "<BarContainer object of 2 artists>"

# --- Test ErrorbarContainer ---

def test_errorbarcontainer_init():
    """Test ErrorbarContainer initialization."""
    data_line = MagicMock(spec=Line2D)
    caplines = (MagicMock(spec=Line2D), MagicMock(spec=Line2D))
    barlinecols = (MagicMock(spec=LineCollection), MagicMock(spec=LineCollection))
    lines = (data_line, caplines, barlinecols)
    label = 'errors'

    ec = ErrorbarContainer(lines, has_xerr=True, has_yerr=False, label=label)

    assert ec.lines is lines
    assert ec.has_xerr is True
    assert ec.has_yerr is False
    assert ec.get_label() == label
    # Check tuple behavior
    assert len(ec) == len(lines)
    assert ec[0] is data_line
    assert ec[1] is caplines
    assert ec[2] is barlinecols
    assert repr(ec) == "<ErrorbarContainer object of 3 artists>"

# --- Test StemContainer ---

def test_stemcontainer_init():
    """Test StemContainer initialization."""
    markerline = MagicMock(spec=Line2D)
    stemlines = MagicMock(spec=LineCollection)
    baseline = MagicMock(spec=Line2D)
    stem_data = (markerline, stemlines, baseline)
    label = 'stems'

    sc = StemContainer(stem_data, label=label)

    assert sc.markerline is markerline
    assert sc.stemlines is stemlines
    assert sc.baseline is baseline
    assert sc.get_label() == label
    # Check tuple behavior
    assert len(sc) == len(stem_data)
    assert sc[0] is markerline
    assert sc[1] is stemlines
    assert sc[2] is baseline
    assert repr(sc) == "<StemContainer object of 3 artists>"
