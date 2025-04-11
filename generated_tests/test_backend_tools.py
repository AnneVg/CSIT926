"""
Unit tests for the backend_tools module.
"""

import time
import uuid
from unittest import mock
import pytest
import numpy as np

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseButton, KeyEvent, MouseEvent
from matplotlib.backend_tools import (
    ToolBase, ToolToggleBase, ToolSetCursor, ToolCursorPosition,
    RubberbandBase, ToolQuit, ToolQuitAll, ToolGrid, ToolMinorGrid,
    ToolFullScreen, AxisScaleBase, ToolYScale, ToolXScale,
    ToolViewsPositions, ViewsPositionsBase, ToolHome, ToolBack, ToolForward,
    ConfigureSubplotsBase, SaveFigureBase, ZoomPanBase, ToolZoom, ToolPan,
    ToolHelpBase, ToolCopyToClipboardBase, Cursors, _views_positions,
    add_tools_to_manager, add_tools_to_container
)
from matplotlib.figure import Figure
from matplotlib.backend_managers import ToolManager, ToolEvent
from matplotlib import _api, cbook


class TestCursors:
    """Test the Cursors enum."""
    
    def test_cursor_values(self):
        """Test that cursor values are unique."""
        cursor_values = [cursor.value for cursor in Cursors]
        assert len(cursor_values) == len(set(cursor_values))
        
    def test_cursor_names(self):
        """Test cursor names."""
        assert Cursors.POINTER.name == 'POINTER'
        assert Cursors.HAND.name == 'HAND'
        assert Cursors.SELECT_REGION.name == 'SELECT_REGION'
        assert Cursors.MOVE.name == 'MOVE'
        assert Cursors.WAIT.name == 'WAIT'
        assert Cursors.RESIZE_HORIZONTAL.name == 'RESIZE_HORIZONTAL'
        assert Cursors.RESIZE_VERTICAL.name == 'RESIZE_VERTICAL'


class TestToolBase:
    """Test the ToolBase class."""
    
    def setup_method(self):
        self.fig = Figure()
        self.canvas = mock.MagicMock()
        self.fig.canvas = self.canvas
        self.toolmanager = ToolManager(self.fig)
        self.tool = ToolBase(self.toolmanager, 'test_tool')
        
    def test_init(self):
        """Test initialization of ToolBase."""
        assert self.tool.name == 'test_tool'
        assert self.tool.toolmanager == self.toolmanager
        assert self.tool.figure is None
        
    def test_set_figure(self):
        """Test set_figure method."""
        self.tool.set_figure(self.fig)
        assert self.tool.figure == self.fig
        
    def test_figure_property(self):
        """Test figure property."""
        # Test getter
        assert self.tool.figure is None
        
        # Test setter
        self.tool.figure = self.fig
        assert self.tool.figure == self.fig
        
    def test_canvas_property(self):
        """Test canvas property."""
        # Test with no figure
        assert self.tool.canvas is None
        
        # Test with figure
        self.tool.figure = self.fig
        assert self.tool.canvas == self.canvas
        
    def test_make_classic_style_pseudo_toolbar(self):
        """Test _make_classic_style_pseudo_toolbar method."""
        self.tool.figure = self.fig
        toolbar = self.tool._make_classic_style_pseudo_toolbar()
        assert toolbar.canvas == self.canvas
        
    def test_trigger(self):
        """Test trigger method."""
        # Default implementation does nothing, so just check it doesn't raise
        self.tool.trigger(None, None)


class TestToolToggleBase:
    """Test the ToolToggleBase class."""
    
    def setup_method(self):
        self.fig = Figure()
        self.canvas = mock.MagicMock()
        self.fig.canvas = self.canvas
        self.toolmanager = ToolManager(self.fig)
        self.tool = ToolToggleBase(self.toolmanager, 'test_toggle_tool')
        
    def test_init(self):
        """Test initialization of ToolToggleBase."""
        assert self.tool.name == 'test_toggle_tool'
        assert self.tool.toolmanager == self.toolmanager
        assert self.tool.figure is None
        assert self.tool.toggled is False
        
        # Test with toggled=True
        tool = ToolToggleBase(self.toolmanager, 'test_toggle_tool', toggled=True)
        assert tool.toggled is True
        
    def test_trigger(self):
        """Test trigger method."""
        # Mock the enable and disable methods
        self.tool.enable = mock.MagicMock()
        self.tool.disable = mock.MagicMock()
        
        # Test when toggled is False
        self.tool._toggled = False
        self.tool.trigger(None, None)
        self.tool.enable.assert_called_once()
        self.tool.disable.assert_not_called()
        assert self.tool.toggled is True
        
        # Reset mocks
        self.tool.enable.reset_mock()
        self.tool.disable.reset_mock()
        
        # Test when toggled is True
        self.tool._toggled = True
        self.tool.trigger(None, None)
        self.tool.enable.assert_not_called()
        self.tool.disable.assert_called_once()
        assert self.tool.toggled is False
        
    def test_enable_disable(self):
        """Test enable and disable methods."""
        # Default implementations do nothing, so just check they don't raise
        self.tool.enable()
        self.tool.disable()
        
    def test_toggled_property(self):
        """Test toggled property."""
        self.tool._toggled = True
        assert self.tool.toggled is True
        
        self.tool._toggled = False
        assert self.tool.toggled is False
        
    def test_set_figure(self):
        """Test set_figure method."""
        # Mock the trigger method
        self.tool.trigger = mock.MagicMock()
        
        # Test when toggled is True and figure is None
        self.tool._toggled = True
        self.tool.set_figure(None)
        self.tool.trigger.assert_not_called()
        assert self.tool._toggled is True
        
        # Test when toggled is True and figure is not None
        self.tool._toggled = True
        self.tool.set_figure(self.fig)
        self.tool.trigger.assert_called_once_with(self.tool, None)
        assert self.tool._toggled is False
        
        # Reset mock
        self.tool.trigger.reset_mock()
        
        # Test when toggled is False and figure is not None
        self.tool._toggled = False
        self.tool.set_figure(self.fig)
        self.tool.trigger.assert_not_called()
        assert self.tool._toggled is False
        
        # Test when toggled is False and figure is None
        self.tool._toggled = False
        self.tool.set_figure(None)
        self.tool.trigger.assert_not_called()
        assert self.tool._toggled is False

class TestToolQuit:
    """Test the ToolQuit class."""
    
    def setup_method(self):
        self.fig = Figure()
        self.canvas = mock.MagicMock()
        self.fig.canvas = self.canvas
        self.toolmanager = ToolManager(self.fig)
        self.tool = ToolQuit(self.toolmanager, 'quit')
        
    def test_trigger(self):
        """Test trigger method."""
        with mock.patch('matplotlib.backend_tools.Gcf.destroy_fig') as mock_destroy_fig:
            self.tool.figure = self.fig
            self.tool.trigger(None, None)
            mock_destroy_fig.assert_called_once_with(self.fig)


class TestToolQuitAll:
    """Test the ToolQuitAll class."""
    
    def setup_method(self):
        self.fig = Figure()
        self.canvas = mock.MagicMock()
        self.fig.canvas = self.canvas
        self.toolmanager = ToolManager(self.fig)
        self.tool = ToolQuitAll(self.toolmanager, 'quit_all')
        
    def test_trigger(self):
        """Test trigger method."""
        with mock.patch('matplotlib.backend_tools.Gcf.destroy_all') as mock_destroy_all:
            self.tool.trigger(None, None)
            mock_destroy_all.assert_called_once()

class TestToolFullScreen:
    """Test the ToolFullScreen class."""
    
    def setup_method(self):
        self.fig = Figure()
        self.canvas = mock.MagicMock()
        self.fig.canvas = self.canvas
        self.canvas.manager = mock.MagicMock()
        self.fig.canvas = self.canvas
        self.toolmanager = ToolManager(self.fig)
        self.tool = ToolFullScreen(self.toolmanager, 'fullscreen')
        
    def test_trigger(self):
        """Test trigger method."""
        self.tool.figure = self.fig
        self.tool.trigger(None, None)
        self.canvas.manager.full_screen_toggle.assert_called_once()


class TestAxisScaleBase:
    """Test the AxisScaleBase class."""
    
    def setup_method(self):
        self.fig = Figure()
        self.canvas = mock.MagicMock()
        self.fig.canvas = self.canvas
        self.toolmanager = ToolManager(self.fig)
        self.tool = AxisScaleBase(self.toolmanager, 'scale')
        
    def test_trigger(self):
        """Test trigger method."""
        # Mock the parent class trigger method
        with mock.patch.object(ToolToggleBase, 'trigger') as mock_trigger:
            # Test with event.inaxes is None
            event = mock.MagicMock()
            event.inaxes = None
            
            self.tool.trigger(None, event)
            
            mock_trigger.assert_not_called()
            
            # Test with event.inaxes is not None
            event = mock.MagicMock()
            event.inaxes = mock.MagicMock()
            
            self.tool.trigger(None, event)
            
            mock_trigger.assert_called_once_with(None, event, None)
            
    def test_enable(self):
        """Test enable method."""
        # Mock the set_scale method
        self.tool.set_scale = mock.MagicMock()
        
        # Create a mock event
        event = mock.MagicMock()
        event.inaxes = mock.MagicMock()
        
        # Mock the canvas.draw_idle method
        self.tool.figure = self.fig
        
        self.tool.enable(event)
        
        self.tool.set_scale.assert_called_once_with(event.inaxes, 'log')
        self.canvas.draw_idle.assert_called_once()
        
    def test_disable(self):
        """Test disable method."""
        # Mock the set_scale method
        self.tool.set_scale = mock.MagicMock()
        
        # Create a mock event
        event = mock.MagicMock()
        event.inaxes = mock.MagicMock()
        
        # Mock the canvas.draw_idle method
        self.tool.figure = self.fig
        
        self.tool.disable(event)
        
        self.tool.set_scale.assert_called_once_with(event.inaxes, 'linear')
        self.canvas.draw_idle.assert_called_once()


class TestToolYScale:
    """Test the ToolYScale class."""
    
    def setup_method(self):
        self.fig = Figure()
        self.canvas = mock.MagicMock()
        self.fig.canvas = self.canvas
        self.toolmanager = ToolManager(self.fig)
        self.tool = ToolYScale(self.toolmanager, 'yscale')
        
    def test_set_scale(self):
        """Test set_scale method."""
        # Create a mock axes
        ax = mock.MagicMock()
        
        self.tool.set_scale(ax, 'log')
        
        ax.set_yscale.assert_called_once_with('log')

class TestToolHome:
    """Test the ToolHome class."""
    
    def setup_method(self):
        self.fig = Figure()
        self.canvas = mock.MagicMock()
        self.fig.canvas = self.canvas
        self.toolmanager = ToolManager(self.fig)
        self.tool = ToolHome(self.toolmanager, 'home')
        
    def test_init(self):
        """Test initialization of ToolHome."""
        assert self.tool.name == 'home'
        assert self.tool.toolmanager == self.toolmanager
        assert self.tool.figure is None
        assert self.tool._on_trigger == 'home'


class TestToolBack:
    """Test the ToolBack class."""
    
    def setup_method(self):
        self.fig = Figure()
        self.canvas = mock.MagicMock()
        self.fig.canvas = self.canvas
        self.toolmanager = ToolManager(self.fig)
        self.tool = ToolBack(self.toolmanager, 'back')
        
    def test_init(self):
        """Test initialization of ToolBack."""
        assert self.tool.name == 'back'
        assert self.tool.toolmanager == self.toolmanager
        assert self.tool.figure is None
        assert self.tool._on_trigger == 'back'


class TestToolForward:
    """Test the ToolForward class."""
    
    def setup_method(self):
        self.fig = Figure()
        self.canvas = mock.MagicMock()
        self.fig.canvas = self.canvas
        self.toolmanager = ToolManager(self.fig)
        self.tool = ToolForward(self.toolmanager, 'forward')
        
    def test_init(self):
        """Test initialization of ToolForward."""
        assert self.tool.name == 'forward'
        assert self.tool.toolmanager == self.toolmanager
        assert self.tool.figure is None
        assert self.tool._on_trigger == 'forward'


class TestToolCopyToClipboardBase:
    """Test the ToolCopyToClipboardBase class."""
    
    def setup_method(self):
        self.fig = Figure()
        self.canvas = mock.MagicMock()
        self.fig.canvas = self.canvas
        self.toolmanager = ToolManager(self.fig)
        self.tool = ToolCopyToClipboardBase(self.toolmanager, 'copy')
        
    def test_trigger(self):
        """Test trigger method."""
        # Mock message_event
        self.toolmanager.message_event = mock.MagicMock()
        
        # Call trigger
        self.tool.trigger()
        
        # Check that message_event was called
        self.toolmanager.message_event.assert_called_once_with(
            "Copy tool is not available", self.tool)


# Test utility functions

    """Test add_tools_to_manager function."""
    toolmanager = mock.MagicMock()
    tools_dict = {'tool1': ToolBase, 'tool2': ToolToggleBase}
    
    add_tools_to_manager(toolmanager, tools_dict)
    
    # Check that add_tool was called for each tool
    toolmanager.add_tool.assert_any_call('tool1', ToolBase)
    toolmanager.add_tool.assert_any_call('tool2', ToolToggleBase)
    assert toolmanager.add_tool.call_count == 2


def test_add_tools_to_container():
    """Test add_tools_to_container function."""
    container = mock.MagicMock()
    tools_list = [
        ['group1', ['tool1', 'tool2']],
        ['group2', ['tool3']]
    ]
    
    add_tools_to_container(container, tools_list)
    
    # Check that add_tool was called for each tool with correct group and position
    container.add_tool.assert_any_call('tool1', 'group1', 0)
    container.add_tool.assert_any_call('tool2', 'group1', 1)
    container.add_tool.assert_any_call('tool3', 'group2', 0)
    assert container.add_tool.call_count == 3
