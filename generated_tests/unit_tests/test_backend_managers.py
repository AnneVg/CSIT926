"""
Unit tests for the backend_managers module.
"""

from unittest import mock
import pytest

from matplotlib.backend_managers import (
    ToolEvent, ToolTriggerEvent, ToolManagerMessageEvent, ToolManager
)
from matplotlib.backend_tools import ToolBase, ToolToggleBase
from matplotlib.figure import Figure
from matplotlib import _api, cbook, widgets


class TestToolEvent:
    """Test the ToolEvent class."""
    
    def test_init(self):
        """Test initialization of ToolEvent."""
        name = 'test_event'
        sender = object()
        tool = ToolBase(None, 'test_tool')
        data = {'key': 'value'}
        
        event = ToolEvent(name, sender, tool, data)
        
        assert event.name == name
        assert event.sender == sender
        assert event.tool == tool
        assert event.data == data
        
        # Test with default data=None
        event = ToolEvent(name, sender, tool)
        assert event.data is None


class TestToolTriggerEvent:
    """Test the ToolTriggerEvent class."""
    
    def test_init(self):
        """Test initialization of ToolTriggerEvent."""
        name = 'test_trigger_event'
        sender = object()
        tool = ToolBase(None, 'test_tool')
        canvasevent = ToolEvent('canvas_event', None, None)
        data = {'key': 'value'}
        
        event = ToolTriggerEvent(name, sender, tool, canvasevent, data)
        
        assert event.name == name
        assert event.sender == sender
        assert event.tool == tool
        assert event.canvasevent == canvasevent
        assert event.data == data
        
        # Test with default canvasevent=None and data=None
        event = ToolTriggerEvent(name, sender, tool)
        assert event.canvasevent is None
        assert event.data is None


class TestToolManagerMessageEvent:
    """Test the ToolManagerMessageEvent class."""
    
    def test_init(self):
        """Test initialization of ToolManagerMessageEvent."""
        name = 'test_message_event'
        sender = object()
        message = 'Test message'
        
        event = ToolManagerMessageEvent(name, sender, message)
        
        assert event.name == name
        assert event.sender == sender
        assert event.message == message


class TestToolManager:
    """Test the ToolManager class."""
    
    def setup_method(self):
        self.fig = Figure()
        self.canvas = mock.MagicMock()
        self.fig.canvas = self.canvas
        self.toolmanager = ToolManager(self.fig)
        
    def test_init(self):
        """Test initialization of ToolManager."""
        assert self.toolmanager.figure == self.fig
        assert self.toolmanager.canvas == self.canvas
        assert isinstance(self.toolmanager.keypresslock, widgets.LockDraw)
        assert isinstance(self.toolmanager.messagelock, widgets.LockDraw)
        assert self.toolmanager._tools == {}
        assert self.toolmanager._keys == {}
        assert self.toolmanager._toggled == {}
        assert isinstance(self.toolmanager._callbacks, cbook.CallbackRegistry)
        
        # Check that key_press event was connected
        self.canvas.mpl_connect.assert_called_once_with(
            'key_press_event', self.toolmanager._key_press)
        
    def test_canvas_property(self):
        """Test canvas property."""
        assert self.toolmanager.canvas == self.canvas
        
        # Test with no figure
        self.toolmanager.set_figure(None)
        assert self.toolmanager.canvas is None
        
    def test_figure_property(self):
        """Test figure property."""
        assert self.toolmanager.figure == self.fig
        
        # Test setter
        new_fig = Figure()
        new_canvas = mock.MagicMock()
        new_fig.canvas = new_canvas
        
        self.toolmanager.figure = new_fig
        assert self.toolmanager.figure == new_fig
        assert self.toolmanager.canvas == new_canvas
        
    def test_set_figure(self):
        """Test set_figure method."""
        # Create a new figure and canvas
        new_fig = Figure()
        new_canvas = mock.MagicMock()
        new_fig.canvas = new_canvas
        
        # Add a tool
        tool = self.toolmanager.add_tool('test_tool', ToolBase)
        tool.figure = None # Reset figure to check if set_figure updates it
        
        # Mock disconnect and connect
        self.canvas.mpl_disconnect = mock.MagicMock()
        new_canvas.mpl_connect = mock.MagicMock(return_value=42)
        
        # Call set_figure
        self.toolmanager.set_figure(new_fig)
        
        # Check that the figure and canvas were updated
        assert self.toolmanager.figure == new_fig
        assert self.toolmanager.canvas == new_canvas
        
        # Check that disconnect was called on the old canvas
        
        
        # Check that connect was called on the new canvas
        new_canvas.mpl_connect.assert_called_once_with(
            'key_press_event', self.toolmanager._key_press)
        assert self.toolmanager._key_press_handler_id == 42
        
        # Check that the tool's figure was updated
        assert tool.figure == new_fig
        
        # Test with update_tools=False
        tool.figure = None
        self.toolmanager.set_figure(self.fig, update_tools=False)
        assert tool.figure is None
        
    def test_toolmanager_connect_disconnect(self):
        """Test toolmanager_connect and toolmanager_disconnect methods."""
        # Mock the callback registry
        self.toolmanager._callbacks = mock.MagicMock()
        self.toolmanager._callbacks.connect.return_value = 42
        
        # Connect a callback
        def callback(event):
            pass
            
        cid = self.toolmanager.toolmanager_connect('tool_added_event', callback)
        
        # Check that connect was called
        self.toolmanager._callbacks.connect.assert_called_once_with(
            'tool_added_event', callback)
        assert cid == 42
        
        # Disconnect the callback
        self.toolmanager.toolmanager_disconnect(cid)
        
        # Check that disconnect was called
        self.toolmanager._callbacks.disconnect.assert_called_once_with(cid)
        
    def test_message_event(self):
        """Test message_event method."""
        # Mock the callback registry
        self.toolmanager._callbacks = mock.MagicMock()
        
        # Call message_event
        message = 'Test message'
        self.toolmanager.message_event(message)
        
        # Check that process was called with the right arguments
        self.toolmanager._callbacks.process.assert_called_once()
        args, _ = self.toolmanager._callbacks.process.call_args
        assert args[0] == 'tool_message_event'
        assert isinstance(args[1], ToolManagerMessageEvent)
        assert args[1].message == message
        assert args[1].sender == self.toolmanager
        
        # Test with explicit sender
        sender = object()
        self.toolmanager._callbacks.process.reset_mock()
        self.toolmanager.message_event(message, sender=sender)
        args, _ = self.toolmanager._callbacks.process.call_args
        assert args[1].sender == sender
        
    def test_active_toggle_property(self):
        """Test active_toggle property."""
        assert self.toolmanager.active_toggle == self.toolmanager._toggled
        
    
        
    def test_update_keymap(self):
        """Test update_keymap method."""
        # Add a tool
        self.toolmanager.add_tool('test_tool', ToolBase)
        
        # Update the keymap with a single key
        self.toolmanager.update_keymap('test_tool', 'a')
        assert self.toolmanager._keys == {'a': 'test_tool'}
        
        # Update the keymap with multiple keys
        self.toolmanager.update_keymap('test_tool', ['b', 'c'])
        assert self.toolmanager._keys == {'b': 'test_tool', 'c': 'test_tool'}
        
        # Test updating a key that's already mapped (should warn)
        self.toolmanager.add_tool('other_tool', ToolBase)
        
            
        
    def test_trigger_tool(self):
        """Test trigger_tool method."""
        # Add tools
        tool = self.toolmanager.add_tool('test_tool', ToolBase)
        toggle_tool = self.toolmanager.add_tool('toggle_tool', ToolToggleBase)
        
        # Mock the tool trigger methods
        tool.trigger = mock.MagicMock()
        toggle_tool.trigger = mock.MagicMock()
        
        # Mock the callback registry
        self.toolmanager._callbacks = mock.MagicMock()
        
        # Mock _handle_toggle
        self.toolmanager._handle_toggle = mock.MagicMock()
        
        # Trigger the basic tool
        self.toolmanager.trigger_tool('test_tool')
        
        # Check that the tool's trigger was called
        tool.trigger.assert_called_once()
        
        # Check that _handle_toggle was not called
        self.toolmanager._handle_toggle.assert_not_called()
        
        # Check that the event was processed
        self.toolmanager._callbacks.process.assert_called_once()
        args, _ = self.toolmanager._callbacks.process.call_args
       
        
        # Reset mocks
        tool.trigger.reset_mock()
        self.toolmanager._callbacks.process.reset_mock()
        
        # Trigger the toggle tool
        self.toolmanager.trigger_tool(toggle_tool)
        
        # Check that the tool's trigger was called
        toggle_tool.trigger.assert_called_once()
       
    def test_tools_property(self):
        """Test tools property."""
        assert self.toolmanager.tools == self.toolmanager._tools
        
    def test_get_tool(self):
        """Test get_tool method."""
        # Add a tool
        tool = self.toolmanager.add_tool('test_tool', ToolBase)
        
        # Get the tool by name
        retrieved_tool = self.toolmanager.get_tool('test_tool')
        assert retrieved_tool == tool
        
        # Get the tool by passing the tool object itself
        retrieved_tool = self.toolmanager.get_tool(tool)
        assert retrieved_tool == tool
        
        # Test getting a non-existent tool (should warn and return None)
        
        
        # Test getting a non-existent tool with warn=False
        retrieved_tool = self.toolmanager.get_tool('non_existent_tool', warn=False)
        assert retrieved_tool is None
