"""
Unit tests for the backend_bases module.
"""

import io
import os
import sys
from unittest import mock
import numpy as np
import pytest

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backend_bases import (
    FigureCanvasBase, RendererBase, GraphicsContextBase, MouseButton, 
    MouseEvent, KeyEvent, LocationEvent, PickEvent, TimerBase, Event,
    DrawEvent, ResizeEvent, CloseEvent, _Mode, NavigationToolbar2,
    ToolContainerBase, cursors, register_backend, get_registered_canvas_class
)
from matplotlib.figure import Figure
from matplotlib.transforms import Affine2D, TransformNode
from matplotlib.path import Path
from matplotlib import _api


class TestRendererBase:
    """Test the RendererBase class."""
    
    def setup_method(self):
        self.renderer = RendererBase()
        
    def test_draw_path(self):
        """Test that draw_path raises NotImplementedError."""
        with pytest.raises(NotImplementedError):
            self.renderer.draw_path(None, None, None)
            
    def test_draw_image(self):
        """Test that draw_image raises NotImplementedError."""
        with pytest.raises(NotImplementedError):
            self.renderer.draw_image(None, 0, 0, None)
            
    def test_draw_gouraud_triangles(self):
        """Test that draw_gouraud_triangles raises NotImplementedError."""
        with pytest.raises(NotImplementedError):
            self.renderer.draw_gouraud_triangles(None, None, None, None)
            
    def test_option_image_nocomposite(self):
        """Test option_image_nocomposite returns False by default."""
        assert self.renderer.option_image_nocomposite() is False
        
    def test_option_scale_image(self):
        """Test option_scale_image returns False by default."""
        assert self.renderer.option_scale_image() is False
        
    def test_get_image_magnification(self):
        """Test get_image_magnification returns 1.0 by default."""
        assert self.renderer.get_image_magnification() == 1.0
        
    def test_points_to_pixels(self):
        """Test points_to_pixels returns the input by default."""
        points = 12.0
        assert self.renderer.points_to_pixels(points) == points
        
    def test_new_gc(self):
        """Test new_gc returns a GraphicsContextBase instance."""
        gc = self.renderer.new_gc()
        assert isinstance(gc, GraphicsContextBase)
        
    def test_draw_markers(self):
        """Test draw_markers calls draw_path for each vertex."""
        # Mock the draw_path method
        self.renderer.draw_path = mock.MagicMock()
        
        # Create a simple path with two vertices
        path = Path([(0, 0), (1, 1)])
        marker_path = Path.unit_circle()
        marker_trans = Affine2D().scale(0.5)
        
        # Call draw_markers
        self.renderer.draw_markers(
            gc=GraphicsContextBase(),
            marker_path=marker_path,
            marker_trans=marker_trans,
            path=path,
            trans=Affine2D(),
            rgbFace=(1, 0, 0)
        )
        
        # Check that draw_path was called twice (once for each vertex)
        assert self.renderer.draw_path.call_count == 2
        
    def test_draw_path_collection(self):
        """Test draw_path_collection calls draw_path for each path."""
        # Mock the draw_path method
        self.renderer.draw_path = mock.MagicMock()
        
        # Create a simple path
        path = Path([(0, 0), (1, 1)])
        
        # Call draw_path_collection
        self.renderer.draw_path_collection(
            gc=GraphicsContextBase(),
            master_transform=Affine2D(),
            paths=[path],
            all_transforms=[Affine2D().scale(2)],
            offsets=[(0, 0)],
            offset_trans=Affine2D(),
            facecolors=[(1, 0, 0)],
            edgecolors=[(0, 0, 0)],
            linewidths=[1],
            linestyles=['-'],
            antialiaseds=[True],
            urls=[None],
            offset_position='screen'
        )
        
        # Check that draw_path was called once
        assert self.renderer.draw_path.call_count == 1


class TestGraphicsContextBase:
    """Test the GraphicsContextBase class."""
    
    def setup_method(self):
        self.gc = GraphicsContextBase()
        
    def test_init(self):
        """Test initialization of GraphicsContextBase."""
        assert self.gc._alpha == 1.0
        assert self.gc._forced_alpha is False
        assert self.gc._antialiased == 1
        assert self.gc._capstyle.name == 'butt'
        assert self.gc._cliprect is None
        assert self.gc._clippath is None
        assert self.gc._dashes == (0, None)
        assert self.gc._joinstyle.name == 'round'
        assert self.gc._linestyle == 'solid'
        assert self.gc._linewidth == 1
        assert self.gc._rgb == (0.0, 0.0, 0.0, 1.0)
        assert self.gc._hatch is None
        assert self.gc._hatch_color is None
        assert self.gc._url is None
        assert self.gc._gid is None
        assert self.gc._snap is None
        assert self.gc._sketch is None
        
    def test_copy_properties(self):
        """Test copy_properties method."""
        gc2 = GraphicsContextBase()
        gc2.set_alpha(0.5)
        gc2.set_antialiased(False)
        gc2.set_linewidth(2.0)
        gc2.set_url('http://example.com')
        
        self.gc.copy_properties(gc2)
        
        assert self.gc._alpha == 0.5
        assert self.gc._antialiased == 0
        assert self.gc._linewidth == 2.0
        assert self.gc._url == 'http://example.com'
        
    def test_set_alpha(self):
        """Test set_alpha method."""
        self.gc.set_alpha(0.5)
        assert self.gc._alpha == 0.5
        assert self.gc._forced_alpha is True
        
        self.gc.set_alpha(None)
        assert self.gc._alpha == 1.0
        assert self.gc._forced_alpha is False
        
    def test_set_antialiased(self):
        """Test set_antialiased method."""
        self.gc.set_antialiased(False)
        assert self.gc._antialiased == 0
        
        self.gc.set_antialiased(True)
        assert self.gc._antialiased == 1
        
    def test_set_capstyle(self):
        """Test set_capstyle method."""
        self.gc.set_capstyle('round')
        assert self.gc._capstyle.name == 'round'
        
        self.gc.set_capstyle('butt')
        assert self.gc._capstyle.name == 'butt'
        
        self.gc.set_capstyle('projecting')
        assert self.gc._capstyle.name == 'projecting'
        
    def test_set_clip_rectangle(self):
        """Test set_clip_rectangle method."""
        from matplotlib.transforms import Bbox
        bbox = Bbox([[0, 0], [1, 1]])
        self.gc.set_clip_rectangle(bbox)
        assert self.gc._cliprect is bbox
        
    def test_set_clip_path(self):
        """Test set_clip_path method."""
        from matplotlib.transforms import TransformedPath
        path = Path([(0, 0), (1, 0), (1, 1), (0, 1)])
        transform = Affine2D()
        clip_path = TransformedPath(path, transform)
        
        self.gc.set_clip_path(clip_path)
        assert self.gc._clippath is clip_path
        
    def test_set_dashes(self):
        """Test set_dashes method."""
        self.gc.set_dashes(5, [5, 10])
        assert self.gc._dashes == (5, [5, 10])
        
        # Test with invalid dash list (negative values)
        with pytest.raises(ValueError):
            self.gc.set_dashes(0, [-1, 2])
            
        # Test with invalid dash list (all zeros)
        with pytest.raises(ValueError):
            self.gc.set_dashes(0, [0, 0])
            
    def test_set_foreground(self):
        """Test set_foreground method."""
        self.gc.set_foreground('red')
        assert self.gc._rgb[:3] == (1.0, 0.0, 0.0)
        
        self.gc.set_alpha(0.5)
        self.gc.set_foreground('blue')
        assert self.gc._rgb == (0.0, 0.0, 1.0, 0.5)
        
    def test_set_joinstyle(self):
        """Test set_joinstyle method."""
        self.gc.set_joinstyle('miter')
        assert self.gc._joinstyle.name == 'miter'
        
        self.gc.set_joinstyle('round')
        assert self.gc._joinstyle.name == 'round'
        
        self.gc.set_joinstyle('bevel')
        assert self.gc._joinstyle.name == 'bevel'
        
    def test_set_linewidth(self):
        """Test set_linewidth method."""
        self.gc.set_linewidth(2.5)
        assert self.gc._linewidth == 2.5
        
    def test_set_url(self):
        """Test set_url method."""
        url = 'http://example.com'
        self.gc.set_url(url)
        assert self.gc._url == url
        
    def test_set_gid(self):
        """Test set_gid method."""
        gid = 'test_id'
        self.gc.set_gid(gid)
        assert self.gc._gid == gid
        
    def test_set_snap(self):
        """Test set_snap method."""
        self.gc.set_snap(True)
        assert self.gc._snap is True
        
        self.gc.set_snap(False)
        assert self.gc._snap is False
        
        self.gc.set_snap(None)
        assert self.gc._snap is None
        
    def test_set_hatch(self):
        """Test set_hatch method."""
        hatch = '/'
        self.gc.set_hatch(hatch)
        assert self.gc._hatch == hatch
        
    def test_get_hatch_path(self):
        """Test get_hatch_path method."""
        self.gc.set_hatch('/')
        path = self.gc.get_hatch_path()
        assert isinstance(path, Path)
        
        self.gc.set_hatch(None)
        assert self.gc.get_hatch_path() is None
        
    def test_get_hatch_color(self):
        """Test get_hatch_color method."""
        assert self.gc.get_hatch_color() is None
        
        color = (1, 0, 0)
        self.gc.set_hatch_color(color)
        assert self.gc.get_hatch_color() == color
        
    def test_get_sketch_params(self):
        """Test get_sketch_params method."""
        assert self.gc.get_sketch_params() is None
        
        self.gc.set_sketch_params(scale=10, length=20, randomness=5)
        assert self.gc.get_sketch_params() == (10, 20, 5)


class TestTimerBase:
    """Test the TimerBase class."""
    
    def setup_method(self):
        self.timer = TimerBase()
        
    def test_init(self):
        """Test initialization of TimerBase."""
        assert self.timer.callbacks == []
        assert self.timer.interval == 1000
        assert self.timer.single_shot is False
        
        # Test with custom interval and callbacks
        callback = (lambda: None, (), {})
        timer = TimerBase(interval=500, callbacks=[callback])
        assert timer.callbacks == [callback]
        assert timer.interval == 500
        
    def test_interval_property(self):
        """Test interval property."""
        self.timer.interval = 500
        assert self.timer._interval == 500
        
        # Test with float value
        self.timer.interval = 500.5
        assert self.timer._interval == 500  # Should be converted to int
        
        # Test with value less than 1
        self.timer.interval = 0
        assert self.timer._interval == 1  # Should be at least 1
        
    def test_single_shot_property(self):
        """Test single_shot property."""
        assert self.timer.single_shot is False
        
        self.timer.single_shot = True
        assert self.timer._single is True
        
    def test_add_callback(self):
        """Test add_callback method."""
        def callback():
            pass
            
        self.timer.add_callback(callback)
        assert len(self.timer.callbacks) == 1
        assert self.timer.callbacks[0][0] == callback
        
        # Test with args and kwargs
        self.timer.add_callback(callback, 1, 2, a=3)
        assert len(self.timer.callbacks) == 2
        assert self.timer.callbacks[1] == (callback, (1, 2), {'a': 3})
        
        # Test that it returns the callback function (for decorator usage)
        assert self.timer.add_callback(callback) == callback
        
    def test_remove_callback(self):
        """Test remove_callback method."""
        def callback1():
            pass
            
        def callback2():
            pass
            
        self.timer.add_callback(callback1)
        self.timer.add_callback(callback2)
        assert len(self.timer.callbacks) == 2
        
        self.timer.remove_callback(callback1)
        assert len(self.timer.callbacks) == 1
        assert self.timer.callbacks[0][0] == callback2
        
        # Test with args and kwargs
        self.timer.callbacks = []
        self.timer.add_callback(callback1, 1, 2, a=3)
        self.timer.remove_callback(callback1, 1, 2, a=3)
        assert len(self.timer.callbacks) == 0
        
    def test_on_timer(self):
        """Test _on_timer method."""
        # Mock callback that returns 0 (should be removed)
        callback1 = mock.MagicMock(return_value=0)
        # Mock callback that returns None (should not be removed)
        callback2 = mock.MagicMock(return_value=None)
        
        self.timer.add_callback(callback1)
        self.timer.add_callback(callback2)
        
        # Mock the stop method
        self.timer.stop = mock.MagicMock()
        
        self.timer._on_timer()
        
        # Check that both callbacks were called
        callback1.assert_called_once()
        callback2.assert_called_once()
        
        # Check that callback1 was removed
        assert len(self.timer.callbacks) == 1
        assert self.timer.callbacks[0][0] == callback2
        
        # Check that stop was not called (still have one callback)
        self.timer.stop.assert_not_called()
        
        # Remove the remaining callback and call _on_timer again
        self.timer.callbacks = []
        self.timer._on_timer()
        
        # Check that stop was called (no callbacks left)
        self.timer.stop.assert_called_once()


class TestEvent:
    """Test the Event class."""
    
    def test_init(self):
        """Test initialization of Event."""
        canvas = FigureCanvasBase(Figure())
        name = 'test_event'
        event = Event(name, canvas)
        
        assert event.name == name
        assert event.canvas == canvas
        assert event.guiEvent is None
        
        # Test with guiEvent
        gui_event = object()
        event = Event(name, canvas, gui_event)
        assert event.guiEvent is gui_event
        
    def test_process(self):
        """Test _process method."""
        canvas = FigureCanvasBase(Figure())
        name = 'test_event'
        event = Event(name, canvas)
        
        # Mock the canvas.callbacks.process method
        canvas.callbacks.process = mock.MagicMock()
        
        # Set a guiEvent
        gui_event = object()
        event.guiEvent = gui_event
        
        event._process()
        
        # Check that process was called with the right arguments
        canvas.callbacks.process.assert_called_once_with(name, event)
        
        # Check that guiEvent was set to None
        assert event.guiEvent is None


class TestLocationEvent:
    """Test the LocationEvent class."""
    
    def test_init(self):
        """Test initialization of LocationEvent."""
        canvas = FigureCanvasBase(Figure())
        name = 'test_event'
        x, y = 100, 200
        event = LocationEvent(name, canvas, x, y)
        
        assert event.name == name
        assert event.canvas == canvas
        assert event.x == x
        assert event.y == y
        assert event.inaxes is None
        assert event.xdata is None
        assert event.ydata is None
        
        # Test with None coordinates
        event = LocationEvent(name, canvas, None, None)
        assert event.x is None
        assert event.y is None
        
        # Test with float coordinates (should be converted to int)
        event = LocationEvent(name, canvas, 100.5, 200.5)
        assert event.x == 100
        assert event.y == 200
        assert isinstance(event.x, int)
        assert isinstance(event.y, int)
        
    def test_inaxes(self):
        """Test that inaxes is set correctly when coordinates are within an axes."""
        fig = Figure()
        canvas = FigureCanvasBase(fig)
        ax = fig.add_subplot(111)
        
        # Set up the figure and axes
        fig.set_size_inches(8, 6)
        fig.tight_layout()
        
        # Create a LocationEvent with coordinates inside the axes
        # Note: This is a bit tricky because we need to convert between 
        # figure coordinates and display coordinates
        event = LocationEvent('test_event', canvas, 400, 300)
        
        # Mock the canvas.inaxes method to return our axes
        canvas.inaxes = mock.MagicMock(return_value=ax)
        
        # Create a new event to trigger _set_inaxes
        event = LocationEvent('test_event', canvas, 400, 300)
        
        # Check that inaxes is set to our axes
        assert event.inaxes is ax
        
        # Check that canvas.inaxes was called with the right coordinates
        canvas.inaxes.assert_called_once_with((400, 300))


class TestMouseEvent:
    """Test the MouseEvent class."""
    
    def test_init(self):
        """Test initialization of MouseEvent."""
        canvas = FigureCanvasBase(Figure())
        name = 'button_press_event'
        x, y = 100, 200
        button = MouseButton.LEFT
        key = 'shift'
        
        event = MouseEvent(name, canvas, x, y, button, key)
        
        assert event.name == name
        assert event.canvas == canvas
        assert event.x == x
        assert event.y == y
        assert event.button == button
        assert event.key == key
        assert event.step == 0
        assert event.dblclick is False
        assert event.buttons is None
        
        # Test with scroll event and step
        event = MouseEvent('scroll_event', canvas, x, y, step=1)
        assert event.button == 'up'
        assert event.step == 1
        
        event = MouseEvent('scroll_event', canvas, x, y, step=-1)
        assert event.button == 'down'
        assert event.step == -1
        
        # Test with motion_notify_event and buttons
        buttons = {MouseButton.LEFT, MouseButton.RIGHT}
        event = MouseEvent('motion_notify_event', canvas, x, y, buttons=buttons)
        assert event.buttons == buttons
        
        # Test with dblclick
        event = MouseEvent(name, canvas, x, y, button, key, dblclick=True)
        assert event.dblclick is True
        
    def test_buttons_validation(self):
        """Test that buttons is only allowed for motion_notify_event."""
        canvas = FigureCanvasBase(Figure())
        
        # This should work
        MouseEvent('motion_notify_event', canvas, 100, 200, buttons={MouseButton.LEFT})
        
        # This should raise ValueError
        with pytest.raises(ValueError):
            MouseEvent('button_press_event', canvas, 100, 200, 
                      buttons={MouseButton.LEFT})


class TestKeyEvent:
    """Test the KeyEvent class."""
    
    def test_init(self):
        """Test initialization of KeyEvent."""
        canvas = FigureCanvasBase(Figure())
        name = 'key_press_event'
        key = 'shift'
        x, y = 100, 200
        
        event = KeyEvent(name, canvas, key, x, y)
        
        assert event.name == name
        assert event.canvas == canvas
        assert event.key == key
        assert event.x == x
        assert event.y == y


class TestPickEvent:
    """Test the PickEvent class."""
    
    def test_init(self):
        """Test initialization of PickEvent."""
        canvas = FigureCanvasBase(Figure())
        name = 'pick_event'
        mouseevent = MouseEvent('button_press_event', canvas, 100, 200, MouseButton.LEFT)
        artist = plt.Line2D([], [])
        
        event = PickEvent(name, canvas, mouseevent, artist)
        
        assert event.name == name
        assert event.canvas == canvas
        assert event.mouseevent == mouseevent
        assert event.artist == artist
        
        # Test with additional kwargs
        event = PickEvent(name, canvas, mouseevent, artist, ind=[0, 1], prop={'color': 'red'})
        assert event.ind == [0, 1]
        assert event.prop == {'color': 'red'}


class TestFigureCanvasBase:
    """Test the FigureCanvasBase class."""
    
    def setup_method(self):
        self.fig = Figure()
        self.canvas = FigureCanvasBase(self.fig)
        
    def test_init(self):
        """Test initialization of FigureCanvasBase."""
        assert self.canvas.figure == self.fig
        assert self.fig.canvas == self.canvas
        assert self.canvas.manager is None
        assert self.canvas._button is None
        assert self.canvas._key is None
        assert self.canvas.mouse_grabber is None
        
    def test_callbacks_property(self):
        """Test callbacks property."""
        assert self.canvas.callbacks == self.fig._canvas_callbacks
        
    def test_key_press_handler_id_property(self):
        """Test button_pick_id property."""
        assert self.canvas.button_pick_id == self.fig._button_pick_id
        
    def test_scroll_pick_id_property(self):
        """Test scroll_pick_id property."""
        assert self.canvas.scroll_pick_id == self.fig._scroll_pick_id
        
    def test_inaxes(self):
        """Test inaxes method."""
        # Add an axes to the figure
        ax = self.fig.add_subplot(111)
        
        # Mock the contains_point method to return True
        ax.patch.contains_point = mock.MagicMock(return_value=True)
        
        # Test with a point that's in the axes
        result = self.canvas.inaxes((100, 100))
        assert result == ax
        
        # Mock the contains_point method to return False
        ax.patch.contains_point = mock.MagicMock(return_value=False)
        
        # Test with a point that's not in any axes
        result = self.canvas.inaxes((100, 100))
        assert result is None
        
    def test_grab_mouse(self):
        """Test grab_mouse method."""
        ax = self.fig.add_subplot(111)
        
        # Test grabbing the mouse
        self.canvas.grab_mouse(ax)
        assert self.canvas.mouse_grabber == ax
        
        # Test that trying to grab with another axes raises RuntimeError
        ax2 = self.fig.add_subplot(222)
        with pytest.raises(RuntimeError):
            self.canvas.grab_mouse(ax2)
            
    def test_release_mouse(self):
        """Test release_mouse method."""
        ax = self.fig.add_subplot(111)
        
        # Grab the mouse first
        self.canvas.grab_mouse(ax)
        assert self.canvas.mouse_grabber == ax
        
        # Release the mouse
        self.canvas.release_mouse(ax)
        assert self.canvas.mouse_grabber is None
        
        # Test releasing when not grabbed (should not raise)
        self.canvas.release_mouse(ax)
        
    def test_mpl_connect_disconnect(self):
        """Test mpl_connect and mpl_disconnect methods."""
        # Mock the callbacks.connect method
        self.canvas.callbacks.connect = mock.MagicMock(return_value=42)
        
        # Connect a callback
        def callback(event):
            pass
            
        cid = self.canvas.mpl_connect('button_press_event', callback)
        
        # Check that callbacks.connect was called with the right arguments
        self.canvas.callbacks.connect.assert_called_once_with('button_press_event', callback)
        assert cid == 42
        
        # Mock the callbacks.disconnect method
        self.canvas.callbacks.disconnect = mock.MagicMock()
        
        # Disconnect the callback
        self.canvas.mpl_disconnect(cid)
        
        # Check that callbacks.disconnect was called with the right arguments
        self.canvas.callbacks.disconnect.assert_called_once_with(cid)
        
    def test_get_default_filename(self):
        """Test get_default_filename method."""
        # Default case
        assert self.canvas.get_default_filename() == 'image.png'
        
        # With a manager and window title
        self.canvas.manager = mock.MagicMock()
        self.canvas.manager.get_window_title.return_value = 'Figure 1'
        assert self.canvas.get_default_filename() == 'Figure 1.png'
        
        # With special characters in the title
        self.canvas.manager.get_window_title.return_value = 'Figure 1: <test>/\\"|?*'
        assert self.canvas.get_default_filename() == 'Figure 1__test_________.png'
        
    def test_get_default_filetype(self):
        """Test get_default_filetype method."""
        # Should return the value from rcParams
        with matplotlib.rc_context({'savefig.format': 'jpg'}):
            assert self.canvas.get_default_filetype() == 'jpg'
            
    def test_get_supported_filetypes(self):
        """Test get_supported_filetypes method."""
        filetypes = self.canvas.get_supported_filetypes()
        assert isinstance(filetypes, dict)
        assert 'png' in filetypes
        assert 'pdf' in filetypes
        
    def test_get_supported_filetypes_grouped(self):
        """Test get_supported_filetypes_grouped method."""
        grouped = self.canvas.get_supported_filetypes_grouped()
        assert isinstance(grouped, dict)
        
        # Check that the values are lists of extensions
        for name, extensions in grouped.items():
            assert isinstance(extensions, list)
            assert all(isinstance(ext, str) for ext in extensions)


class TestNavigationToolbar2:
    """Test the NavigationToolbar2 class."""
    
    def setup_method(self):
        self.fig = Figure()
        self.canvas = FigureCanvasBase(self.fig)
        self.toolbar = NavigationToolbar2(self.canvas)
        
    def test_init(self):
        """Test initialization of NavigationToolbar2."""
        assert self.toolbar.canvas == self.canvas
        assert self.canvas.toolbar == self.toolbar
        assert self.toolbar._nav_stack is not None
        assert self.toolbar._last_cursor == cursors.POINTER
        assert self.toolbar.mode == _Mode.NONE
        assert self.toolbar._pan_info is None
        assert self.toolbar._zoom_info is None
        
    def test_set_message(self):
        """Test set_message method (default implementation does nothing)."""
        # This should not raise
        self.toolbar.set_message("test message")
        
    def test_draw_rubberband(self):
        """Test draw_rubberband method (default implementation does nothing)."""
        # This should not raise
        event = MouseEvent('button_press_event', self.canvas, 100, 200, MouseButton.LEFT)
        self.toolbar.draw_rubberband(event, 0, 0, 100, 100)
        
    def test_remove_rubberband(self):
        """Test remove_rubberband method (default implementation does nothing)."""
        # This should not raise
        self.toolbar.remove_rubberband()
        
    def test_home(self):
        """Test home method."""
        # Mock the _nav_stack.home method
        self.toolbar._nav_stack.home = mock.MagicMock()
        
        # Mock the set_history_buttons method
        self.toolbar.set_history_buttons = mock.MagicMock()
        
        # Mock the _update_view method
        self.toolbar._update_view = mock.MagicMock()
        
        self.toolbar.home()
        
        # Check that the methods were called
        self.toolbar._nav_stack.home.assert_called_once()
        self.toolbar.set_history_buttons.assert_called_once()
        self.toolbar._update_view.assert_called_once()
        
    def test_back(self):
        """Test back method."""
        # Mock the _nav_stack.back method
        self.toolbar._nav_stack.back = mock.MagicMock()
        
        # Mock the set_history_buttons method
        self.toolbar.set_history_buttons = mock.MagicMock()
        
        # Mock the _update_view method
        self.toolbar._update_view = mock.MagicMock()
        
        self.toolbar.back()
        
        # Check that the methods were called
        self.toolbar._nav_stack.back.assert_called_once()
        self.toolbar.set_history_buttons.assert_called_once()
        self.toolbar._update_view.assert_called_once()
        
    def test_forward(self):
        """Test forward method."""
        # Mock the _nav_stack.forward method
        self.toolbar._nav_stack.forward = mock.MagicMock()
        
        # Mock the set_history_buttons method
        self.toolbar.set_history_buttons = mock.MagicMock()
        
        # Mock the _update_view method
        self.toolbar._update_view = mock.MagicMock()
        
        self.toolbar.forward()
        
        # Check that the methods were called
        self.toolbar._nav_stack.forward.assert_called_once()
        self.toolbar.set_history_buttons.assert_called_once()
        self.toolbar._update_view.assert_called_once()
        
    def test_pan(self):
        """Test pan method."""
        # Test when widgetlock is not available
        self.canvas.widgetlock.available = mock.MagicMock(return_value=False)
        self.toolbar.set_message = mock.MagicMock()
        
        self.toolbar.pan()
        
        self.toolbar.set_message.assert_called_once_with("pan unavailable")
        
        # Test when widgetlock is available
        self.canvas.widgetlock.available = mock.MagicMock(return_value=True)
        self.canvas.widgetlock.release = mock.MagicMock()
        self.canvas.widgetlock.__call__ = mock.MagicMock()
        
        # Test toggling pan on
        self.toolbar.mode = _Mode.NONE
        self.toolbar.pan()
        
        assert self.toolbar.mode == _Mode.PAN
        self.canvas.widgetlock.__call__.assert_called_once_with(self.toolbar)
        
        # Test toggling pan off
        self.toolbar.pan()
        
        assert self.toolbar.mode == _Mode.NONE
        self.canvas.widgetlock.release.assert_called_once_with(self.toolbar)
        
    def test_zoom(self):
        """Test zoom method."""
        # Test when widgetlock is not available
        self.canvas.widgetlock.available = mock.MagicMock(return_value=False)
        self.toolbar.set_message = mock.MagicMock()
        
        self.toolbar.zoom()
        
        self.toolbar.set_message.assert_called_once_with("zoom unavailable")
        
        # Test when widgetlock is available
        self.canvas.widgetlock.available = mock.MagicMock(return_value=True)
        self.canvas.widgetlock.release = mock.MagicMock()
        self.canvas.widgetlock.__call__ = mock.MagicMock()
        
        # Test toggling zoom on
        self.toolbar.mode = _Mode.NONE
        self.toolbar.zoom()
        
        assert self.toolbar.mode == _Mode.ZOOM
        self.canvas.widgetlock.__call__.assert_called_once_with(self.toolbar)
        
        # Test toggling zoom off
        self.toolbar.zoom()
        
        assert self.toolbar.mode == _Mode.NONE
        self.canvas.widgetlock.release.assert_called_once_with(self.toolbar)
        
    def test_set_history_buttons(self):
        """Test set_history_buttons method (default implementation does nothing)."""
        # This should not raise
        self.toolbar.set_history_buttons()
        
    def test_push_current(self):
        """Test push_current method."""
        # Add an axes to the figure
        ax = self.fig.add_subplot(111)
        
        # Mock the _nav_stack.push method
        self.toolbar._nav_stack.push = mock.MagicMock()
        
        # Mock the set_history_buttons method
        self.toolbar.set_history_buttons = mock.MagicMock()
        
        self.toolbar.push_current()
        
        # Check that the methods were called
        self.toolbar._nav_stack.push.assert_called_once()
        self.toolbar.set_history_buttons.assert_called_once()
        
    def test_update_cursor(self):
        """Test _update_cursor method."""
        # Add an axes to the figure
        ax = self.fig.add_subplot(111)
        
        # Mock the canvas.set_cursor method
        self.canvas.set_cursor = mock.MagicMock()
        
        # Create a mouse event
        event = MouseEvent('motion_notify_event', self.canvas, 100, 200, MouseButton.LEFT)
        event.inaxes = ax
        
        # Test with ZOOM mode
        self.toolbar.mode = _Mode.ZOOM
        self.toolbar._last_cursor = cursors.POINTER
        
        self.toolbar._update_cursor(event)
        
        self.canvas.set_cursor.assert_called_once_with(cursors.SELECT_REGION)
        assert self.toolbar._last_cursor == cursors.SELECT_REGION
        
        # Reset mock
        self.canvas.set_cursor.reset_mock()
        
        # Test with PAN mode
        self.toolbar.mode = _Mode.PAN
        self.toolbar._last_cursor = cursors.POINTER
        
        self.toolbar._update_cursor(event)
        
        self.canvas.set_cursor.assert_called_once_with(cursors.MOVE)
        assert self.toolbar._last_cursor == cursors.MOVE
        
        # Reset mock
        self.canvas.set_cursor.reset_mock()
        
        # Test with no mode
        self.toolbar.mode = _Mode.NONE
        self.toolbar._last_cursor = cursors.MOVE
        
        self.toolbar._update_cursor(event)
        
        self.canvas.set_cursor.assert_called_once_with(cursors.POINTER)
        assert self.toolbar._last_cursor == cursors.POINTER


class TestRegisterBackend:
    """Test the register_backend function."""
    
    def test_register_backend(self):
        """Test register_backend function."""
        # Register a new backend
        register_backend('test', 'test_module', 'Test Description')
        
        # Check that it was added to _default_backends and _default_filetypes
        from matplotlib.backend_bases import _default_backends, _default_filetypes
        
        assert _default_backends['test'] == 'test_module'
        assert _default_filetypes['test'] == 'Test Description'
        
        # Clean up
        del _default_backends['test']
        del _default_filetypes['test']
        
    def test_get_registered_canvas_class(self):
        """Test get_registered_canvas_class function."""
        # Test with a non-existent format
        assert get_registered_canvas_class('nonexistent') is None
        
        # Test with a format that exists but hasn't been imported yet
        # We'll mock the import
        import sys
        from unittest import mock
        
        # Create a mock module with a FigureCanvas attribute
        mock_module = mock.MagicMock()
        mock_module.FigureCanvas = mock.MagicMock()
        
        # Mock the importlib.import_module function
        with mock.patch('importlib.import_module', return_value=mock_module):
            # Register a new backend
            register_backend('test', 'test_module')
            
            # Get the canvas class
            canvas_class = get_registered_canvas_class('test')
            
            # Check that it's the mock FigureCanvas
            assert canvas_class == mock_module.FigureCanvas
            
            # Check that _default_backends was updated
            from matplotlib.backend_bases import _default_backends
            assert _default_backends['test'] == mock_module.FigureCanvas
            
            # Clean up
            del _default_backends['test']


class TestMode:
    """Test the _Mode class."""
    
    def test_mode_values(self):
        """Test _Mode values."""
        assert _Mode.NONE == ""
        assert _Mode.PAN == "pan/zoom"
        assert _Mode.ZOOM == "zoom rect"
        
    def test_str_conversion(self):
        """Test string conversion of _Mode."""
        assert str(_Mode.NONE) == ""
        assert str(_Mode.PAN) == "pan/zoom"
        assert str(_Mode.ZOOM) == "zoom rect"
        
    def test_navigate_mode_property(self):
        """Test _navigate_mode property."""
        assert _Mode.NONE._navigate_mode is None
        assert _Mode.PAN._navigate_mode == "PAN"
        assert _Mode.ZOOM._navigate_mode == "ZOOM"


class TestToolContainerBase:
    """Test the ToolContainerBase class."""
    
    def setup_method(self):
        # Create a mock ToolManager
        self.toolmanager = mock.MagicMock()
        self.toolcontainer = ToolContainerBase(self.toolmanager)
        
    def test_init(self):
        """Test initialization of ToolContainerBase."""
        assert self.toolcontainer.toolmanager == self.toolmanager
        
        # Check that toolmanager_connect was called twice
        assert self.toolmanager.toolmanager_connect.call_count == 2
        
    def test_add_tool(self):
        """Test add_tool method."""
        # Create a mock tool
        tool = mock.MagicMock()
        tool.name = 'test_tool'
        tool.description = 'Test Tool'
        tool.image = None
        
        # Mock the toolmanager.get_tool method to return our tool
        self.toolmanager.get_tool.return_value = tool
        
        # Mock the add_toolitem method
        self.toolcontainer.add_toolitem = mock.MagicMock()
        
        # Call add_tool
        self.toolcontainer.add_tool('test_tool', 'Test Group')
        
        # Check that toolmanager.get_tool was called with the right arguments
        self.toolmanager.get_tool.assert_called_once_with('test_tool')
        
        # Check that add_toolitem was called with the right arguments
        self.toolcontainer.add_toolitem.assert_called_once_with(
            'test_tool', 'Test Group', -1, None, 'Test Tool', False)
        
        # Test with a toggled tool
        tool.toggled = True
        
        # Mock the toolmanager_connect method
        self.toolmanager.toolmanager_connect = mock.MagicMock()
        
        # Mock the toggle_toolitem method
        self.toolcontainer.toggle_toolitem = mock.MagicMock()
        
        # Reset the add_toolitem mock
        self.toolcontainer.add_toolitem.reset_mock()
        
        # Call add_tool
        self.toolcontainer.add_tool('test_tool', 'Test Group')
        
        # Check that add_toolitem was called with toggle=True
        self.toolcontainer.add_toolitem.assert_called_once_with(
            'test_tool', 'Test Group', -1, None, 'Test Tool', True)
        
        # Check that toolmanager_connect was called
        self.toolmanager.toolmanager_connect.assert_called_once_with(
            'tool_trigger_test_tool', self.toolcontainer._tool_toggled_cbk)
        
        # Check that toggle_toolitem was called
        self.toolcontainer.toggle_toolitem.assert_called_once_with('test_tool', True)
        
    def test_trigger_tool(self):
        """Test trigger_tool method."""
        # Call trigger_tool
        self.toolcontainer.trigger_tool('test_tool')
        
        # Check that toolmanager.trigger_tool was called with the right arguments
        self.toolmanager.trigger_tool.assert_called_once_with('test_tool', sender=self.toolcontainer)
        
    def test_add_toolitem(self):
        """Test add_toolitem method."""
        # This method must be implemented in subclasses
        with pytest.raises(NotImplementedError):
            self.toolcontainer.add_toolitem('test_tool', 'Test Group', -1, None, 'Test Tool', False)
            
    def test_toggle_toolitem(self):
        """Test toggle_toolitem method."""
        # This method must be implemented in subclasses
        with pytest.raises(NotImplementedError):
            self.toolcontainer.toggle_toolitem('test_tool', True)
            
    def test_remove_toolitem(self):
        """Test remove_toolitem method."""
        # This method must be implemented in subclasses
        with pytest.raises(NotImplementedError):
            self.toolcontainer.remove_toolitem('test_tool')
            
    def test_set_message(self):
        """Test set_message method."""
        # This method must be implemented in subclasses
        with pytest.raises(NotImplementedError):
            self.toolcontainer.set_message('Test message')
            
    def test_tool_toggled_cbk(self):
        """Test _tool_toggled_cbk method."""
        # Create a mock event
        event = mock.MagicMock()
        event.tool.name = 'test_tool'
        event.tool.toggled = True
        
        # Mock the toggle_toolitem method
        self.toolcontainer.toggle_toolitem = mock.MagicMock()
        
        # Call _tool_toggled_cbk
        self.toolcontainer._tool_toggled_cbk(event)
        
        # Check that toggle_toolitem was called with the right arguments
        self.toolcontainer.toggle_toolitem.assert_called_once_with('test_tool', True)


class TestDrawEvent:
    """Test the DrawEvent class."""
    
    def test_init(self):
        """Test initialization of DrawEvent."""
        canvas = FigureCanvasBase(Figure())
        name = 'draw_event'
        renderer = RendererBase()
        
        event = DrawEvent(name, canvas, renderer)
        
        assert event.name == name
        assert event.canvas == canvas
        assert event.renderer == renderer


class TestResizeEvent:
    """Test the ResizeEvent class."""
    
    def test_init(self):
        """Test initialization of ResizeEvent."""
        canvas = FigureCanvasBase(Figure())
        name = 'resize_event'
        
        # Mock the get_width_height method
        canvas.get_width_height = mock.MagicMock(return_value=(800, 600))
        
        event = ResizeEvent(name, canvas)
        
        assert event.name == name
        assert event.canvas == canvas
        assert event.width == 800
        assert event.height == 600
        
        # Check that get_width_height was called
        canvas.get_width_height.assert_called_once()


class TestCloseEvent:
    """Test the CloseEvent class."""
    
    def test_init(self):
        """Test initialization of CloseEvent."""
        canvas = FigureCanvasBase(Figure())
        name = 'close_event'
        
        event = CloseEvent(name, canvas)
        
        assert event.name == name
        assert event.canvas == canvas


class TestFigureManagerBase:
    """Test the FigureManagerBase class."""
    
    def setup_method(self):
        self.fig = Figure()
        self.canvas = FigureCanvasBase(self.fig)
        self.manager = FigureManagerBase(self.canvas, 1)
        
    def test_init(self):
        """Test initialization of FigureManagerBase."""
        assert self.manager.canvas == self.canvas
        assert self.canvas.manager == self.manager
        assert self.manager.num == 1
        assert self.manager.key_press_handler_id is not None
        assert self.manager.button_press_handler_id is not None
        
    def test_get_window_title(self):
        """Test get_window_title method."""
        assert self.manager.get_window_title() == "Figure 1"
        
    def test_set_window_title(self):
        """Test set_window_title method."""
        self.manager.set_window_title("Test Title")
        assert self.manager.get_window_title() == "Test Title"
        
    def test_show(self):
        """Test show method."""
        # The default implementation raises NonGuiException
        with pytest.raises(Exception):
            self.manager.show()
            
    def test_destroy(self):
        """Test destroy method."""
        # The default implementation does nothing
        self.manager.destroy()
        
    def test_full_screen_toggle(self):
        """Test full_screen_toggle method."""
        # The default implementation does nothing
        self.manager.full_screen_toggle()
        
    def test_resize(self):
        """Test resize method."""
        # The default implementation does nothing
        self.manager.resize(800, 600)
        
    def test_key_press_handler_connection(self):
        """Test that key_press_handler is connected."""
        # Mock the canvas.mpl_disconnect method
        self.canvas.mpl_disconnect = mock.MagicMock()
        
        # Disconnect the key_press_handler
        self.canvas.mpl_disconnect(self.manager.key_press_handler_id)
        
        # Check that mpl_disconnect was called with the right arguments
        self.canvas.mpl_disconnect.assert_called_once_with(self.manager.key_press_handler_id)


class TestIntegration:
    """Integration tests for backend_bases."""
    
    def test_key_press_handler(self):
        """Test key_press_handler function."""
        from matplotlib.backend_bases import key_press_handler
        
        fig = Figure()
        canvas = FigureCanvasBase(fig)
        toolbar = NavigationToolbar2(canvas)
        
        # Mock the toolbar methods
        toolbar.home = mock.MagicMock()
        toolbar.back = mock.MagicMock()
        toolbar.forward = mock.MagicMock()
        toolbar.pan = mock.MagicMock()
        toolbar.zoom = mock.MagicMock()
        toolbar.save_figure = mock.MagicMock()
        
        # Test home key
        event = KeyEvent('key_press_event', canvas, 'h')
        key_press_handler(event, canvas, toolbar)
        toolbar.home.assert_called_once()
        
        # Test back key
        event = KeyEvent('key_press_event', canvas, 'left')
        key_press_handler(event, canvas, toolbar)
        toolbar.back.assert_called_once()
        
        # Test forward key
        event = KeyEvent('key_press_event', canvas, 'right')
        key_press_handler(event, canvas, toolbar)
        toolbar.forward.assert_called_once()
        
        # Test pan key
        event = KeyEvent('key_press_event', canvas, 'p')
        key_press_handler(event, canvas, toolbar)
        toolbar.pan.assert_called_once()
        
        # Test zoom key
        event = KeyEvent('key_press_event', canvas, 'o')
        key_press_handler(event, canvas, toolbar)
        toolbar.zoom.assert_called_once()
        
        # Test save key
        event = KeyEvent('key_press_event', canvas, 's')
        key_press_handler(event, canvas, toolbar)
        toolbar.save_figure.assert_called_once()
        
    def test_button_press_handler(self):
        """Test button_press_handler function."""
        from matplotlib.backend_bases import button_press_handler
        
        fig = Figure()
        canvas = FigureCanvasBase(fig)
        toolbar = NavigationToolbar2(canvas)
        
        # Mock the toolbar methods
        toolbar.back = mock.MagicMock()
        toolbar.forward = mock.MagicMock()
        
        # Test back button
        event = MouseEvent('button_press_event', canvas, 100, 200, MouseButton.BACK)
        button_press_handler(event, canvas, toolbar)
        toolbar.back.assert_called_once()
        
        # Test forward button
        event = MouseEvent('button_press_event', canvas, 100, 200, MouseButton.FORWARD)
        button_press_handler(event, canvas, toolbar)
        toolbar.forward.assert_called_once()


class TestBackend:
    """Test the _Backend class."""
    
    def test_backend_attributes(self):
        """Test _Backend class attributes."""
        from matplotlib.backend_bases import _Backend
        
        assert _Backend.backend_version == "unknown"
        assert _Backend.FigureCanvas is None
        assert _Backend.FigureManager == FigureManagerBase
        assert _Backend.mainloop is None
        
    def test_new_figure_manager(self):
        """Test new_figure_manager class method."""
        from matplotlib.backend_bases import _Backend
        
        # Create a subclass of _Backend with a FigureCanvas
        class TestBackend(_Backend):
            FigureCanvas = FigureCanvasBase
            
        # Mock the new_figure_manager_given_figure method
        TestBackend.new_figure_manager_given_figure = mock.MagicMock()
        
        # Call new_figure_manager
        TestBackend.new_figure_manager(1, figsize=(8, 6))
        
        # Check that new_figure_manager_given_figure was called
        TestBackend.new_figure_manager_given_figure.assert_called_once()
        
    def test_new_figure_manager_given_figure(self):
        """Test new_figure_manager_given_figure class method."""
        from matplotlib.backend_bases import _Backend
        
        # Create a subclass of _Backend with a FigureCanvas
        class TestBackend(_Backend):
            FigureCanvas = FigureCanvasBase
            
        # Create a figure
        fig = Figure()
        
        # Call new_figure_manager_given_figure
        manager = TestBackend.new_figure_manager_given_figure(1, fig)
        
        # Check that a FigureManagerBase was created
        assert isinstance(manager, FigureManagerBase)
        assert manager.canvas.figure == fig
        
    def test_draw_if_interactive(self):
        """Test draw_if_interactive class method."""
        from matplotlib.backend_bases import _Backend
        import matplotlib.pyplot as plt
        
        # Create a subclass of _Backend with a FigureCanvas
        class TestBackend(_Backend):
            FigureCanvas = FigureCanvasBase
            
        # Mock the is_interactive function to return True
        with mock.patch('matplotlib.backend_bases.is_interactive', return_value=True):
            # Mock the Gcf.get_active method to return a manager
            with mock.patch('matplotlib.backend_bases.Gcf.get_active') as mock_get_active:
                # Create a mock manager
                mock_manager = mock.MagicMock()
                mock_get_active.return_value = mock_manager
                
                # Call draw_if_interactive
                TestBackend.draw_if_interactive()
                
                # Check that canvas.draw_idle was called
                mock_manager.canvas.draw_idle.assert_called_once()
                
    def test_show(self):
        """Test show class method."""
        from matplotlib.backend_bases import _Backend
        
        # Create a subclass of _Backend with a FigureCanvas and mainloop
        class TestBackend(_Backend):
            FigureCanvas = FigureCanvasBase
            mainloop = mock.MagicMock()
            
        # Mock the Gcf.get_all_fig_managers method to return a list of managers
        with mock.patch('matplotlib.backend_bases.Gcf.get_all_fig_managers') as mock_get_all:
            # Create mock managers
            mock_manager1 = mock.MagicMock()
            mock_manager2 = mock.MagicMock()
            mock_get_all.return_value = [mock_manager1, mock_manager2]
            
            # Call show with block=True
            TestBackend.show(block=True)
            
            # Check that manager.show was called for each manager
            mock_manager1.show.assert_called_once()
            mock_manager2.show.assert_called_once()
            
            # Check that mainloop was called
            TestBackend.mainloop.assert_called_once()
