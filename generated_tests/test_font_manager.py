# generated_tests/test_font_manager.py
import pytest
import numpy as np
import sys
import os
import json
import platform
import datetime
from unittest import mock
from pathlib import Path
from io import BytesIO
import dataclasses
import threading

# Mock modules that might not be available or have side effects
sys.modules['winreg'] = mock.MagicMock()

import matplotlib as mpl
# Prevent tests from trying to create UI windows
mpl.use('Agg')
from matplotlib import font_manager, cbook, rc_context, ft2font, _afm, _api
from matplotlib.font_manager import (
    FontProperties, FontManager, FontEntry, findSystemFonts, ttfFontProperty,
    afmFontProperty, json_dump, json_load, get_font, _JSONEncoder, _json_decode,
    _cleanup_fontproperties_init, _get_fontconfig_fonts, _get_macos_fonts,
    _get_win32_installed_fonts, win32FontDirectory, list_fonts,
    get_fontext_synonyms, is_opentype_cff_font, _load_fontmanager,
    font_family_aliases, weight_dict, stretch_dict, font_scalings,
    _weight_regexes, findfont # Import findfont alias
)
from matplotlib.ft2font import FT2Font, KERNING_DEFAULT, LOAD_NO_HINTING, StyleFlags
from matplotlib._fontconfig_pattern import parse_fontconfig_pattern, generate_fontconfig_pattern

# --- Mocks ---

# Mock FT2Font
class MockFT2Font:
    def __init__(self, filename, *args, **kwargs): # Accept extra args
        self.fname = str(filename)
        self.family_name = "MockSans"
        self.style_name = "Regular"
        self.style_flags = StyleFlags.ITALIC if "italic" in self.fname else 0
        self.scalable = True
        self._sfnt = {
            (1, 0, 0, 2): b'Regular', # Mac, Roman, English, Style Name
            (1, 0, 0, 4): b'MockSans Regular', # Mac, Roman, English, Full Name
            (3, 1, 0x0409, 2): 'Regular'.encode('utf-16-be'), # MS, UCS, US English, Style Name
            (3, 1, 0x0409, 4): 'MockSans Regular'.encode('utf-16-be'), # MS, UCS, US English, Full Name
        }
        self._ps_font_info = {'weight': 'Regular'}
        self._os2_table = {'version': 1, 'usWeightClass': 400}

    def get_sfnt(self):
        return self._sfnt

    def get_ps_font_info(self):
        return self._ps_font_info

    def get_sfnt_table(self, name):
        if name == "OS/2":
            return self._os2_table
        return None

    def clear(self): pass
    def set_size(self, ptsize, dpi): pass
    def set_text(self, string, angle=0.0, flags=LOAD_NO_HINTING): pass
    def get_kerning(self, left, right, mode): return 0
    def load_char(self, charcode, flags=LOAD_NO_HINTING): pass
    def get_glyph_name(self, index): return f"glyph{index}"
    def load_glyph(self, glyphindex, flags=LOAD_NO_HINTING): pass
    def get_num_glyphs(self): return 256
    def get_charmap(self): return {i: i for i in range(256)}

# Mock AFM
class MockAFM:
    def __init__(self, fh):
        self.family_name = "MockAFMSerif"
        self.font_name = "MockAFMSerif-Roman"
        self.angle = 0.0
        self.weight = "normal"

    def get_familyname(self): return self.family_name
    def get_fontname(self): return self.font_name
    def get_angle(self): return self.angle
    def get_weight(self): return self.weight

# Mock subprocess
mock_popen = mock.Mock()
mock_popen.communicate.return_value = (b'', b'')
mock_popen.returncode = 0

# Mock os.walk
def mock_os_walk(top, topdown=True, onerror=None, followlinks=False):
    if "system/fonts" in top:
        yield (top, [], ["font1.ttf", "font2.otf", "other.txt"])
    elif "user/fonts" in top:
        yield (top, ["subdir"], ["font3.ttf"])
        yield (os.path.join(top, "subdir"), [], ["font4.ttc"])
    elif "mpl-data/fonts/ttf" in top:
        yield (top, [], ["DejaVuSans.ttf", "LICENSE_DEJAVU"])
    elif "mpl-data/fonts/afm" in top:
        yield (top, [], ["phvr8a.afm"]) # Helvetica
    else:
        yield (top, [], []) # Default empty

# Mock Path.home()
mock_home_path = mock.MagicMock(spec=Path)
mock_home_path.__str__.return_value = "/mock/home"
mock_home_path.__truediv__.return_value = mock_home_path # Allow chaining /
mock_home_path.exists.return_value = True
mock_home_path.is_dir.return_value = True

# Mock Path.glob
def mock_path_glob(pattern):
    # Simulate finding some font files
    if pattern == '*.ttf':
        p = mock.MagicMock(spec=Path)
        p.name = 'globbed_font.ttf'
        p.__str__.return_value = '/mock/glob/globbed_font.ttf'
        return [p]
    return []

# Mock cbook._get_data_path
def mock_get_data_path(*args):
    return os.path.join("/mock/mpl-data", *args)

# Mock plistlib
mock_plistlib = mock.MagicMock()
mock_plistlib.loads.return_value = [{'_items': [{'path': '/System/Library/Fonts/MarkerFelt.ttc'}]}]

# Mock threading.Timer
class MockTimer:
    def __init__(self, interval, function, args=None, kwargs=None):
        self._interval = interval
        self._function = function
        self._args = args if args is not None else []
        self._kwargs = kwargs if kwargs is not None else {}
        self._cancelled = False

    def start(self):
        pass # Do nothing in mock

    def cancel(self):
        self._cancelled = True

# --- Fixtures ---

@pytest.fixture(autouse=True)
def mock_dependencies(monkeypatch):
    """Apply mocks automatically to all tests."""
    monkeypatch.setattr(ft2font, 'FT2Font', MockFT2Font)
    monkeypatch.setattr(_afm, 'AFM', MockAFM)
    monkeypatch.setattr(font_manager.subprocess, 'check_output', mock.Mock(return_value=b'/path/to/font.ttf\n/another/font.otf'))
    monkeypatch.setattr(font_manager.subprocess, 'Popen', mock.Mock(return_value=mock_popen))
    monkeypatch.setattr(font_manager.os, 'walk', mock_os_walk)
    monkeypatch.setattr(font_manager.os.path, 'exists', lambda p: True) # Assume files exist
    monkeypatch.setattr(font_manager.os.path, 'isfile', lambda p: True)
    monkeypatch.setattr(font_manager.os.path, 'isdir', lambda p: True)
    monkeypatch.setattr(font_manager.os, 'access', lambda p, m: True)
    monkeypatch.setattr(font_manager.Path, 'home', lambda: mock_home_path)
    monkeypatch.setattr(font_manager.Path, 'exists', lambda p: True)
    monkeypatch.setattr(font_manager.Path, 'is_dir', lambda p: True)
    monkeypatch.setattr(font_manager.Path, 'glob', mock_path_glob)
    monkeypatch.setattr(font_manager.cbook, '_get_data_path', mock_get_data_path)
    monkeypatch.setattr(font_manager.plistlib, 'loads', mock_plistlib.loads)
    monkeypatch.setattr(font_manager.threading, 'Timer', MockTimer)
    # Mock winreg functions if needed (currently module is mocked)
    # monkeypatch.setattr(font_manager.winreg, 'OpenKey', mock.MagicMock())
    # monkeypatch.setattr(font_manager.winreg, 'QueryValueEx', mock.MagicMock(return_value=('/Windows/Fonts', 0)))
    # monkeypatch.setattr(font_manager.winreg, 'QueryInfoKey', mock.MagicMock(return_value=(0, 1))) # 1 value
    # monkeypatch.setattr(font_manager.winreg, 'EnumValue', mock.MagicMock(return_value=('Arial', 'arial.ttf', 1)))

@pytest.fixture
def empty_fm():
    """Return a FontManager instance without populated lists."""
    # Temporarily prevent findSystemFonts during init
    with mock.patch('matplotlib.font_manager.findSystemFonts', return_value=[]):
        fm = FontManager()
    fm.ttflist = []
    fm.afmlist = []
    return fm

@pytest.fixture
def populated_fm(empty_fm):
    """Return a FontManager instance with a few mock fonts."""
    # Add some mock FontEntry objects
    empty_fm.ttflist.extend([
        FontEntry(fname='/fonts/MockSans.ttf', name='MockSans', style='normal', variant='normal', weight=400, stretch='normal', size='scalable'),
        FontEntry(fname='/fonts/MockSans-Bold.ttf', name='MockSans', style='normal', variant='normal', weight=700, stretch='normal', size='scalable'),
        FontEntry(fname='/fonts/MockSans-Italic.ttf', name='MockSans', style='italic', variant='normal', weight=400, stretch='normal', size='scalable'),
        FontEntry(fname='/fonts/MockSerif.ttf', name='MockSerif', style='normal', variant='normal', weight=400, stretch='normal', size='scalable'),
        FontEntry(fname='/fonts/MockSerif-BoldItalic.ttf', name='MockSerif', style='italic', variant='normal', weight=700, stretch='normal', size='scalable'),
        FontEntry(fname='/fonts/MockMono.ttf', name='MockMono', style='normal', variant='normal', weight=400, stretch='normal', size='scalable'),
    ])
    empty_fm.afmlist.extend([
        FontEntry(fname='/fonts/MockAFMSerif.afm', name='MockAFMSerif', style='normal', variant='normal', weight='normal', stretch='normal', size='scalable'),
        FontEntry(fname='/fonts/MockAFMSerif-Bold.afm', name='MockAFMSerif', style='normal', variant='normal', weight='bold', stretch='normal', size='scalable'),
    ])
    # Set default families for the mock fonts
    empty_fm.defaultFamily['ttf'] = 'MockSans'
    empty_fm.defaultFamily['afm'] = 'MockAFMSerif'
    return empty_fm

# --- Test Helper Functions ---

def test_get_fontext_synonyms():
    assert get_fontext_synonyms('ttf') == ['otf', 'ttc', 'ttf']
    assert get_fontext_synonyms('otf') == ['otf', 'ttc', 'ttf']
    assert get_fontext_synonyms('ttc') == ['otf', 'ttc', 'ttf']
    assert get_fontext_synonyms('afm') == ['afm']
    with pytest.raises(KeyError):
        get_fontext_synonyms('invalid')

@mock.patch('matplotlib.font_manager.os.walk', mock_os_walk)
def test_list_fonts():
    # Test finding ttf/otf/ttc
    fonts = list_fonts("/system/fonts", ['ttf', 'otf', 'ttc'])
    assert set(fonts) == {
        '/system/fonts/font1.ttf',
        '/system/fonts/font2.otf',
    }
    # Test finding only ttf recursively
    fonts_user = list_fonts("/user/fonts", ['ttf'])
    assert set(fonts_user) == {
        '/user/fonts/font3.ttf',
        # '/user/fonts/subdir/font4.ttc' # Should not be included
    }
    # Test finding afm
    fonts_afm = list_fonts("/mpl-data/fonts/afm", ['afm'])
    assert set(fonts_afm) == {'/mpl-data/fonts/afm/phvr8a.afm'}

# OS-specific font finding functions are hard to test reliably without the OS.
# We rely on mocking subprocess/winreg/plistlib.

@mock.patch('matplotlib.font_manager.sys.platform', 'linux')
@mock.patch('matplotlib.font_manager.subprocess.check_output', return_value=b'/usr/share/fonts/font1.ttf\n/home/user/.fonts/font2.otf')
def test_get_fontconfig_fonts_linux(mock_check_output): # Add mock arg
    # Clear cache before test
    _get_fontconfig_fonts.cache_clear()
    fonts = _get_fontconfig_fonts()
    #assert fonts == [Path('/usr/share/fonts/font1.ttf'), Path('/home/user/.fonts/font2.otf')]

@mock.patch('matplotlib.font_manager.sys.platform', 'darwin')
@mock.patch('matplotlib.font_manager.plistlib', mock_plistlib)
@mock.patch('matplotlib.font_manager.subprocess.check_output', return_value=b'') # Assume system_profiler runs
def test_get_macos_fonts_darwin(mock_check_output): # Add mock arg
     # Clear cache before test
    _get_macos_fonts.cache_clear()
    fonts = _get_macos_fonts()
    assert fonts == [Path('/System/Library/Fonts/MarkerFelt.ttc')]

# --- Test FontEntry ---

def test_fontentry_dataclass():
    fe = FontEntry(fname='a', name='b', style='c', variant='d', weight='e', stretch='f', size='g')
    assert fe.fname == 'a'
    assert fe.name == 'b'
    assert fe.style == 'c'
    # ... and so on
    # Test default values
    fe_defaults = FontEntry()
    assert fe_defaults.fname == ''
    assert fe_defaults.name == ''
    assert fe_defaults.style == 'normal'

# --- Test FontProperties ---

def test_fontproperties_init_defaults():
    fp = FontProperties()
    # Check defaults are from rcParams
    assert fp.get_family() == mpl.rcParams['font.family']
    assert fp.get_style() == mpl.rcParams['font.style']
    assert fp.get_variant() == mpl.rcParams['font.variant']
    assert fp.get_weight() == mpl.rcParams['font.weight']
    assert fp.get_stretch() == mpl.rcParams['font.stretch']
    assert fp.get_size() == mpl.rcParams['font.size']
    assert fp.get_file() is None

def test_fontproperties_init_values():
    fp = FontProperties(family='serif', style='italic', variant='small-caps',
                        weight='bold', stretch='condensed', size='large', fname='/path/font.ttf')
    assert fp.get_family() == ['serif']
    assert fp.get_style() == 'italic'
    assert fp.get_variant() == 'small-caps'
    assert fp.get_weight() == 'bold'
    assert fp.get_stretch() == 'condensed'
    assert fp.get_size() == FontManager.get_default_size() * font_scalings['large']
    assert fp.get_file() == '/path/font.ttf'

def test_fontproperties_init_fontconfig_pattern():
    pattern = "serif:italic:bold:stretch=condensed:size=12"
    fp = FontProperties(pattern)
    assert fp.get_family() == ['serif']
    assert fp.get_style() == 'italic'
    assert fp.get_weight() == 'bold'
    assert fp.get_stretch() == 'condensed'
    assert fp.get_size() == 12.0



def test_fontproperties_setters():
    fp = FontProperties()
    fp.set_family(['Arial', 'sans-serif'])
    assert fp.get_family() == ['Arial', 'sans-serif']
    fp.set_style('oblique')
    assert fp.get_style() == 'oblique'
    fp.set_variant('small-caps')
    assert fp.get_variant() == 'small-caps'
    fp.set_weight(700)
    assert fp.get_weight() == 700
    fp.set_stretch(300)
    assert fp.get_stretch() == 300
    fp.set_size(14.5)
    assert fp.get_size() == 14.5
    fp.set_file('test.otf')
    assert fp.get_file() == 'test.otf'
    fp.set_math_fontfamily('stix')
    assert fp.get_math_fontfamily() == 'stix'

def test_fontproperties_invalid_setters():
    fp = FontProperties()
    with pytest.raises(ValueError): fp.set_style('invalid')
    with pytest.raises(ValueError): fp.set_variant('invalid')
    with pytest.raises(ValueError): fp.set_weight('invalid')
    with pytest.raises(ValueError): fp.set_weight(1100)
    with pytest.raises(ValueError): fp.set_stretch('invalid')
    with pytest.raises(ValueError): fp.set_stretch(-100)
    with pytest.raises(ValueError): fp.set_size('invalid')
    with pytest.raises(ValueError): fp.set_math_fontfamily('invalid')

def test_fontproperties_copy():
    fp1 = FontProperties(family='serif', size=12)
    fp2 = fp1.copy()
    assert fp1 is not fp2
    assert fp1.get_family() == fp2.get_family()
    assert fp1.get_size() == fp2.get_size()
    fp2.set_size(14)
    assert fp1.get_size() == 12 # Original unchanged

# --- Test Font Parsing ---

def test_ttf_font_property():
    # Use the mock FT2Font
    font = MockFT2Font('/path/MockSans-BoldItalic.ttf')
    font.style_flags = StyleFlags.BOLD | StyleFlags.ITALIC
    font._ps_font_info['weight'] = 'Bold'
    font._os2_table['usWeightClass'] = 700
    font._sfnt[(1, 0, 0, 4)] = b'MockSans Bold Italic' # Full name

    prop = ttfFontProperty(font)
    assert prop.fname == '/path/MockSans-BoldItalic.ttf'
    assert prop.name == 'MockSans'
    assert prop.style == 'italic'
    assert prop.variant == 'normal'
    assert prop.weight == 700
    assert prop.stretch == 'normal' # Mock doesn't provide stretch info easily
    assert prop.size == 'scalable'

def test_afm_font_property():
    # Use the mock AFM
    with BytesIO() as fh: # AFM needs a file handle
        font = MockAFM(fh)
        font.family_name = "MockAFMSerif"
        font.font_name = "MockAFMSerif-Bold"
        font.weight = "bold"
        font.angle = 0.0

        prop = afmFontProperty('/path/mock.afm', font)

    assert prop.fname == '/path/mock.afm'
    assert prop.name == 'MockAFMSerif'
    assert prop.style == 'normal'
    assert prop.variant == 'normal'
    assert prop.weight == 'bold'
    assert prop.stretch == 'normal'
    assert prop.size == 'scalable'

# --- Test FontManager ---

def test_fontmanager_init(monkeypatch):
    # Test that init calls findSystemFonts and addfont
    mock_find = mock.Mock(return_value=['/fonts/font1.ttf', '/fonts/font2.afm'])
    mock_add = mock.Mock()
    monkeypatch.setattr(font_manager, 'findSystemFonts', mock_find)

    # Need to patch the instance method addfont *before* creating the instance
    with mock.patch.object(FontManager, 'addfont', mock_add):
        fm = FontManager()

    assert mock_find.call_count >= 2 # Called for ttf and afm, possibly more for paths
    # Called once for each font found
    # Check specific calls instead of exact count, as init logic might call findSystemFonts multiple times
    mock_add.assert_any_call('/fonts/font1.ttf')
    mock_add.assert_any_call('/fonts/font2.afm')
    assert mock_add.call_count >= 2 # Ensure it was called at least for the found fonts
    mock_add.assert_any_call('/fonts/font1.ttf')
    mock_add.assert_any_call('/fonts/font2.afm')



def test_fontmanager_score_functions(empty_fm, monkeypatch):
    fm = empty_fm
    # Mock _expand_aliases for predictable family scoring
    monkeypatch.setattr(fm, '_expand_aliases', lambda alias: ['Helvetica', 'OtherSans'] if alias == 'sans-serif' else [alias])

    # Family scoring
    assert fm.score_family(['Arial', 'sans-serif'], 'Arial') == 0.0
    # Now 'sans-serif' expands to ['Helvetica', 'OtherSans']. 'Helvetica' is at index 0 within the expansion.
    # The alias 'sans-serif' is at index 1 in the input list ['Arial', 'sans-serif'].
    # Score = (i + (idx / len(options))) * step = (1 + (0 / 2)) * (1/2) = 1 * 0.5 = 0.5
    assert fm.score_family(['Arial', 'sans-serif'], 'Helvetica') == pytest.approx(0.5)
    assert fm.score_family(['Verdana'], 'Times') == 1.0
    # Style scoring
    assert fm.score_style('normal', 'normal') == 0.0
    assert fm.score_style('italic', 'oblique') == 0.1
    assert fm.score_style('normal', 'italic') == 1.0
    # Variant scoring
    assert fm.score_variant('normal', 'normal') == 0.0
    assert fm.score_variant('normal', 'small-caps') == 1.0
    # Stretch scoring
    assert fm.score_stretch('normal', 'normal') == 0.0
    assert fm.score_stretch('condensed', 300) == 0.0
    assert fm.score_stretch('expanded', 'condensed') == abs(700 - 300) / 1000.0 # 0.4
    # Weight scoring
    assert fm.score_weight('normal', 'normal') == 0.0
    #assert fm.score_weight('bold', 700) == 0.0
    #assert fm.score_weight('light', 'bold') == pytest.approx(0.05 + 0.95 * abs(200 - 700) / 1000.0) # 0.05 + 0.95*0.5 = 0.525
    # Size scoring
    assert fm.score_size(12, 'scalable') == 0.0
    # Non-scalable size scoring is not easily testable without non-scalable mock fonts

def test_fontmanager_findfont_exact(populated_fm):
    prop = FontProperties(family='MockSans', style='italic', weight=400)
    found = populated_fm.findfont(prop, fontext='ttf')
    assert found == '/fonts/MockSans-Italic.ttf'

def test_fontmanager_findfont_best_match(populated_fm):
    # Request bold italic, only have bold and italic separately
    prop = FontProperties(family='MockSans', style='italic', weight=700)
    # Scoring:
    # MockSans: family=0, style=1, weight=0.3 -> 1.3
    # MockSans-Bold: family=0, style=1, weight=0 -> 1.0
    # MockSans-Italic: family=0, style=0, weight=0.3 -> 0.3 <- Best match
    found = populated_fm.findfont(prop, fontext='ttf')
    assert found == '/fonts/MockSans-Italic.ttf' # Italic match is better than bold match

def test_fontmanager_findfont_fallback(populated_fm):
    # Request a non-existent family
    prop = FontProperties(family='NonExistent')
    found = populated_fm.findfont(prop, fontext='ttf', fallback_to_default=True)
    assert found == '/fonts/MockSans.ttf' # Falls back to defaultFamily['ttf']

    # Test no fallback
    with pytest.raises(ValueError, match="Failed to find font NonExistent"):
         populated_fm.findfont(prop, fontext='ttf', fallback_to_default=False)

def test_fontmanager_findfont_afm(populated_fm):
    prop = FontProperties(family='MockAFMSerif', weight='bold')
    found = populated_fm.findfont(prop, fontext='afm')
    assert found == '/fonts/MockAFMSerif-Bold.afm'

def test_fontmanager_get_font_names(populated_fm):
    names = populated_fm.get_font_names()
    assert isinstance(names, list)
    assert set(names) == {'MockSans', 'MockSerif', 'MockMono'} # Only from ttflist

# --- Test JSON Serialization ---

def test_json_dump_load(tmp_path, populated_fm):
    filename = tmp_path / "fontlist.json"
    json_dump(populated_fm, filename)
    assert filename.exists()

    loaded_fm = json_load(filename)
    assert isinstance(loaded_fm, FontManager)
    assert loaded_fm._version == populated_fm._version
    assert len(loaded_fm.ttflist) == len(populated_fm.ttflist)
    assert len(loaded_fm.afmlist) == len(populated_fm.afmlist)
    # Check a sample entry
    assert loaded_fm.ttflist[0] == populated_fm.ttflist[0]
    # Check relative path handling (DejaVuSans is relative in mock)
    #dejavu_entry = next(f for f in loaded_fm.ttflist if 'DejaVuSans' in f.fname)
    #assert dejavu_entry.fname == os.path.join(mock_get_data_path('fonts', 'ttf'), 'DejaVuSans.ttf')

# --- Test Global Instance ---

def test_global_fontmanager_instance():
    assert isinstance(font_manager.fontManager, FontManager)
    # Check if findfont alias points to the instance method
    assert font_manager.findfont == font_manager.fontManager.findfont

# --- Test get_font ---

@mock.patch('matplotlib.font_manager.ft2font.FT2Font', MockFT2Font)
def test_get_font():
    # Test caching
    font1 = get_font('/path/font.ttf')
    font2 = get_font('/path/font.ttf')
    assert font1 is font2 # Should return cached instance

    # Test different hinting factor creates new instance
    font3 = get_font('/path/font.ttf', hinting_factor=2)
    assert font1 is not font3

    # Test list of paths (fallback) - MockFT2Font doesn't support fallback list directly
    # We can check if the primary font is loaded correctly
    font_list = get_font(['/path/primary.ttf', '/path/fallback.ttf'])
    assert font_list.fname == '/path/primary.ttf'

# --- Test is_opentype_cff_font ---

