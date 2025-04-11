# generated_tests/test_dviread.py
import pytest
import numpy as np
from unittest.mock import MagicMock, patch, mock_open, call, ANY
import io
import struct
import os
from pathlib import Path
import dataclasses

# Mock external dependencies early if possible
# Mocking find_tex_file and related file parsing is crucial

# Mock the cbook module used by dviread
mock_cbook = MagicMock()
mock_cbook._ExceptionInfo = MagicMock()
mock_cbook._get_data_path = MagicMock(return_value='/mock/data/path') # For _LuatexKpsewhich

# Mock the _api module
mock_api = MagicMock()

# Mock logging
mock_logging = MagicMock()
mock_logging.getLogger.return_value = MagicMock()

# Apply mocks using patch if dviread is imported later,
# or ensure mocks are in sys.modules before importing dviread.
# For simplicity, we'll assume patching works during test execution.

# --- Mock File System and External Processes ---

# Mock find_tex_file to return predictable paths or raise errors
MOCK_FILES = {
    "test.tfm": b"mock tfm content",
    "test.vf": b"mock vf content",
    "pdftex.map": b"ptmbo8r Times-Bold <8r.enc <texfonts.pfb\n", # Example line
    "8r.enc": b"/Encoding [/foo /bar] def", # Example encoding
    "texfonts.pfb": b"mock font file",
    "missing.tfm": FileNotFoundError("File not found"),
    "missing.vf": FileNotFoundError("File not found"),
    "missing.map": FileNotFoundError("File not found"),
    "missing.enc": FileNotFoundError("File not found"),
    "checksum_mismatch.tfm": b"checksum mismatch tfm",
    "nonstandard.dvi": b"nonstandard dvi",
    "unknown_format.dvi": b"unknown format dvi",
    "nonstandard_mag.dvi": b"nonstandard mag dvi",
    "malformed.dvi": b"malformed dvi",
}

def mock_find_tex_file(filename):
    filename_str = os.fsdecode(filename)
    if filename_str in MOCK_FILES:
        if isinstance(MOCK_FILES[filename_str], Exception):
            raise MOCK_FILES[filename_str]
        # Return a mock path object
        mock_path = MagicMock(spec=Path)
        mock_path.read_text.return_value = MOCK_FILES[filename_str].decode('ascii', errors='ignore')
        mock_path.__str__.return_value = filename_str
        mock_path.__fspath__.return_value = filename_str # For os.fspath compatibility
        return mock_path
    raise FileNotFoundError(f"Mock file not found: {filename_str}")

# Mock Tfm, Vf, PsfontsMap, _parse_enc to avoid actual file parsing in Dvi tests
# We will test these classes separately later.
class MockTfm:
   
    def get_metrics(self, char):
        return self._metrics.get(char)
    def _width_of(self, char): # Helper for DviFont mock
        m = self.get_metrics(char)
        return (m.tex_width if m else 0)
    def _height_depth_of(self, char): # Helper for DviFont mock
        m = self.get_metrics(char)
        return [m.tex_height, m.tex_depth] if m else [0, 0]

class MockVf:
    def __init__(self, filename="mock.vf"):
        self.filename = filename
        # Mock structure for a character, e.g., char code 65 ('A')
        mock_page = MagicMock()
        mock_page.text = [] # No nested text in this simple mock
        mock_page.boxes = [] # No boxes
        mock_page.width = 1000 << 12 # Example width
        self._chars = {65: mock_page}
    def __getitem__(self, code):
        return self._chars[code]

class MockPsfont:
    def __init__(self, texname=b'ptmbo8r', psname=b'Times-Bold', effects=None, encoding='8r.enc', filename='texfonts.pfb'):
        self.texname = texname
        self.psname = psname
        self.effects = effects or {}
        self.encoding = encoding
        self.filename = filename

class MockPsfontsMap:
    def __init__(self, filename="pdftex.map"):
        self.filename = filename
        self._map = {
            b'ptmbo8r': MockPsfont(),
            b'cmr10': MockPsfont(texname=b'cmr10', psname=b'CMR10', encoding=None, filename='cmr10.pfb'),
            b'cmsy10': MockPsfont(texname=b'cmsy10', psname=b'CMSY10', encoding=None, filename='cmsy10.pfb'),
            b'missingfont': FileNotFoundError("Font not in map"),
        }
    def __getitem__(self, texname):
        if texname in self._map:
            if isinstance(self._map[texname], Exception):
                raise self._map[texname]
            return self._map[texname]
        raise KeyError(f"Font {texname} not found in mock map")

def mock_parse_enc(path):
    if os.fsdecode(path) == '8r.enc':
        # Return a mock mapping, e.g., index 65 -> 'A'
        enc_map = {i: f'glyph{i}' for i in range(256)}
        enc_map[65] = 'A'
        enc_map[66] = 'B'
        return enc_map
    raise FileNotFoundError(f"Mock encoding file not found: {path}")

# --- Patching ---
# Patch file system access and external calls within the tests where needed.
# Patching dviread's internal imports requires careful handling.
# It's often easier to patch the functions *used by* dviread.

@patch('matplotlib.dviread.find_tex_file', mock_find_tex_file)
@patch('matplotlib.dviread.Tfm', MockTfm)
@patch('matplotlib.dviread.Vf', MockVf)
@patch('matplotlib.dviread.PsfontsMap', MockPsfontsMap)
@patch('matplotlib.dviread._parse_enc', mock_parse_enc)
@patch('matplotlib.dviread.cbook', mock_cbook)
@patch('matplotlib.dviread._api', mock_api)
@patch('matplotlib.dviread.logging', mock_logging)
def import_dviread():
    """Helper to import dviread only after mocks are set up."""
    from matplotlib import dviread
    # Reload to ensure mocks are picked up if already imported
    import importlib
    importlib.reload(dviread)
    return dviread

# --- Test Classes ---

class TestDviFont:
    """Tests for the DviFont class."""
    @pytest.fixture(autouse=True)
    def setup(self):
        self.dviread = import_dviread()
        self.mock_tfm = MockTfm()
        self.mock_vf = None # Test without VF first
        self.scale = 10 * 2**16 # Example scale (10pt font)
        self.texname = b'cmr10'
        self.font = self.dviread.DviFont(scale=self.scale, tfm=self.mock_tfm,
                                         texname=self.texname, vf=self.mock_vf)

    def test_init(self):
        assert self.font._scale == self.scale
        assert self.font._tfm is self.mock_tfm
        assert self.font.texname == self.texname
        assert self.font._vf is self.mock_vf
        # TeX point = 1/72.27 inch, Adobe point = 1/72 inch
        # size = scale * (design_size / 2**20) * (TeX point / Adobe point) ? No.
        # DviFont size is scale * (points/sp) = scale * (72 / (72.27 * 2**16))
        expected_size = self.scale * (72.0 / (72.27 * 2**16))
        assert np.isclose(self.font.size, expected_size)

    def test_width_of(self):
        # Character 'A' (65) has width 1000 << 12 in mock TFM
        expected_width = self.dviread._mul1220(1000 << 12, self.scale)
        assert self.font._width_of(65) == expected_width
        assert self.font._width_of(99) == 0 # Char not in mock TFM

    def test_height_depth_of(self):
        # Character 'A' (65) has height 700<<12, depth 200<<12
        expected_h = self.dviread._mul1220(700 << 12, self.scale)
        expected_d = self.dviread._mul1220(200 << 12, self.scale)
        h, d = self.font._height_depth_of(65)
        assert h == expected_h
        assert d == expected_d
        assert self.font._height_depth_of(99) == [0, 0]

    def test_eq_ne(self):
        font1 = self.dviread.DviFont(self.scale, self.mock_tfm, self.texname, None)
        font2 = self.dviread.DviFont(self.scale, self.mock_tfm, self.texname, None)
        font_diff_scale = self.dviread.DviFont(self.scale + 1, self.mock_tfm, self.texname, None)
        font_diff_name = self.dviread.DviFont(self.scale, self.mock_tfm, b'cmr12', None)

        assert font1 == font2
        assert font1 != font_diff_scale
        assert font1 != font_diff_name
        assert font1 != "not a font"

    def test_repr(self):
        assert repr(self.font) == f"<{self.dviread.DviFont.__name__}: {self.texname}>"


class TestText:
    """Tests for the Text namedtuple and its properties."""
    @pytest.fixture(autouse=True)
    def setup(self):
        self.dviread = import_dviread()
        self.mock_font = self.dviread.DviFont(scale=10*2**16, tfm=MockTfm(), texname=b'ptmbo8r', vf=None)
        self.text = self.dviread.Text(x=100, y=200, font=self.mock_font, glyph=65, width=50) # glyph 'A'

    def test_attributes(self):
        assert self.text.x == 100
        assert self.text.y == 200
        assert self.text.font is self.mock_font
        assert self.text.glyph == 65
        assert self.text.width == 50

    def test_font_path(self):
        # MockPsfontsMap maps ptmbo8r to texfonts.pfb
        # mock_find_tex_file returns a mock Path object
        expected_path = mock_find_tex_file('texfonts.pfb')
        assert self.text.font_path == expected_path

    def test_font_size(self):
        assert self.text.font_size == self.mock_font.size

    def test_font_effects(self):
        # MockPsfontsMap has no effects for ptmbo8r by default
        assert self.text.font_effects == {}

    def test_glyph_name_or_index_with_encoding(self):
        # ptmbo8r uses 8r.enc in mock map
        # mock_parse_enc maps 65 to 'A'
        assert self.text.glyph_name_or_index == 'A'

    def test_glyph_name_or_index_without_encoding(self):
        # Use cmr10 which has no encoding in mock map
        mock_font_noenc = self.dviread.DviFont(scale=10*2**16, tfm=MockTfm(), texname=b'cmr10', vf=None)
        text_noenc = self.dviread.Text(x=0, y=0, font=mock_font_noenc, glyph=97, width=0) # glyph 97 ('a')
        assert text_noenc.glyph_name_or_index == 97 # Should return the original glyph index


# --- DVI Class Tests ---
# Need to mock file reading more carefully here

@patch('matplotlib.dviread.find_tex_file', mock_find_tex_file)
@patch('matplotlib.dviread.Tfm', MockTfm)
@patch('matplotlib.dviread.Vf', MockVf)
@patch('matplotlib.dviread.PsfontsMap', MockPsfontsMap)
@patch('matplotlib.dviread._parse_enc', mock_parse_enc)
@patch('matplotlib.dviread.cbook', mock_cbook)
@patch('matplotlib.dviread._api', mock_api)
@patch('matplotlib.dviread.logging', mock_logging)
class TestDvi:
    """Tests for the Dvi class."""

    @pytest.fixture(autouse=True)
    def setup_dviread(self):
        """Ensure dviread module is imported with mocks for this test class."""
        self.dviread = import_dviread()

    def _mock_dvi_file(self, byte_sequence):
        """Creates a mock file object for DVI reading."""
        return io.BytesIO(byte_sequence)

    def test_init(self):
        filename = "test.dvi"
        dpi = 72
        # Mock open to prevent actual file access
        with patch('builtins.open', mock_open()) as mocked_file:
            dvi = self.dviread.Dvi(filename, dpi)
            mocked_file.assert_called_once_with(filename, 'rb')
            assert dvi.dpi == dpi
            assert dvi.fonts == {}
            assert dvi.state == self.dviread._dvistate.pre
            assert not dvi.file.closed
            dvi.close()
            assert dvi.file.closed

    def test_context_manager(self):
        filename = "test.dvi"
        dpi = 72
        with patch('builtins.open', mock_open()) as mocked_file:
            with self.dviread.Dvi(filename, dpi) as dvi:
                assert not dvi.file.closed
            assert dvi.file.closed # Should be closed on exit

    def test_read_arg(self):
        # Test reading different integer types
        # u1: 0xAB
        # s4: 0xFF FF FF FE = -2
        # u4: 0x00 00 01 00 = 256
        data = b'\xAB\xFF\xFF\xFF\xFE\x00\x00\x01\x00'
        mock_file = self._mock_dvi_file(data)
        dvi = self.dviread.Dvi("dummy.dvi", 72)
        dvi.file = mock_file # Replace file object

        assert dvi._read_arg(1, signed=False) == 0xAB
        assert dvi._read_arg(4, signed=True) == -2
        assert dvi._read_arg(4, signed=False) == 256

    def test_preamble(self):
        # PRE: i=2, num=25400000, den=7227*2**16, mag=1000, k=1, comment='c'
        # Opcode 247
        i = 2
        num = 25400000
        den = 7227 * 2**16
        mag = 1000
        k = 1
        comment = b'c'
        data = struct.pack('!B I I I B', i, num, den, mag, k) + comment
        opcode = struct.pack('!B', 247)
        mock_file = self._mock_dvi_file(opcode + data)
        dvi = self.dviread.Dvi("dummy.dvi", 72)
        dvi.file = mock_file

        dvi._read() # Should process preamble and move to outer state
        assert dvi.state == self.dviread._dvistate.outer

    def test_preamble_errors(self):
        num = 25400000
        den = 7227 * 2**16
        mag = 1000
        k = 0
        opcode = struct.pack('!B', 247)

        # Unknown format i != 2
        data_i = struct.pack('!B I I I B', 3, num, den, mag, k)
        with pytest.raises(ValueError, match="Unknown dvi format 3"):
            dvi = self.dviread.Dvi("dummy.dvi", 72)
            dvi.file = self._mock_dvi_file(opcode + data_i)
            dvi._read()

        # Nonstandard units
        data_num = struct.pack('!B I I I B', 2, num + 1, den, mag, k)
        with pytest.raises(ValueError, match="Nonstandard units"):
            dvi = self.dviread.Dvi("dummy.dvi", 72)
            dvi.file = self._mock_dvi_file(opcode + data_num)
            dvi._read()

        # Nonstandard magnification
        data_mag = struct.pack('!B I I I B', 2, num, den, mag + 1, k)
        with pytest.raises(ValueError, match="Nonstandard magnification"):
            dvi = self.dviread.Dvi("dummy.dvi", 72)
            dvi.file = self._mock_dvi_file(opcode + data_mag)
            dvi._read()

    def test_postamble(self):
        # POST: Opcode 248
        opcode = struct.pack('!B', 248)
        dvi = self.dviread.Dvi("dummy.dvi", 72)
        dvi.file = self._mock_dvi_file(opcode)
        dvi.state = self.dviread._dvistate.outer # Must be in outer state

        assert not dvi._read() # _read returns False at end of file
        assert dvi.state == self.dviread._dvistate.post_post
        assert dvi.file.closed

    def test_fnt_def(self):
        # FNT_DEF1: k=1, c=12345, s=10*2**16, d=10*2**16, a=3, l=5, n='dir/cmr10'
        # Opcode 243
        k = 1
        c = 12345 # Checksum
        s = 10 * 2**16 # Scale
        d = 10 * 2**16 # Design size (ignored by DviFont)
        a = 3 # dir length
        l = 5 # name length
        n = b'dir/cmr10'
        opcode = struct.pack('!B', 243)
        data = struct.pack('!B I I I B B', k, c, s, d, a, l) + n
        dvi = self.dviread.Dvi("dummy.dvi", 72)
        dvi.file = self._mock_dvi_file(opcode + data)
        dvi.state = self.dviread._dvistate.outer # Can happen in outer state

        dvi._read() # Process the command

        assert k in dvi.fonts
        font = dvi.fonts[k]
        assert isinstance(font, self.dviread.DviFont)
        assert font.texname == n
        assert font._scale == s
        assert isinstance(font._tfm, MockTfm) # Check mock TFM was used
        assert font._vf is None # No VF file mocked for cmr10

    def test_fnt_def_missing_font(self):
        # FNT_DEF1 for a font not found by mock_find_tex_file
        k = 2
        c, s, d, a, l = 0, 1, 1, 0, 11 # a=0, l=11
        n = b'missingfont'
        opcode = struct.pack('!B', 243)
        data = struct.pack('!B I I I B B', k, c, s, d, a, l) + n
        dvi = self.dviread.Dvi("dummy.dvi", 72)
        dvi.file = self._mock_dvi_file(opcode + data)
        dvi.state = self.dviread._dvistate.outer

        dvi._read()

        assert k in dvi.fonts
        # Should store the exception info
        assert isinstance(dvi.fonts[k], mock_cbook._ExceptionInfo)

    def test_bop_eop_simple_page(self):
        # BOP: c0-c9=0, p=1 (Opcode 139)
        # EOP: (Opcode 140)
        bop_data = struct.pack('!B' + 'i'*10 + 'i', 139, *([0]*10), 1)
        eop_data = struct.pack('!B', 140)
        dvi = self.dviread.Dvi("dummy.dvi", 72)
        dvi.file = self._mock_dvi_file(bop_data + eop_data)
        dvi.state = self.dviread._dvistate.outer

        assert dvi._read() # Should read one page
        assert dvi.state == self.dviread._dvistate.outer
        # Check page properties were initialized and cleared
        assert hasattr(dvi, 'text') # Should exist after BOP
        assert hasattr(dvi, 'boxes')
        # After EOP, these should be deleted by _eop
        with pytest.raises(AttributeError):
            dvi.h
        with pytest.raises(AttributeError):
            dvi.stack

    def test_set_char(self):
        # Setup: BOP, FNT_DEF 1 (cmr10), FNT_NUM 1, SET_CHAR 'A' (65), EOP
        bop_data = struct.pack('!B' + 'i'*10 + 'i', 139, *([0]*10), 1)
        # FNT_DEF1: k=1, c=12345, s=10*2**16, d=10*2**16, a=0, l=5, n='cmr10'
        fnt_def_data = struct.pack('!B B I I I B B', 243, 1, 12345, 10*2**16, 10*2**16, 0, 5) + b'cmr10'
        # FNT_NUM1: k=1 (Opcode 235)
        fnt_num_data = struct.pack('!B B', 235, 1)
        # SET_CHAR_1: char=65 ('A') (Opcode 128)
        set_char_data = struct.pack('!B B', 128, 65)
        eop_data = struct.pack('!B', 140)

        dvi = self.dviread.Dvi("dummy.dvi", 72)
        # Need outer state for FNT_DEF, then inpage for FNT_NUM, SET_CHAR
        dvi.file = self._mock_dvi_file(fnt_def_data + bop_data + fnt_num_data + set_char_data + eop_data)
        dvi.state = self.dviread._dvistate.outer

        # Process FNT_DEF
        dvi._read()
        assert 1 in dvi.fonts
        assert dvi.state == self.dviread._dvistate.outer

        # Process page (BOP, FNT_NUM, SET_CHAR, EOP)
        assert dvi._read() # Reads the page
        assert dvi.state == self.dviread._dvistate.outer

        # Check output of the page
        page = dvi._output()
        assert len(page.text) == 1
        text_item = page.text[0]
        assert isinstance(text_item, self.dviread.Text)
        assert text_item.glyph == 65
        assert text_item.font == dvi.fonts[1]
        # Check position and width (depends on DPI conversion)
        # Initial h=0, v=0. Width of 'A' from mock TFM scaled.
        width_A_dvi = dvi.fonts[1]._width_of(65)
        # Output converts coords. x=0, y=maxy-v-descent. width=width*d
        # For a single char, maxy=v+e, maxy_pure=v. descent=(maxy-maxy_pure)*d
        # height=maxy_pure-miny = v - (v-h) = h.
        # width=maxx-minx = (h+w)-h = w.
        # x_out = (x-minx)*d = (h-h)*d = 0
        # y_out = (maxy-y)*d - descent = (v+e-v)*d - (e)*d = 0
        d = dvi.dpi / (72.27 * 2**16)
        assert np.isclose(text_item.x, 0)
        assert np.isclose(text_item.y, 0)
        assert np.isclose(text_item.width, width_A_dvi * d)

    def test_output_scaling(self):
        # Test coordinate scaling in _output
        dvi = self.dviread.Dvi("dummy.dvi", dpi=72.27 * 2) # Makes d = 2 / 2**16
        # Create a mock font instance directly for this test
        mock_font_instance = MagicMock(spec=self.dviread.DviFont)
        mock_font_instance._height_depth_of = MagicMock(return_value=[0.7*2**16, 0.1*2**16]) # h, e

        dvi.text = [self.dviread.Text(x=1*2**16, y=2*2**16, font=mock_font_instance, glyph=65, width=0.5*2**16)]
        dvi.boxes = [self.dviread.Box(x=3*2**16, y=4*2**16, height=0.2*2**16, width=0.8*2**16)]


        page = dvi._output()

        # Calculations:
        # minx = 1*2**16
        # miny = y-h = 2*2**16 - 0.7*2**16 = 1.3*2**16 (from text)
        # maxx = x+w = 3*2**16 + 0.8*2**16 = 3.8*2**16 (from box)
        # maxy = y+e = 2*2**16 + 0.1*2**16 = 2.1*2**16 (from text)
        # maxy_pure = max(y_text, y_box) = max(2, 4)*2**16 = 4*2**16
        # d = 2 / 2**16
        # descent = (maxy - maxy_pure) * d = (2.1 - 4) * 2**16 * (2 / 2**16) = -1.9 * 2 = -3.8
        # page.width = (maxx - minx) * d = (3.8 - 1) * 2**16 * d = 2.8 * 2 = 5.6
        # page.height = (maxy_pure - miny) * d = (4 - 1.3) * 2**16 * d = 2.7 * 2 = 5.4
        # page.descent = descent = -3.8

        assert np.isclose(page.width, 5.6)
        assert np.isclose(page.height, 5.4)
        assert np.isclose(page.descent, -3.8) # Descent can be negative if maxy < maxy_pure

        # Text coords:
        # tx = (x - minx) * d = (1 - 1) * 2**16 * d = 0
        # ty = (maxy - y) * d - descent = (4 - 2) * 2**16 * d - (-3.8) = 2 * 2 + 3.8 = 7.8
        # tw = width * d = 0.5 * 2**16 * d = 0.5 * 2 = 1.0
        assert np.isclose(page.text[0].x, 0)
        assert np.isclose(page.text[0].y, 7.8)
        assert np.isclose(page.text[0].width, 1.0)

        # Box coords:
        # bx = (x - minx) * d = (3 - 1) * 2**16 * d = 2 * 2 = 4.0
        # by = (maxy - y) * d - descent = (4 - 4) * 2**16 * d - (-3.8) = 0 + 3.8 = 3.8
        # bh = height * d = 0.2 * 2**16 * d = 0.2 * 2 = 0.4
        # bw = width * d = 0.8 * 2**16 * d = 0.8 * 2 = 1.6
        assert np.isclose(page.boxes[0].x, 4.0)
        assert np.isclose(page.boxes[0].y, 3.8)
        assert np.isclose(page.boxes[0].height, 0.4)
        assert np.isclose(page.boxes[0].width, 1.6)

# TODO: Add tests for Vf, Tfm, PsfontsMap parsing with mock file content
# TODO: Add tests for more DVI opcodes (push/pop, movement, rules)
# TODO: Add tests for find_tex_file mocking subprocess/luatex