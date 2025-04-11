import pytest
import numpy as np
import datetime
from dateutil.tz import gettz, tzutc
from unittest.mock import MagicMock, patch

import matplotlib.dates as mdates
import matplotlib.units as munits
import matplotlib.ticker as mticker
import matplotlib.pyplot as plt
from matplotlib.testing.decorators import check_figures_equal

# --- Constants and Fixtures ---

# Use a fixed known epoch for reliable testing across environments
# Default is '1970-01-01T00:00:00'
DEFAULT_EPOCH_ORD = 719163.0 # mdates.date2num(np.datetime64('1970-01-01'))

# Sample dates
DT_UTC = datetime.datetime(2020, 1, 15, 12, 30, 15, 123456, tzinfo=tzutc())
DT_NY = datetime.datetime(2020, 1, 15, 7, 30, 15, 123456, tzinfo=gettz('America/New_York')) # UTC-5
DT_NAIVE = datetime.datetime(2020, 1, 15, 12, 30, 15, 123456)
DATE_ONLY = datetime.date(2020, 1, 15)
NP_DT64_US = np.datetime64('2020-01-15T12:30:15.123456') # Assumed UTC by date2num if naive
NP_DT64_D = np.datetime64('2020-01-15')

# Expected ordinal for DT_UTC / NP_DT64_US relative to 1970-01-01 UTC epoch
EXPECTED_ORDINAL_UTC = DEFAULT_EPOCH_ORD + (DT_UTC - datetime.datetime(1970, 1, 1, tzinfo=tzutc())).total_seconds() / (24*3600)
EXPECTED_ORDINAL_DATE = DEFAULT_EPOCH_ORD + (DATE_ONLY - datetime.date(1970, 1, 1)).days

@pytest.fixture
def reset_epoch():
    """Fixture to reset epoch before/after test if needed."""
    original_epoch = mdates.get_epoch()
    mdates._reset_epoch_test_example() # Use the test helper
    yield
    mdates._reset_epoch_test_example()
    mdates.set_epoch(original_epoch) # Restore original

@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)

# --- Test Conversion Functions ---

def test_date2num_datetime_utc():
    """Test date2num with timezone-aware datetime (UTC)."""
    num = mdates.date2num(DT_UTC)
    assert isinstance(num, float)
    assert np.isclose(num, EXPECTED_ORDINAL_UTC)

def test_date2num_datetime_ny():
    """Test date2num with timezone-aware datetime (New York)."""
    # date2num converts aware datetimes to UTC before getting ordinal
    num = mdates.date2num(DT_NY)
    assert isinstance(num, float)
    assert np.isclose(num, EXPECTED_ORDINAL_UTC) # Should match UTC equivalent

def test_date2num_datetime_naive(monkeypatch):
    """Test date2num with naive datetime (uses rcParams['timezone'])."""
    # Assume rcParams['timezone'] is UTC for this test
    monkeypatch.setitem(plt.rcParams, 'timezone', 'UTC')
    num = mdates.date2num(DT_NAIVE)
    assert isinstance(num, float)
    # Naive datetime is treated as being in the default timezone (UTC here)
    assert np.isclose(num, EXPECTED_ORDINAL_UTC)

    # Test with a different default timezone
    monkeypatch.setitem(plt.rcParams, 'timezone', 'America/New_York')
    num_ny = mdates.date2num(DT_NAIVE)
    # Should be interpreted as NY time, so ordinal will match UTC equivalent
    assert np.isclose(num_ny, EXPECTED_ORDINAL_UTC + 5/24) # 5 hours ahead of NY

def test_date2num_date():
    """Test date2num with datetime.date."""
    num = mdates.date2num(DATE_ONLY)
    assert isinstance(num, float)
    assert np.isclose(num, EXPECTED_ORDINAL_DATE)

def test_date2num_np_datetime64_us():
    """Test date2num with numpy datetime64 (microsecond precision)."""
    num = mdates.date2num(NP_DT64_US)
    assert isinstance(num, float)
    # Naive datetime64 is treated as UTC
    assert np.isclose(num, EXPECTED_ORDINAL_UTC)

def test_date2num_np_datetime64_d():
    """Test date2num with numpy datetime64 (day precision)."""
    num = mdates.date2num(NP_DT64_D)
    assert isinstance(num, float)
    assert np.isclose(num, EXPECTED_ORDINAL_DATE)

def test_date2num_sequence():
    """Test date2num with a sequence of dates."""
    dates = [DT_UTC, DT_NAIVE, DATE_ONLY, NP_DT64_US, NP_DT64_D]
    nums = mdates.date2num(dates)
    assert isinstance(nums, np.ndarray)
    assert len(nums) == len(dates)
    assert np.isclose(nums[0], EXPECTED_ORDINAL_UTC)
    # nums[1] depends on rcParams timezone, skip exact check
    assert np.isclose(nums[2], EXPECTED_ORDINAL_DATE)
    assert np.isclose(nums[3], EXPECTED_ORDINAL_UTC)
    assert np.isclose(nums[4], EXPECTED_ORDINAL_DATE)

def test_num2date_utc():
    """Test num2date conversion back to datetime (UTC)."""
    dt = mdates.num2date(EXPECTED_ORDINAL_UTC, tz=tzutc())
    assert isinstance(dt, datetime.datetime)
    # Compare components due to potential microsecond rounding
    assert dt.year == DT_UTC.year
    assert dt.month == DT_UTC.month
    assert dt.day == DT_UTC.day
    assert dt.hour == DT_UTC.hour
    assert dt.minute == DT_UTC.minute
    assert dt.second == DT_UTC.second
    assert abs(dt.microsecond - DT_UTC.microsecond) <= 20 # Allow rounding
    assert dt.tzinfo == tzutc()

def test_num2date_ny():
    """Test num2date conversion back to datetime (New York)."""
    tz_ny = gettz('America/New_York')
    dt = mdates.num2date(EXPECTED_ORDINAL_UTC, tz=tz_ny)
    assert isinstance(dt, datetime.datetime)
    assert dt.year == DT_NY.year
    assert dt.month == DT_NY.month
    assert dt.day == DT_NY.day
    assert dt.hour == DT_NY.hour
    assert dt.minute == DT_NY.minute
    assert dt.second == DT_NY.second
    assert abs(dt.microsecond - DT_NY.microsecond) <= 20
    assert dt.tzinfo.tzname(dt) == tz_ny.tzname(dt) # Compare effective zone

def test_num2date_naive(monkeypatch):
    """Test num2date conversion back to naive datetime (uses rcParams)."""
    monkeypatch.setitem(plt.rcParams, 'timezone', 'UTC')
    dt_utc = mdates.num2date(EXPECTED_ORDINAL_UTC, tz=None) # None uses rcParams
    assert dt_utc.tzinfo is None # Should be naive
    assert dt_utc.year == DT_NAIVE.year
    assert dt_utc.month == DT_NAIVE.month
    assert dt_utc.day == DT_NAIVE.day
    assert dt_utc.hour == DT_NAIVE.hour
    # etc.

    monkeypatch.setitem(plt.rcParams, 'timezone', 'America/New_York')
    dt_ny = mdates.num2date(EXPECTED_ORDINAL_UTC, tz=None)
    expected_naive_ny = DT_UTC.astimezone(gettz('America/New_York')).replace(tzinfo=None)
    assert dt_ny.tzinfo is None
    assert dt_ny.year == expected_naive_ny.year
    assert dt_ny.month == expected_naive_ny.month
    assert dt_ny.day == expected_naive_ny.day
    assert dt_ny.hour == expected_naive_ny.hour
    # etc.

def test_datestr2num():
    """Test datestr2num conversion."""
    date_str = "2020-01-15 12:30:15.123456"
    num = mdates.datestr2num(date_str)
    # Assumes UTC default timezone if naive string
    assert np.isclose(num, EXPECTED_ORDINAL_UTC)

    date_strs = ["2021-01-01", "2021-02-15 10:00"]
    nums = mdates.datestr2num(date_strs)
    assert isinstance(nums, np.ndarray)
    assert len(nums) == 2

def test_num2timedelta():
    """Test num2timedelta conversion."""
    days = 2.5
    td = mdates.num2timedelta(days)
    assert isinstance(td, datetime.timedelta)
    assert td == datetime.timedelta(days=2, hours=12)

    days_list = [1.0, 0.25, 3.75]
    tds = mdates.num2timedelta(days_list)
    assert isinstance(tds, list)
    assert all(isinstance(t, datetime.timedelta) for t in tds)
    assert tds[0] == datetime.timedelta(days=1)
    assert tds[1] == datetime.timedelta(hours=6)
    assert tds[2] == datetime.timedelta(days=3, hours=18)

def test_drange():
    """Test drange generation."""
    dstart = datetime.datetime(2020, 1, 1)
    dend = datetime.datetime(2020, 1, 4)
    delta = datetime.timedelta(days=1)
    dates = mdates.drange(dstart, dend, delta)
    expected_nums = mdates.date2num([
        datetime.datetime(2020, 1, 1),
        datetime.datetime(2020, 1, 2),
        datetime.datetime(2020, 1, 3),
    ])
    assert isinstance(dates, np.ndarray)
    assert np.allclose(dates, expected_nums)

# --- Test Epoch Handling ---

# Testing set_epoch is hard globally. Test get_epoch reads rcParams.
def test_get_epoch_rcParams(monkeypatch):
    """Test get_epoch respects rcParams."""
    test_epoch = '2000-01-01T00:00:00'
    monkeypatch.setitem(plt.rcParams, 'date.epoch', test_epoch)
    mdates._reset_epoch_test_example() # Force re-read from rcParams
    assert mdates.get_epoch() == test_epoch
    # Clean up by resetting epoch variable
    mdates._reset_epoch_test_example()

# --- Test Formatters ---

def test_dateformatter():
    """Test DateFormatter."""
    fmt = '%Y-%m-%d %H:%M'
    formatter = mdates.DateFormatter(fmt, tz=tzutc())
    formatted = formatter(EXPECTED_ORDINAL_UTC)
    assert formatted == "2020-01-15 12:30"

    formatter_ny = mdates.DateFormatter(fmt, tz=gettz('America/New_York'))
    formatted_ny = formatter_ny(EXPECTED_ORDINAL_UTC)
    assert formatted_ny == "2020-01-15 07:30"

@pytest.mark.parametrize("usetex", [True, False], ids=["usetex_true", "usetex_false"])
def test_dateformatter_usetex(usetex, monkeypatch):
    """Test DateFormatter with usetex."""
    monkeypatch.setitem(plt.rcParams, 'text.usetex', usetex)
    fmt = '%Y-%m-%d %H:%M'
    formatter = mdates.DateFormatter(fmt, tz=tzutc()) # usetex defaults to rcParam
    formatted = formatter(EXPECTED_ORDINAL_UTC)
    if usetex:
        assert formatted.startswith("$\\mathdefault{")
        assert "{-}" in formatted
        assert "{:}" in formatted
        assert formatted.endswith("}$")
    else:
        assert not formatted.startswith("$\\mathdefault{")
        assert formatted == "2020-01-15 12:30"

def test_autodateformatter(ax):
    """Test AutoDateFormatter basic scaling."""
    locator = mdates.AutoDateLocator(tz=tzutc())
    formatter = mdates.AutoDateFormatter(locator, tz=tzutc())
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)

    # Test with a wide range (years)
    dmin = datetime.datetime(2000, 1, 1, tzinfo=tzutc())
    dmax = datetime.datetime(2010, 1, 1, tzinfo=tzutc())
    ax.set_xlim(dmin, dmax)
    ticks = locator()
    labels = [formatter(tick) for tick in ticks]
    assert all(len(lbl) == 4 and lbl.isdigit() for lbl in labels) # Should be years

    # Test with a narrow range (hours/minutes)
    dmin = datetime.datetime(2020, 1, 15, 10, 0, tzinfo=tzutc())
    dmax = datetime.datetime(2020, 1, 15, 14, 0, tzinfo=tzutc())
    ax.set_xlim(dmin, dmax)
    ticks = locator()
    labels = [formatter(tick) for tick in ticks]
    assert all(":" in lbl for lbl in labels) # Should show time

def test_concisedateformatter(ax):
    """Test ConciseDateFormatter."""
    fig = ax.figure # Get figure for draw call
    locator = mdates.AutoDateLocator(tz=tzutc())
    formatter = mdates.ConciseDateFormatter(locator, tz=tzutc())
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)

    # Range spanning year boundary
    dmin = datetime.datetime(2019, 12, 15, tzinfo=tzutc())
    dmax = datetime.datetime(2020, 2, 15, tzinfo=tzutc())
    ax.set_xlim(dmin, dmax)
    fig.canvas.draw() # Needed to finalize tick labels
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert "2020" in labels # Year should appear for the change
    assert "Jan" in labels
    assert "Feb" in labels
    assert "Dec" in labels
    assert formatter.get_offset() == "2019" or formatter.get_offset() == "2020" # Offset shows year

    # Range within a month (days)
    dmin = datetime.datetime(2020, 1, 10, tzinfo=tzutc())
    dmax = datetime.datetime(2020, 1, 25, tzinfo=tzutc())
    ax.set_xlim(dmin, dmax)
    fig.canvas.draw()
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert all(lbl.isdigit() and 10 <= int(lbl) <= 25 for lbl in labels if lbl) # Should be days
    assert "Jan" in formatter.get_offset() # Offset shows month/year

# --- Test Locators ---

def test_yearlocator():
    """Test YearLocator."""
    locator = mdates.YearLocator(base=5, month=7, day=4, tz=tzutc())
    dmin = datetime.datetime(1998, 1, 1, tzinfo=tzutc())
    dmax = datetime.datetime(2012, 1, 1, tzinfo=tzutc())
    ticks = locator.tick_values(dmin, dmax)
    dates = mdates.num2date(ticks, tz=tzutc())
    expected_dates = [
        datetime.datetime(2000, 7, 4, tzinfo=tzutc()),
        datetime.datetime(2005, 7, 4, tzinfo=tzutc()),
        datetime.datetime(2010, 7, 4, tzinfo=tzutc()),
    ]
    assert len(dates) == len(expected_dates)
    for d, ed in zip(dates, expected_dates):
        assert d.year == ed.year and d.month == ed.month and d.day == ed.day

def test_monthlocator():
    """Test MonthLocator."""
    locator = mdates.MonthLocator(bymonth=[3, 6, 9, 12], interval=1, tz=tzutc())
    dmin = datetime.datetime(2020, 1, 1, tzinfo=tzutc())
    dmax = datetime.datetime(2021, 1, 1, tzinfo=tzutc())
    ticks = locator.tick_values(dmin, dmax)
    dates = mdates.num2date(ticks, tz=tzutc())
    expected_months = [3, 6, 9, 12]
    assert len(dates) == 4
    assert all(d.month in expected_months and d.day == 1 for d in dates)

def test_weekdaylocator():
    """Test WeekdayLocator."""
    locator = mdates.WeekdayLocator(byweekday=mdates.MO, interval=2, tz=tzutc()) # Every other Monday
    dmin = datetime.datetime(2020, 1, 1, tzinfo=tzutc()) # Wednesday
    dmax = datetime.datetime(2020, 1, 31, tzinfo=tzutc())
    ticks = locator.tick_values(dmin, dmax)
    dates = mdates.num2date(ticks, tz=tzutc())
    expected_dates = [
        datetime.datetime(2020, 1, 6, tzinfo=tzutc()), # First Monday
        datetime.datetime(2020, 1, 20, tzinfo=tzutc()), # Third Monday
    ]
    assert len(dates) == len(expected_dates)
    for d, ed in zip(dates, expected_dates):
        assert d.date() == ed.date()
        assert d.weekday() == mdates.MO.weekday

def test_daylocator():
    """Test DayLocator."""
    locator = mdates.DayLocator(bymonthday=[1, 15], interval=1, tz=tzutc())
    dmin = datetime.datetime(2020, 1, 10, tzinfo=tzutc())
    dmax = datetime.datetime(2020, 3, 5, tzinfo=tzutc())
    ticks = locator.tick_values(dmin, dmax)
    dates = mdates.num2date(ticks, tz=tzutc())
    expected_dates = [
        datetime.datetime(2020, 1, 15, tzinfo=tzutc()),
        datetime.datetime(2020, 2, 1, tzinfo=tzutc()),
        datetime.datetime(2020, 2, 15, tzinfo=tzutc()),
        datetime.datetime(2020, 3, 1, tzinfo=tzutc()),
    ]
    assert len(dates) == len(expected_dates)
    for d, ed in zip(dates, expected_dates):
        assert d.date() == ed.date()

def test_hourlocator():
    """Test HourLocator."""
    locator = mdates.HourLocator(byhour=[0, 6, 12, 18], interval=1, tz=tzutc())
    dmin = datetime.datetime(2020, 1, 1, 5, 0, tzinfo=tzutc())
    dmax = datetime.datetime(2020, 1, 1, 20, 0, tzinfo=tzutc())
    ticks = locator.tick_values(dmin, dmax)
    dates = mdates.num2date(ticks, tz=tzutc())
    expected_hours = [6, 12, 18]
    assert len(dates) == 3
    assert all(d.hour in expected_hours and d.minute == 0 and d.second == 0 for d in dates)

def test_minutelocator():
    """Test MinuteLocator."""
    locator = mdates.MinuteLocator(byminute=[0, 15, 30, 45], interval=1, tz=tzutc())
    dmin = datetime.datetime(2020, 1, 1, 12, 10, tzinfo=tzutc())
    dmax = datetime.datetime(2020, 1, 1, 13, 5, tzinfo=tzutc())
    ticks = locator.tick_values(dmin, dmax)
    dates = mdates.num2date(ticks, tz=tzutc())
    expected_dates = [
        datetime.datetime(2020, 1, 1, 12, 15, tzinfo=tzutc()),
        datetime.datetime(2020, 1, 1, 12, 30, tzinfo=tzutc()),
        datetime.datetime(2020, 1, 1, 12, 45, tzinfo=tzutc()),
        datetime.datetime(2020, 1, 1, 13, 0, tzinfo=tzutc()),
    ]
    assert len(dates) == len(expected_dates)
    for d, ed in zip(dates, expected_dates):
        assert d == ed

def test_secondlocator():
    """Test SecondLocator."""
    locator = mdates.SecondLocator(bysecond=[0, 30], interval=1, tz=tzutc())
    dmin = datetime.datetime(2020, 1, 1, 12, 0, 20, tzinfo=tzutc())
    dmax = datetime.datetime(2020, 1, 1, 12, 1, 10, tzinfo=tzutc())
    ticks = locator.tick_values(dmin, dmax)
    dates = mdates.num2date(ticks, tz=tzutc())
    expected_dates = [
        datetime.datetime(2020, 1, 1, 12, 0, 30, tzinfo=tzutc()),
        datetime.datetime(2020, 1, 1, 12, 1, 0, tzinfo=tzutc()),
    ]
    assert len(dates) == len(expected_dates)
    for d, ed in zip(dates, expected_dates):
        assert d == ed

def test_microsecondlocator():
    """Test MicrosecondLocator."""
    locator = mdates.MicrosecondLocator(interval=500000, tz=tzutc()) # Every 0.5 sec
    dmin = datetime.datetime(2020, 1, 1, 12, 0, 0, 200000, tzinfo=tzutc())
    dmax = datetime.datetime(2020, 1, 1, 12, 0, 1, 800000, tzinfo=tzutc())
    ticks = locator.tick_values(dmin, dmax)
    dates = mdates.num2date(ticks, tz=tzutc())
    expected_dates = [
        datetime.datetime(2020, 1, 1, 12, 0, 0, 500000, tzinfo=tzutc()),
        datetime.datetime(2020, 1, 1, 12, 0, 1, 0, tzinfo=tzutc()),
        datetime.datetime(2020, 1, 1, 12, 0, 1, 500000, tzinfo=tzutc()),
    ]
    assert len(dates) == len(expected_dates)
    for d, ed in zip(dates, expected_dates):
        # Allow for small rounding differences at microsecond level
        assert abs((d - ed).total_seconds()) < 1e-6

# --- Test Units Integration ---

def test_units_registry():
    """Test that date types are registered."""
    assert datetime.date in munits.registry
    assert datetime.datetime in munits.registry
    assert np.datetime64 in munits.registry
    assert isinstance(munits.registry[datetime.date], mdates._SwitchableDateConverter)

@check_figures_equal(extensions=["png"])
def test_date_plotting(fig_test, fig_ref):
    """Test basic date plotting uses the converter."""
    dates = [datetime.datetime(2020, 1, d) for d in range(1, 11)]
    y = range(10)

    ax_test = fig_test.subplots()
    ax_test.plot(dates, y)
    assert isinstance(ax_test.xaxis.converter, mdates._SwitchableDateConverter)
    assert isinstance(ax_test.xaxis.get_major_locator(), mdates.AutoDateLocator)
    assert isinstance(ax_test.xaxis.get_major_formatter(), (mdates.AutoDateFormatter, mdates.ConciseDateFormatter)) # Depends on rcParams

    # Reference plot - manually set converter/locator/formatter for comparison
    ax_ref = fig_ref.subplots()
    converter = mdates.DateConverter() # Use basic one for ref
    munits.registry[datetime.datetime] = converter # Temporarily override
    ax_ref.plot(dates, y)
    info = converter.axisinfo(None, ax_ref.xaxis)
    ax_ref.xaxis.set_major_locator(info.majloc)
    ax_ref.xaxis.set_major_formatter(info.majfmt)
    # Restore registry
    munits.registry[datetime.datetime] = mdates._SwitchableDateConverter()
