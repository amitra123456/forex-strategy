"""
Japanese Bank Holiday & Tokyo Month-End Calendar (Production)
=============================================================
Deterministic Japanese National & Bank Act Art. 15 Holidays (no external deps
or network calls at runtime):
  - Fixed & Happy Monday national holidays (with 2019 Imperial Enthronement &
    2020-2021 Olympic shifts + post-2016 Mountain Day + 2020 Emperor's Birthday shift)
  - Astronomical Vernal/Autumnal Equinoxes (valid 1980-2099)
  - Furikae Kyujitsu (Sunday national holiday -> next non-holiday weekday)
  - Kokumin no Kyujitsu (weekday sandwiched between two national holidays)
  - Bank Act Art. 15 Year-End/New-Year closures: Dec 31, Jan 2, Jan 3
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _vernal_equinox_day(year: int) -> int:
    return int(20.8431 + 0.242194 * (year - 1980) - ((year - 1980) // 4))


def _autumnal_equinox_day(year: int) -> int:
    return int(23.2488 + 0.242194 * (year - 1980) - ((year - 1980) // 4))


def get_japanese_national_holidays(year: int) -> Dict[date, str]:
    hols: Dict[date, str] = {
        date(year, 1, 1): "New Year's Day",
        _nth_weekday(year, 1, 0, 2): "Coming of Age Day",
        date(year, 2, 11): "National Foundation Day",
        date(year, 3, _vernal_equinox_day(year)): "Vernal Equinox Day",
        date(year, 4, 29): "Showa Day",
        date(year, 5, 3): "Constitution Memorial Day",
        date(year, 5, 4): "Greenery Day",
        date(year, 5, 5): "Children's Day",
        _nth_weekday(year, 9, 0, 3): "Respect for the Aged Day",
        date(year, 9, _autumnal_equinox_day(year)): "Autumnal Equinox Day",
        date(year, 11, 3): "Culture Day",
        date(year, 11, 23): "Labor Thanksgiving Day",
    }

    if year >= 2020:
        hols[date(year, 2, 23)] = "Emperor's Birthday"
    elif year <= 2018:
        hols[date(year, 12, 23)] = "Emperor's Birthday"

    if year == 2020:
        hols[date(2020, 7, 23)] = "Marine Day (Olympic Shift)"
        hols[date(2020, 7, 24)] = "Sports Day (Olympic Shift)"
        hols[date(2020, 8, 10)] = "Mountain Day (Olympic Shift)"
    elif year == 2021:
        hols[date(2021, 7, 22)] = "Marine Day (Olympic Shift)"
        hols[date(2021, 7, 23)] = "Sports Day (Olympic Shift)"
        hols[date(2021, 8, 8)] = "Mountain Day (Olympic Shift)"
    else:
        hols[_nth_weekday(year, 7, 0, 3)] = "Marine Day"
        if year >= 2016:
            hols[date(year, 8, 11)] = "Mountain Day"
        hols[_nth_weekday(year, 10, 0, 2)] = "Sports Day"

    if year == 2019:
        hols[date(2019, 5, 1)] = "Imperial Enthronement Day"
        hols[date(2019, 10, 22)] = "Enthronement Ceremony"

    for d in sorted(hols.keys()):
        if d.weekday() == 6:
            nxt = d + timedelta(days=1)
            while nxt in hols or nxt.weekday() == 6:
                nxt += timedelta(days=1)
            hols[nxt] = f"Substitute Holiday ({hols[d]})"

    cur = date(year, 1, 2)
    end = date(year, 12, 30)
    sandwich: Dict[date, str] = {}
    while cur <= end:
        if (
            cur.weekday() < 5
            and cur not in hols
            and (cur - timedelta(days=1)) in hols
            and (cur + timedelta(days=1)) in hols
        ):
            sandwich[cur] = "Citizens' Holiday"
        cur += timedelta(days=1)
    hols.update(sandwich)
    return hols


def get_tokyo_bank_holidays(year: int) -> Dict[date, str]:
    hols = get_japanese_national_holidays(year)
    for m, d, label in (
        (1, 2, "Bank Holiday (Jan 2)"),
        (1, 3, "Bank Holiday (Jan 3)"),
        (12, 31, "Bank Holiday (Dec 31)"),
    ):
        dt = date(year, m, d)
        if dt not in hols:
            hols[dt] = label
    return hols


_HOL_CACHE: Dict[int, Dict[date, str]] = {}


def is_tokyo_bank_business_day(d: date) -> bool:
    if d.weekday() >= 5:
        return False
    if d.year not in _HOL_CACHE:
        _HOL_CACHE[d.year] = get_tokyo_bank_holidays(d.year)
    return d not in _HOL_CACHE[d.year]


def get_tokyo_bank_month_end_for_month(year: int, month: int) -> date:
    if month == 12:
        dt = date(year, 12, 31)
    else:
        dt = date(year, month + 1, 1) - timedelta(days=1)
    while not is_tokyo_bank_business_day(dt):
        dt -= timedelta(days=1)
    return dt


def next_tokyo_bank_month_end(from_date: date) -> date:
    me = get_tokyo_bank_month_end_for_month(from_date.year, from_date.month)
    if from_date <= me:
        return me
    nxt_y, nxt_m = (from_date.year + 1, 1) if from_date.month == 12 else (from_date.year, from_date.month + 1)
    return get_tokyo_bank_month_end_for_month(nxt_y, nxt_m)
