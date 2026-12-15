"""
Japanese Bank Holiday & BOJ Monetary Policy Meeting (MPM) Calendar (2014-2027)
=============================================================================
Provides:
  1. Deterministic Japanese National + Bank Act Art. 15 Holidays (2014-2027),
     including 2019 Imperial Enthronement holidays, 2020-2021 Olympic holiday shifts,
     Vernal/Autumnal Equinoxes, Furikae Kyujitsu (substitute Mondays),
     Kokumin no Kyujitsu (sandwich holidays), and Dec 31 / Jan 2-3 bank closures.
  2. Calendar generators for:
       - Naive Weekday Month-End dates
       - Tokyo Bank Business Day Month-End dates
       - Tokyo Bank Business Day 25th (Gotobi corporate payday) dates
  3. Official Bank of Japan (boj.or.jp) MPM Day-1 and Decision-Day parser/cache.
"""

from __future__ import annotations

import json
import re
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the n-th (1-indexed) occurrence of weekday (0=Mon..6=Sun) in month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _vernal_equinox_day(year: int) -> int:
    return int(20.8431 + 0.242194 * (year - 1980) - ((year - 1980) // 4))


def _autumnal_equinox_day(year: int) -> int:
    return int(23.2488 + 0.242194 * (year - 1980) - ((year - 1980) // 4))


def get_japanese_national_holidays(year: int) -> Dict[date, str]:
    """Return statutory Japanese national holidays (excluding Dec 31 / Jan 2-3 bank-only closures)."""
    hols: Dict[date, str] = {}

    hols[date(year, 1, 1)] = "New Year's Day"
    hols[_nth_weekday(year, 1, 0, 2)] = "Coming of Age Day"
    hols[date(year, 2, 11)] = "National Foundation Day"

    if year >= 2020:
        hols[date(year, 2, 23)] = "Emperor's Birthday"
    elif year <= 2018:
        hols[date(year, 12, 23)] = "Emperor's Birthday"

    hols[date(year, 3, _vernal_equinox_day(year))] = "Vernal Equinox Day"
    hols[date(year, 4, 29)] = "Showa Day"
    hols[date(year, 5, 3)] = "Constitution Memorial Day"
    hols[date(year, 5, 4)] = "Greenery Day"
    hols[date(year, 5, 5)] = "Children's Day"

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

    hols[_nth_weekday(year, 9, 0, 3)] = "Respect for the Aged Day"
    hols[date(year, 9, _autumnal_equinox_day(year))] = "Autumnal Equinox Day"
    hols[date(year, 11, 3)] = "Culture Day"
    hols[date(year, 11, 23)] = "Labor Thanksgiving Day"

    if year == 2019:
        hols[date(2019, 5, 1)] = "Imperial Enthronement Day"
        hols[date(2019, 10, 22)] = "Enthronement Ceremony"

    # Substitute holiday (Furikae Kyujitsu): national holiday on Sunday -> next non-holiday weekday
    base_dates = sorted(hols.keys())
    for d in base_dates:
        if d.weekday() == 6:
            nxt = d + timedelta(days=1)
            while nxt in hols or nxt.weekday() == 6:
                nxt += timedelta(days=1)
            hols[nxt] = f"Substitute Holiday ({hols[d]})"

    # Citizens' holiday (Kokumin no Kyujitsu): weekday sandwiched between two national holidays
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
    """Return Japanese Bank Act Art. 15 closed weekdays (national holidays + Jan 2, Jan 3, Dec 31)."""
    hols = get_japanese_national_holidays(year)
    for m, d, label in [
        (1, 2, "Bank Holiday (Jan 2)"),
        (1, 3, "Bank Holiday (Jan 3)"),
        (12, 31, "Bank Holiday (Dec 31)"),
    ]:
        dt = date(year, m, d)
        if dt not in hols:
            hols[dt] = label
    return hols


_BANK_HOL_CACHE: Dict[int, Dict[date, str]] = {}


def is_tokyo_bank_business_day(d: date) -> bool:
    """Return True iff d is Mon-Fri and not a Japanese national or Bank Act Art. 15 holiday."""
    if d.weekday() >= 5:
        return False
    if d.year not in _BANK_HOL_CACHE:
        _BANK_HOL_CACHE[d.year] = get_tokyo_bank_holidays(d.year)
    return d not in _BANK_HOL_CACHE[d.year]


def _last_day_of_month(year: int, month: int) -> date:
    if month == 12:
        return date(year, 12, 31)
    return date(year, month + 1, 1) - timedelta(days=1)


def get_naive_month_end_dates(start_year: int = 2014, end_year: int = 2027) -> List[date]:
    """Return last Mon-Fri weekday of each month (ignoring Japanese bank holidays)."""
    out: List[date] = []
    for y in range(start_year, end_year + 1):
        for m in range(1, 13):
            dt = _last_day_of_month(y, m)
            while dt.weekday() >= 5:
                dt -= timedelta(days=1)
            out.append(dt)
    return out


def get_tokyo_bank_month_end_dates(start_year: int = 2014, end_year: int = 2027) -> List[date]:
    """Return the last Tokyo Bank Business Day of each month."""
    out: List[date] = []
    for y in range(start_year, end_year + 1):
        for m in range(1, 13):
            dt = _last_day_of_month(y, m)
            while not is_tokyo_bank_business_day(dt):
                dt -= timedelta(days=1)
            out.append(dt)
    return out


def get_tokyo_bank_day25_dates(start_year: int = 2014, end_year: int = 2027) -> List[date]:
    """Return the 25th of each month rolled backward to the prior Tokyo Bank Business Day."""
    out: List[date] = []
    for y in range(start_year, end_year + 1):
        for m in range(1, 13):
            dt = date(y, m, 25)
            while not is_tokyo_bank_business_day(dt):
                dt -= timedelta(days=1)
            out.append(dt)
    return out


def _parse_month(token: str) -> int:
    key = token.strip().rstrip(".").lower()
    if key not in MONTH_MAP:
        raise ValueError(f"Unrecognized month token: {token!r}")
    return MONTH_MAP[key]


def _parse_archive_meeting_str(text: str) -> Optional[Tuple[date, date]]:
    """Parse archive strings like 'October 31 and November 1, 2016' or 'April 30, 2014'."""
    t = re.sub(r"\s+", " ", text.strip())
    # Cross-month two-day: "April 30 and May 1, 2025"
    m = re.match(
        r"^([A-Za-z.]+)\s+(\d{1,2})\s+and\s+([A-Za-z.]+)\s+(\d{1,2}),\s*(20\d{2})$",
        t,
    )
    if m:
        y = int(m.group(5))
        d1 = date(y, _parse_month(m.group(1)), int(m.group(2)))
        d2 = date(y, _parse_month(m.group(3)), int(m.group(4)))
        return d1, d2

    # Same-month two-day: "December 18 and 19, 2014"
    m = re.match(
        r"^([A-Za-z.]+)\s+(\d{1,2})\s+and\s+(\d{1,2}),\s*(20\d{2})$",
        t,
    )
    if m:
        y = int(m.group(4))
        mo = _parse_month(m.group(1))
        return date(y, mo, int(m.group(2))), date(y, mo, int(m.group(3)))

    # Single-day: "October 31, 2014"
    m = re.match(r"^([A-Za-z.]+)\s+(\d{1,2}),\s*(20\d{2})$", t)
    if m:
        y = int(m.group(3))
        mo = _parse_month(m.group(1))
        d = date(y, mo, int(m.group(2)))
        return d, d
    return None


def _parse_index_col0_meeting(col0: str, year: int) -> Optional[Tuple[date, date]]:
    """Parse current-schedule rows like 'Oct. 29 (Thurs.), 30 (Fri.) [PDF 172KB]'."""
    s = re.sub(r"\([^)]*\)", "", col0)
    s = re.sub(r"\[[^\]]*\]", "", s)
    s = re.sub(r"\s+", " ", s).strip()

    # Cross-month e.g. "Apr. 30 , May 1"
    m = re.match(r"^([A-Za-z.]+)\s+(\d{1,2})\s*,\s*([A-Za-z.]+)\s+(\d{1,2})$", s)
    if m:
        return (
            date(year, _parse_month(m.group(1)), int(m.group(2))),
            date(year, _parse_month(m.group(3)), int(m.group(4))),
        )

    # Same-month two-day: "Jan. 22 , 23"
    m = re.match(r"^([A-Za-z.]+)\s+(\d{1,2})\s*,\s*(\d{1,2})$", s)
    if m:
        mo = _parse_month(m.group(1))
        return date(year, mo, int(m.group(2))), date(year, mo, int(m.group(3)))

    # Single-day: "May 22"
    m = re.match(r"^([A-Za-z.]+)\s+(\d{1,2})$", s)
    if m:
        d = date(year, _parse_month(m.group(1)), int(m.group(2)))
        return d, d
    return None


def fetch_and_cache_boj_mpm_dates(
    cache_path: Path | str | None = None,
    force_refresh: bool = False,
) -> Dict[str, object]:
    """
    Fetch official Bank of Japan Monetary Policy Meeting dates (2014-2027) from boj.or.jp
    and cache to JSON. Returns dict with 'meetings', 'decision_days', and 'day1_days'.
    """
    if cache_path is None:
        cache_path = Path(__file__).resolve().parent / "boj_mpm_dates_2014_2027.json"
    else:
        cache_path = Path(cache_path)

    if cache_path.exists() and not force_refresh:
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    meetings: List[Dict[str, str]] = []
    seen_decisions: Set[str] = set()

    # 1. Past annual archives (2014..2026)
    pat = re.compile(
        r"(?:Jan(?:uary|\.)?|Feb(?:ruary|\.)?|Mar(?:ch|\.)?|Apr(?:il|\.)?|May|"
        r"June?|July?|Aug(?:ust|\.)?|Sep(?:tember|\.)?|Oct(?:ober|\.)?|"
        r"Nov(?:ember|\.)?|Dec(?:ember|\.)?)\s+\d{1,2}"
        r"(?:\s+and\s+(?:(?:Jan(?:uary|\.)?|Feb(?:ruary|\.)?|Mar(?:ch|\.)?|"
        r"Apr(?:il|\.)?|May|June?|July?|Aug(?:ust|\.)?|Sep(?:tember|\.)?|"
        r"Oct(?:ober|\.)?|Nov(?:ember|\.)?|Dec(?:ember|\.)?)\s+)?\d{1,2})?,\s*20\d{2}"
    )

    for y in range(2014, 2027):
        url = f"https://www.boj.or.jp/en/mopo/mpmsche_minu/minu_{y}/index.htm"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        html = urllib.request.urlopen(req, timeout=12).read().decode("utf-8", errors="replace")
        raw_hits = list(dict.fromkeys(pat.findall(html)))
        yr_count = 0
        for h in raw_hits:
            parsed = _parse_archive_meeting_str(h)
            if parsed is None:
                continue
            d1, d2 = parsed
            if d2.year != y and d1.year != y:
                continue
            dec_iso = d2.isoformat()
            if dec_iso not in seen_decisions:
                seen_decisions.add(dec_iso)
                meetings.append({"day1": d1.isoformat(), "decision_day": dec_iso, "source": url})
            yr_count += 1
        min_expected = 6 if y == 2026 else 8
        if yr_count < min_expected:
            raise RuntimeError(f"BOJ archive {y} returned only {yr_count} meetings (< {min_expected})")

    # 2. Current & upcoming schedule table (2026 + 2027) on index.htm
    idx_url = "https://www.boj.or.jp/en/mopo/mpmsche_minu/index.htm"
    req0 = urllib.request.Request(idx_url, headers={"User-Agent": "Mozilla/5.0"})
    html0 = urllib.request.urlopen(req0, timeout=12).read().decode("utf-8", errors="replace")
    tables = re.findall(r"<table[^>]*>.*?</table>", html0, re.S)
    if len(tables) < 2:
        raise RuntimeError(f"Expected >= 2 schedule tables on {idx_url}, found {len(tables)}")

    for tb, yr in zip(tables[:2], (2026, 2027)):
        yr_rows = 0
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", tb, re.S):
            tds = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, re.S)
            if not tds:
                continue
            col0 = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", tds[0])).strip()
            parsed = _parse_index_col0_meeting(col0, yr)
            if parsed is None:
                continue
            d1, d2 = parsed
            yr_rows += 1
            dec_iso = d2.isoformat()
            if dec_iso not in seen_decisions:
                seen_decisions.add(dec_iso)
                meetings.append({"day1": d1.isoformat(), "decision_day": dec_iso, "source": idx_url})
        if yr_rows < 8:
            raise RuntimeError(f"BOJ schedule table for {yr} returned only {yr_rows} rows (< 8)")

    meetings.sort(key=lambda r: r["decision_day"])
    payload = {
        "source": "Official Bank of Japan (https://www.boj.or.jp/en/mopo/mpmsche_minu/)",
        "meetings": meetings,
        "decision_days": sorted({m["decision_day"] for m in meetings}),
        "day1_days": sorted({m["day1"] for m in meetings}),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload
