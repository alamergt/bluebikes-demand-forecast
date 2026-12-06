"""Holiday and academic-term calendars (MIT and Harvard).

Term = first day of classes through last day of final exams.
Sources (checked Dec 2026):
  MIT registrar key dates 2025-26 and 2026-27 (registrar.mit.edu), MIT catalog academic calendar;
  Harvard FAS registrar multi-year calendar and important dates (registrar.fas.harvard.edu).
Dates marked "rule" follow each school's usual pattern and were not individually confirmed
(see DECISIONS.md, D19).
"""
import holidays
import pandas as pd

MIT_TERMS = [
    ("2024-02-05", "2024-05-22"),  # rule
    ("2024-09-04", "2024-12-20"),  # rule
    ("2025-02-03", "2025-05-21"),  # rule
    ("2025-09-03", "2025-12-19"),  # confirmed
    ("2026-02-02", "2026-05-20"),  # end confirmed (finals May 15-20), start rule
    ("2026-09-09", "2026-12-18"),  # start confirmed
]
HARVARD_TERMS = [
    ("2024-01-22", "2024-05-11"),  # rule
    ("2024-09-03", "2024-12-20"),  # rule
    ("2025-01-27", "2025-05-17"),  # rule
    ("2025-09-02", "2025-12-19"),  # confirmed
    ("2026-01-26", "2026-05-16"),  # confirmed
    ("2026-09-02", "2026-12-18"),  # start confirmed
]


def in_terms(days: pd.DatetimeIndex, terms: list[tuple[str, str]]) -> pd.Series:
    flag = pd.Series(False, index=days)
    for start, end in terms:
        flag |= (days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))
    return flag


def day_calendar(days: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per day: holiday (US + Massachusetts) and term flags."""
    ma = holidays.US(subdiv="MA", years=sorted({d.year for d in days}))
    return pd.DataFrame({
        "holiday": [d.date() in ma for d in days],
        "mit_term": in_terms(days, MIT_TERMS).values,
        "harvard_term": in_terms(days, HARVARD_TERMS).values,
    }, index=days)
