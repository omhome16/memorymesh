"""Deterministic temporal expression anchoring and plausibility clamp."""

from __future__ import annotations

import calendar
import re
from datetime import datetime, timedelta, timezone
from typing import Literal

import dateparser
from pydantic import BaseModel, Field

from memorymesh.chronos.intervals import TimeInterval, _ensure_utc
from memorymesh.domain.models import AuthorityTier

_MONTH_NAMES: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sept": 9,
    "sep": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_WEEKDAY_NAMES: dict[str, int] = {
    "monday": 0,
    "mon": 0,
    "tuesday": 1,
    "tue": 1,
    "tues": 1,
    "wednesday": 2,
    "wed": 2,
    "thursday": 3,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "friday": 4,
    "fri": 4,
    "saturday": 5,
    "sat": 5,
    "sunday": 6,
    "sun": 6,
}

_PRESENT_MARKERS = frozenset(
    {"", "now", "currently", "at present", "presently", "right now", "present", "today onwards"}
)

_VAGUE_PAST_MARKERS = frozenset(
    {
        "recently",
        "lately",
        "previously",
        "formerly",
        "a while ago",
        "some time ago",
        "in the past",
        "earlier",
    }
)

_VAGUE_FUTURE_MARKERS = frozenset(
    {"soon", "shortly", "eventually", "sometime", "in the future", "later"}
)

_LOW_TIERS = frozenset(
    {
        AuthorityTier.T3_TEAM_OR_CHAT.value,
        AuthorityTier.T4_UNVERIFIED_EXTERNAL.value,
        "T3",
        "T4",
    }
)

_MONTH_ALT = "|".join(sorted(_MONTH_NAMES, key=len, reverse=True))
_WEEKDAY_ALT = "|".join(sorted(_WEEKDAY_NAMES, key=len, reverse=True))

_ISO_DATETIME_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?(Z|[+-]\d{2}:?\d{2})?$",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_ISO_YEAR_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})$")
_QUARTER_RE = re.compile(
    r"^(?:in\s+)?(?:(?:fy\s*)?(\d{4})\s+)?q([1-4])(?:\s+(?:fy\s*)?(\d{4}))?$",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"^(?:in\s+)?(?:fy\s*)?(\d{4})$", re.IGNORECASE)
_REL_OFFSET_RE = re.compile(
    r"^(?:in\s+)?(\d+)\s+(second|minute|hour|day|week|month|year)s?(?:\s+(ago|from now|later))?$",
    re.IGNORECASE,
)
_REL_PERIOD_RE = re.compile(
    r"^(last|this|next|past|coming)\s+(week|month|year)$",
    re.IGNORECASE,
)
_MONTH_ONLY_RE = re.compile(
    rf"^(?:in\s+)?(?:(last|this|next)\s+)?({_MONTH_ALT})(?:\s*,?\s*(\d{{4}}))?$",
    re.IGNORECASE,
)
_MONTH_DAY_RE = re.compile(
    rf"^(?:on\s+|in\s+)?({_MONTH_ALT})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,?\s*(\d{{4}}))?(?:\s+(?:at\s+)?(.+))?$",
    re.IGNORECASE,
)
_DAY_MONTH_RE = re.compile(
    rf"^(?:on\s+|in\s+)?(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_ALT})(?:\s*,?\s*(\d{{4}}))?(?:\s+(?:at\s+)?(.+))?$",
    re.IGNORECASE,
)
_WEEKDAY_RE = re.compile(
    rf"^(?:on\s+)?(?:(last|this|next)\s+)?({_WEEKDAY_ALT})(?:\s+(?:at\s+)?(.+))?$",
    re.IGNORECASE,
)
_TIME_ONLY_RE = re.compile(
    r"^(?:at\s+)?(\d{1,2})(?::(\d{2}))?(?::(\d{2}))?\s*(am|pm)?$",
    re.IGNORECASE,
)
_RANGE_FROM_TO_RE = re.compile(
    r"^(?:from|between)\s+(.+?)\s+(?:to|and|until|through|thru)\s+(.+)$",
    re.IGNORECASE,
)
_RANGE_PLAIN_RE = re.compile(r"^(.+?)\s+(?:to|[-–—])\s+(.+)$", re.IGNORECASE)
_OPEN_START_RE = re.compile(
    r"^(since|from|starting(?:\s+on)?|effective(?:\s+from)?|as\s+of|after)\s+(.+)$",
    re.IGNORECASE,
)
_OPEN_END_RE = re.compile(
    r"^(until|till|up\s+to|through|thru|before|by)\s+(.+)$",
    re.IGNORECASE,
)


class TemporalParseResult(BaseModel):
    """Structured result from deterministic temporal parsing and plausibility checks."""

    interval: TimeInterval
    raw_expr: str
    normalized_expr: str
    granularity: str = "DAY"
    ambiguous: bool = False
    uncertainty_boost: float = Field(default=0.0, ge=0.0, le=1.0)
    plausibility_anomaly: bool = False
    plausibility_reason: str | None = None
    clamped: bool = False
    resolution_method: str = "deterministic"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


def _day_start(ts: datetime) -> datetime:
    return datetime(ts.year, ts.month, ts.day, tzinfo=timezone.utc)


def _month_bounds(year: int, month: int) -> TimeInterval:
    start = datetime(year, month, 1, tzinfo=timezone.utc)
    if month == 12:
        end = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        end = datetime(year, month + 1, 1, tzinfo=timezone.utc)
    return TimeInterval(start, end)


def _add_months(year: int, month: int, delta: int) -> tuple[int, int]:
    zero_based = (year * 12 + (month - 1)) + delta
    new_year, rem = divmod(zero_based, 12)
    return new_year, rem + 1


def _safe_date(year: int, month: int, day: int) -> datetime:
    max_day = calendar.monthrange(year, month)[1]
    return datetime(year, month, min(day, max_day), tzinfo=timezone.utc)


def _infer_year_for_month(month: int, t_ref: datetime, tense: str, qualifier: str | None) -> int:
    qual = (qualifier or "").lower()
    if qual == "last":
        return t_ref.year - 1 if month >= t_ref.month else t_ref.year
    if qual == "next":
        return t_ref.year + 1 if month <= t_ref.month else t_ref.year
    if qual == "this":
        return t_ref.year

    if tense == "PAST":
        return t_ref.year - 1 if month > t_ref.month else t_ref.year
    if tense == "FUTURE":
        return t_ref.year + 1 if month < t_ref.month else t_ref.year
    return t_ref.year


def _infer_year_for_month_day(month: int, day: int, t_ref: datetime, tense: str) -> int:
    ref_day = _day_start(t_ref)
    candidate = _safe_date(t_ref.year, month, day)
    if tense == "PAST" and candidate > ref_day:
        return t_ref.year - 1
    if tense == "FUTURE" and candidate < ref_day:
        return t_ref.year + 1
    return t_ref.year


def _parse_time_parts(text: str) -> tuple[int, int, int] | None:
    match = _TIME_ONLY_RE.match(text.strip())
    if not match:
        return None
    hour = int(match.group(1))
    minute = int(match.group(2) or 0)
    second = int(match.group(3) or 0)
    meridiem = (match.group(4) or "").lower()
    if not meridiem and match.group(2) is None:
        return None
    if meridiem:
        if hour < 1 or hour > 12:
            return None
        if meridiem == "am":
            hour = 0 if hour == 12 else hour
        else:
            hour = 12 if hour == 12 else hour + 12
    elif hour > 23:
        return None
    if minute > 59 or second > 59:
        return None
    return hour, minute, second


def _resolve_weekday(
    weekday_name: str,
    t_ref: datetime,
    tense: str,
    qualifier: str | None,
) -> datetime:
    target_wd = _WEEKDAY_NAMES[weekday_name.lower()]
    ref_day = _day_start(t_ref)
    ref_wd = ref_day.weekday()
    qual = (qualifier or "").lower()

    if qual == "last":
        days_back = (ref_wd - target_wd) % 7 or 7
        return ref_day - timedelta(days=days_back)
    if qual == "next":
        days_ahead = (target_wd - ref_wd) % 7 or 7
        return ref_day + timedelta(days=days_ahead)
    if qual == "this":
        return ref_day + timedelta(days=target_wd - ref_wd)

    if tense == "PAST":
        days_back = (ref_wd - target_wd) % 7
        return ref_day - timedelta(days=days_back)
    if tense == "FUTURE":
        days_ahead = (target_wd - ref_wd) % 7
        return ref_day + timedelta(days=days_ahead)
    return ref_day + timedelta(days=target_wd - ref_wd)


def _dateparser_fallback(
    text: str,
    t_ref: datetime,
    tense: str,
) -> tuple[TimeInterval, str, str] | None:
    prefer = "past" if tense == "PAST" else ("future" if tense == "FUTURE" else "current_period")
    settings = {
        "RELATIVE_BASE": t_ref.replace(tzinfo=None),
        "PREFER_DATES_FROM": prefer,
        "RETURN_AS_TIMEZONE_AWARE": False,
    }
    candidates = [text]
    stripped = re.sub(r"^(?:on|in|at|by|around|during)\s+", "", text, flags=re.IGNORECASE).strip()
    if stripped and stripped != text:
        candidates.append(stripped)

    parsed: datetime | None = None
    for candidate in candidates:
        parsed = dateparser.parse(candidate, languages=["en"], settings=settings)
        if parsed is not None:
            break
    if parsed is None:
        return None

    parsed_utc = _ensure_utc(parsed)
    has_explicit_time = bool(re.search(r"\b\d{1,2}:\d{2}\b|\b(?:am|pm)\b", text, re.IGNORECASE))
    if not has_explicit_time and parsed_utc.hour == 0 and parsed_utc.minute == 0 and parsed_utc.second == 0:
        return TimeInterval(parsed_utc, parsed_utc + timedelta(days=1)), "DAY", "dateparser"
    return TimeInterval(parsed_utc, parsed_utc + timedelta(hours=1)), "EXACT", "dateparser"


def _parse_single_span(
    text: str,
    t_ref: datetime,
    tense: str,
) -> tuple[TimeInterval, str, str] | None:
    cleaned = text.strip()
    if not cleaned:
        return None

    iso_dt = _ISO_DATETIME_RE.match(cleaned)
    if iso_dt:
        parsed_dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00").replace("z", "+00:00"))
        start = _ensure_utc(parsed_dt)
        return TimeInterval(start, start + timedelta(hours=1)), "EXACT", "iso_datetime"

    iso_date = _ISO_DATE_RE.match(cleaned)
    if iso_date:
        y, m, d = int(iso_date.group(1)), int(iso_date.group(2)), int(iso_date.group(3))
        start = datetime(y, m, d, tzinfo=timezone.utc)
        return TimeInterval(start, start + timedelta(days=1)), "DAY", "iso_date"

    iso_ym = _ISO_YEAR_MONTH_RE.match(cleaned)
    if iso_ym:
        y, m = int(iso_ym.group(1)), int(iso_ym.group(2))
        if 1 <= m <= 12:
            return _month_bounds(y, m), "MONTH", "iso_year_month"

    quarter = _QUARTER_RE.match(cleaned)
    if quarter:
        y_str = quarter.group(1) or quarter.group(3)
        q = int(quarter.group(2))
        start_month = (q - 1) * 3 + 1
        year = int(y_str) if y_str else _infer_year_for_month(start_month, t_ref, tense, None)
        start = datetime(year, start_month, 1, tzinfo=timezone.utc)
        end_y, end_m = _add_months(year, start_month, 3)
        end = datetime(end_y, end_m, 1, tzinfo=timezone.utc)
        return TimeInterval(start, end), "QUARTER", "quarter_rule"

    year_only = _YEAR_RE.match(cleaned)
    if year_only:
        y = int(year_only.group(1))
        if 1 <= y <= 9999:
            return (
                TimeInterval(datetime(y, 1, 1, tzinfo=timezone.utc), datetime(y + 1, 1, 1, tzinfo=timezone.utc)),
                "YEAR",
                "year_rule",
            )

    low = cleaned.lower()
    ref_day = _day_start(t_ref)
    day_offsets = {
        "day before yesterday": -2,
        "yesterday": -1,
        "today": 0,
        "tomorrow": 1,
        "day after tomorrow": 2,
    }
    if low in day_offsets:
        target = ref_day + timedelta(days=day_offsets[low])
        return TimeInterval(target, target + timedelta(days=1)), "DAY", "relative_day"

    rel_offset = _REL_OFFSET_RE.match(cleaned)
    if rel_offset:
        amount = int(rel_offset.group(1))
        unit = rel_offset.group(2).lower()
        direction_word = (rel_offset.group(3) or "").lower()
        if direction_word == "ago":
            sign = -1
        elif direction_word in {"from now", "later"} or low.startswith("in "):
            sign = 1
        else:
            sign = -1 if tense == "PAST" else 1
        delta_n = sign * amount

        if unit in {"second", "minute", "hour"}:
            td = timedelta(**{f"{unit}s": delta_n})
            start = t_ref + td
            return TimeInterval(start, start + timedelta(hours=1)), "EXACT", "relative_offset"
        if unit == "day":
            start = ref_day + timedelta(days=delta_n)
            return TimeInterval(start, start + timedelta(days=1)), "DAY", "relative_offset"
        if unit == "week":
            start = ref_day + timedelta(weeks=delta_n)
            return TimeInterval(start, start + timedelta(days=1)), "DAY", "relative_offset"
        if unit == "month":
            ny, nm = _add_months(t_ref.year, t_ref.month, delta_n)
            start = _safe_date(ny, nm, t_ref.day)
            return TimeInterval(start, start + timedelta(days=1)), "DAY", "relative_offset"
        if unit == "year":
            start = _safe_date(t_ref.year + delta_n, t_ref.month, t_ref.day)
            return TimeInterval(start, start + timedelta(days=1)), "DAY", "relative_offset"

    rel_period = _REL_PERIOD_RE.match(cleaned)
    if rel_period:
        qual = rel_period.group(1).lower()
        unit = rel_period.group(2).lower()
        step = -1 if qual in {"last", "past"} else (1 if qual in {"next", "coming"} else 0)
        if unit == "week":
            cur_monday = ref_day - timedelta(days=ref_day.weekday())
            start = cur_monday + timedelta(weeks=step)
            return TimeInterval(start, start + timedelta(days=7)), "WEEK", "relative_period"
        if unit == "month":
            ny, nm = _add_months(t_ref.year, t_ref.month, step)
            return _month_bounds(ny, nm), "MONTH", "relative_period"
        if unit == "year":
            ny = t_ref.year + step
            return (
                TimeInterval(datetime(ny, 1, 1, tzinfo=timezone.utc), datetime(ny + 1, 1, 1, tzinfo=timezone.utc)),
                "YEAR",
                "relative_period",
            )

    month_only = _MONTH_ONLY_RE.match(cleaned)
    if month_only:
        qual = month_only.group(1)
        month = _MONTH_NAMES[month_only.group(2).lower()]
        year = int(month_only.group(3)) if month_only.group(3) else _infer_year_for_month(month, t_ref, tense, qual)
        return _month_bounds(year, month), "MONTH", "month_rule"

    md_match = _MONTH_DAY_RE.match(cleaned) or _DAY_MONTH_RE.match(cleaned)
    if md_match:
        if md_match.re is _MONTH_DAY_RE:
            month = _MONTH_NAMES[md_match.group(1).lower()]
            day = int(md_match.group(2))
        else:
            day = int(md_match.group(1))
            month = _MONTH_NAMES[md_match.group(2).lower()]
        year_raw = md_match.group(3)
        time_raw = md_match.group(4)
        year = int(year_raw) if year_raw else _infer_year_for_month_day(month, day, t_ref, tense)
        max_day = calendar.monthrange(year, month)[1]
        if 1 <= day <= max_day:
            if time_raw:
                time_parts = _parse_time_parts(time_raw)
                if time_parts is not None:
                    h, m, s = time_parts
                    start = datetime(year, month, day, h, m, s, tzinfo=timezone.utc)
                    return TimeInterval(start, start + timedelta(hours=1)), "EXACT", "month_day_time"
            start = datetime(year, month, day, tzinfo=timezone.utc)
            return TimeInterval(start, start + timedelta(days=1)), "DAY", "month_day"

    wd_match = _WEEKDAY_RE.match(cleaned)
    if wd_match:
        qual = wd_match.group(1)
        wd_name = wd_match.group(2)
        time_raw = wd_match.group(3)
        day_dt = _resolve_weekday(wd_name, t_ref, tense, qual)
        if time_raw:
            time_parts = _parse_time_parts(time_raw)
            if time_parts is not None:
                h, m, s = time_parts
                start = day_dt.replace(hour=h, minute=m, second=s)
                return TimeInterval(start, start + timedelta(hours=1)), "EXACT", "weekday_time"
        return TimeInterval(day_dt, day_dt + timedelta(days=1)), "DAY", "weekday_rule"

    time_only = _parse_time_parts(cleaned)
    if time_only is not None:
        h, m, s = time_only
        start = ref_day.replace(hour=h, minute=m, second=s)
        if tense == "FUTURE" and start < t_ref:
            start += timedelta(days=1)
        elif tense == "PAST" and start > t_ref:
            start -= timedelta(days=1)
        return TimeInterval(start, start + timedelta(hours=1)), "EXACT", "time_of_day"

    return _dateparser_fallback(cleaned, t_ref, tense)


def _parse_compound_expression(
    cleaned: str,
    t_ref: datetime,
    tense: str,
) -> tuple[TimeInterval, str, str] | None:
    range_match = _RANGE_FROM_TO_RE.match(cleaned) or _RANGE_PLAIN_RE.match(cleaned)
    if range_match:
        left_raw, right_raw = range_match.group(1).strip(), range_match.group(2).strip()
        left_parsed = _parse_single_span(left_raw, t_ref, tense)
        if left_parsed is not None:
            left_iv, left_gran, _ = left_parsed
            right_parsed: tuple[TimeInterval, str, str] | None = None
            if re.fullmatch(r"\d{1,2}(?:st|nd|rd|th)?", right_raw, re.IGNORECASE):
                day_num = int(re.sub(r"\D", "", right_raw))
                max_day = calendar.monthrange(left_iv.start.year, left_iv.start.month)[1]
                if 1 <= day_num <= max_day:
                    r_start = datetime(
                        left_iv.start.year,
                        left_iv.start.month,
                        day_num,
                        tzinfo=timezone.utc,
                    )
                    right_parsed = (TimeInterval(r_start, r_start + timedelta(days=1)), "DAY", "range_day")
            if right_parsed is None:
                right_parsed = _parse_single_span(right_raw, t_ref, tense)

            # Propagate an explicit year on the right endpoint back to a yearless left endpoint.
            if right_parsed is not None:
                right_year_match = re.search(r"\b(\d{4})\b", right_raw)
                if right_year_match and not re.search(r"\b\d{4}\b", left_raw):
                    explicit_year = right_year_match.group(1)
                    reanchored_left = _parse_single_span(f"{left_raw} {explicit_year}", t_ref, tense)
                    if reanchored_left is not None:
                        left_iv, left_gran, _ = reanchored_left

                right_iv, right_gran, _ = right_parsed
                start_dt = left_iv.start
                if right_gran in {"DAY", "WEEK", "MONTH", "QUARTER", "YEAR"} and right_iv.end is not None:
                    end_dt = right_iv.end
                else:
                    end_dt = right_iv.start

                # Wrap end across year boundary when month/day omits year (e.g. Dec 28 to Jan 3).
                if end_dt < start_dt and not re.search(r"\b\d{4}\b", right_raw):
                    try:
                        end_dt = end_dt.replace(year=end_dt.year + 1)
                    except ValueError:
                        end_dt = _safe_date(end_dt.year + 1, end_dt.month, end_dt.day)

                if end_dt >= start_dt:
                    return TimeInterval(start_dt, end_dt), "RANGE", "explicit_range"

    open_start = _OPEN_START_RE.match(cleaned)
    if open_start:
        kw = open_start.group(1).lower()
        target = open_start.group(2).strip()
        parsed = _parse_single_span(target, t_ref, tense)
        if parsed is not None:
            target_iv, _, _ = parsed
            start_dt = target_iv.end if (kw == "after" and target_iv.end is not None) else target_iv.start
            return TimeInterval(start_dt, None), "OPEN", "open_start"

    open_end = _OPEN_END_RE.match(cleaned)
    if open_end:
        kw = open_end.group(1).lower()
        target = open_end.group(2).strip()
        sub_tense = "FUTURE" if tense == "PRESENT" and kw in {"until", "till", "up to", "through", "thru", "by"} else tense
        parsed = _parse_single_span(target, t_ref, sub_tense)
        if parsed is not None:
            target_iv, _, _ = parsed
            if kw == "before":
                end_dt = target_iv.start
            else:
                end_dt = target_iv.end if target_iv.end is not None else target_iv.start
            start_dt = t_ref if end_dt > t_ref else min(target_iv.start, end_dt - timedelta(days=1))
            return TimeInterval(start_dt, end_dt), "RANGE", "open_end"

    return None


def _is_low_tier(authority_tier: AuthorityTier | str | None) -> tuple[bool, str]:
    if authority_tier is None:
        return False, ""
    tier_str = authority_tier.value if isinstance(authority_tier, AuthorityTier) else str(authority_tier).strip()
    is_low = tier_str in _LOW_TIERS or tier_str.startswith(("T3", "T4"))
    return is_low, tier_str


def _apply_plausibility_clamp(
    interval: TimeInterval,
    t_ref: datetime,
    tense: str,
    authority_tier: AuthorityTier | str | None,
    max_backdate_days: int,
    max_future_days: int,
    low_tier_max_backdate_days: int,
) -> tuple[TimeInterval, bool, str | None, bool, float]:
    min_allowed = t_ref - timedelta(days=max_backdate_days)
    max_allowed = t_ref + timedelta(days=max_future_days)

    clamped_interval = interval
    plausibility_anomaly = False
    reasons: list[str] = []
    clamped = False
    boost = 0.0

    if interval.start < min_allowed:
        plausibility_anomaly = True
        clamped = True
        boost = max(boost, 0.35)
        reasons.append(f"start exceeds max backdate window ({max_backdate_days}d)")
        new_end = interval.end
        if new_end is not None and new_end <= min_allowed:
            new_end = min_allowed + timedelta(days=1)
        elif new_end is not None and new_end > max_allowed:
            new_end = max_allowed
        clamped_interval = TimeInterval(min_allowed, new_end)
    elif interval.start > max_allowed:
        plausibility_anomaly = True
        clamped = True
        boost = max(boost, 0.35)
        reasons.append(f"start exceeds max future window ({max_future_days}d)")
        new_end = None if interval.end is None else max(max_allowed + timedelta(days=1), min(interval.end, max_allowed + timedelta(days=365)))
        clamped_interval = TimeInterval(max_allowed, new_end)

    is_low, tier_str = _is_low_tier(authority_tier)
    if is_low:
        age = t_ref - interval.start
        if age > timedelta(days=low_tier_max_backdate_days):
            plausibility_anomaly = True
            boost = max(boost, 0.40)
            reasons.append(
                f"low-tier ({tier_str}) backdated claim by {age.days}d exceeds {low_tier_max_backdate_days}d limit"
            )

    if tense == "PAST" and interval.start > t_ref + timedelta(days=1):
        plausibility_anomaly = True
        boost = max(boost, 0.25)
        reasons.append("past-tense expression resolved to future timestamp")
    elif tense == "FUTURE" and interval.end is not None and interval.end <= t_ref - timedelta(days=1):
        plausibility_anomaly = True
        boost = max(boost, 0.25)
        reasons.append("future-tense expression resolved to past interval")

    reason_text = "; ".join(reasons) if reasons else None
    return clamped_interval, plausibility_anomaly, reason_text, clamped, boost


def resolve_temporal_expression(
    expr: str,
    t_ref: datetime,
    tense: str = "PRESENT",
    *,
    authority_tier: AuthorityTier | str | None = None,
    max_backdate_days: int = 3650,
    max_future_days: int = 1825,
    low_tier_max_backdate_days: int = 90,
) -> TemporalParseResult:
    """Deterministically anchor a temporal expression against t_ref with plausibility checks."""
    ref_utc = _ensure_utc(t_ref)
    tense_norm = tense.strip().upper()
    if tense_norm not in {"PAST", "PRESENT", "FUTURE"}:
        tense_norm = "PRESENT"

    normalized = " ".join((expr or "").strip().split())
    low = normalized.lower()

    if low in _PRESENT_MARKERS:
        return TemporalParseResult(
            interval=TimeInterval(ref_utc, None),
            raw_expr=expr,
            normalized_expr=normalized,
            granularity="OPEN",
            ambiguous=False,
            uncertainty_boost=0.0,
            resolution_method="default_t_ref",
            confidence=1.0,
        )

    if low in _VAGUE_PAST_MARKERS:
        return TemporalParseResult(
            interval=TimeInterval(ref_utc - timedelta(days=30), ref_utc),
            raw_expr=expr,
            normalized_expr=normalized,
            granularity="AMBIGUOUS",
            ambiguous=True,
            uncertainty_boost=0.30,
            resolution_method="vague_past_marker",
            confidence=0.40,
        )

    if low in _VAGUE_FUTURE_MARKERS:
        return TemporalParseResult(
            interval=TimeInterval(ref_utc, None),
            raw_expr=expr,
            normalized_expr=normalized,
            granularity="AMBIGUOUS",
            ambiguous=True,
            uncertainty_boost=0.30,
            resolution_method="vague_future_marker",
            confidence=0.40,
        )

    parsed = _parse_compound_expression(normalized, ref_utc, tense_norm)
    if parsed is None:
        parsed = _parse_single_span(normalized, ref_utc, tense_norm)

    if parsed is None:
        return TemporalParseResult(
            interval=TimeInterval(ref_utc, None),
            raw_expr=expr,
            normalized_expr=normalized,
            granularity="AMBIGUOUS",
            ambiguous=True,
            uncertainty_boost=0.25,
            resolution_method="ambiguous_fallback",
            confidence=0.40,
        )

    raw_interval, granularity, method = parsed
    clamped_interval, anomaly, reason, clamped, boost = _apply_plausibility_clamp(
        raw_interval,
        ref_utc,
        tense_norm,
        authority_tier,
        max_backdate_days,
        max_future_days,
        low_tier_max_backdate_days,
    )
    confidence = max(0.15, round(1.0 - boost, 4))

    return TemporalParseResult(
        interval=clamped_interval,
        raw_expr=expr,
        normalized_expr=normalized,
        granularity=granularity,
        ambiguous=False,
        uncertainty_boost=boost,
        plausibility_anomaly=anomaly,
        plausibility_reason=reason,
        clamped=clamped,
        resolution_method=method,
        confidence=confidence,
    )
