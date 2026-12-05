"""Reference module ``stay_ledger``: Reservation-ledger arithmetic for short stays. Drafted by
deepseek-ai/DeepSeek-V4-Pro-0813."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ModuleOrigin, ReferenceModule

_SOURCE = '''
"""Reservation-ledger arithmetic for short stays.

Dates are triples ``(year, month, day)`` of exactly three ints. The Gregorian calendar is
used, with years from 1 to 9999 inclusive. Money amounts are integer cents. Weekend nights are
Friday and Saturday nights; all other nights are weekday nights.
"""

from datetime import date


def _is_leap(year):
    """Return True when year is a Gregorian leap year."""
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def _days_in_month(year, month):
    """Return the number of days in a month for a valid year and month."""
    if month == 2:
        return 29 if _is_leap(year) else 28
    return (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[month - 1]


def is_valid_date(value):
    """Return True exactly when value is a tuple ``(year, month, day)`` of three ints that
    are a valid Gregorian date.

    Each component must have type ``int``; ``bool`` is not accepted here as ``int``. ``year``
    must be from 1 to 9999 inclusive, ``month`` from 1 to 12 inclusive, and ``day`` must occur
    in that month in that year. Leap years follow the Gregorian rule: divisible by 4, except
    centuries not divisible by 400. Any other type of value, any other length, or any invalid
    component makes this return False; it does not raise.
    """
    if type(value) is not tuple or len(value) != 3:
        return False
    year, month, day = value
    if type(year) is not int or type(month) is not int or type(day) is not int:
        return False
    if not 1 <= year <= 9999:
        return False
    if not 1 <= month <= 12:
        return False
    return 1 <= day <= _days_in_month(year, month)


def _check_date_pair(check_in, check_out):
    """Raise ValueError unless both arguments are valid dates and check_out is later."""
    if not is_valid_date(check_in):
        raise ValueError(f"invalid check-in date: {check_in!r}")
    if not is_valid_date(check_out):
        raise ValueError(f"invalid check-out date: {check_out!r}")
    if date(*check_out) <= date(*check_in):
        raise ValueError("check-out must be later than check-in")


def _check_nonnegative_int(name, value):
    """Raise ValueError unless value is an int >= 0, rejecting bool."""
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative int")


def _percent_cents(cents, percent):
    """Return ``cents * percent / 100`` in cents, rounding half up."""
    return (cents * percent + 50) // 100


def nights(check_in, check_out):
    """Return the integer number of nights from ``check_in`` to ``check_out``.

    The stay contains one night for each midnight crossed while moving from ``check_in``
    inclusive to ``check_out`` exclusive. Thus ``nights((2024, 1, 15), (2024, 1, 16))`` is
    ``1``. Raises ValueError if either date is invalid, or if ``check_out`` is not later than
    ``check_in``.
    """
    _check_date_pair(check_in, check_out)
    return date(*check_out).toordinal() - date(*check_in).toordinal()


def nightly_costs(check_in, check_out, nightly_rate, weekend_multiplier_percent=125):
    """Return a list of the per-night costs, in integer cents, for the stay.

    The list has one entry for each night starting from ``check_in`` inclusive to
    ``check_out`` exclusive, in chronological order. A night is assigned to the date it starts.
    Friday and Saturday nights have a weekday ordinal of 4 and 5 respectively and cost
    ``(nightly_rate * weekend_multiplier_percent + 50) // 100`` cents. Every other night costs
    ``nightly_rate`` cents. For example a weekend multiplier of 125 makes a weekend night cost
    one and a quarter times the weekday rate, rounding half a cent up.

    ``nightly_rate`` must be an int >= 0 and ``weekend_multiplier_percent`` must be an int >= 0.
    Raises ValueError if either date is invalid, check-out is not later than check-in, or
    either numeric argument is negative or not an int.
    """
    _check_date_pair(check_in, check_out)
    _check_nonnegative_int("nightly_rate", nightly_rate)
    _check_nonnegative_int("weekend_multiplier_percent", weekend_multiplier_percent)

    start_ordinal = date(*check_in).toordinal()
    stop_ordinal = date(*check_out).toordinal()
    costs = []
    for ordinal in range(start_ordinal, stop_ordinal):
        current = date.fromordinal(ordinal)
        if current.weekday() in (4, 5):  # Friday and Saturday
            costs.append(_percent_cents(nightly_rate, weekend_multiplier_percent))
        else:
            costs.append(nightly_rate)
    return costs


def total_charge(check_in, check_out, nightly_rate,
                 weekend_multiplier_percent=125, discount_percent=0):
    """Return the total charge for a stay after a percentage discount.

    The pre-discount total is ``sum(nightly_costs(check_in, check_out, nightly_rate,
    weekend_multiplier_percent))``, with exactly the same date and rate rules as
    ``nightly_costs``. The discount is then ``(pre_discount_total * discount_percent + 50)
    // 100`` cents, so half a cent rounds up. ``discount_percent`` must be an int from 0 to
    100 inclusive; the returned amount is never negative because the discount cannot exceed
    100 percent. Raises ValueError for any failure documented by ``nightly_costs``, or when
    ``discount_percent`` is not an int in that range.
    """
    pre_discount = sum(nightly_costs(check_in, check_out, nightly_rate,
                                     weekend_multiplier_percent))
    if type(discount_percent) is not int or not 0 <= discount_percent <= 100:
        raise ValueError("discount_percent must be an int from 0 to 100 inclusive")
    discount = _percent_cents(pre_discount, discount_percent)
    return pre_discount - discount


def apply_voucher(total_cents, voucher):
    """Return ``total_cents`` after applying a named voucher.

    ``total_cents`` must be an int >= 0. Recognized voucher codes, case-sensitive, are:

      * ``"NONE"``: no discount; the amount is returned unchanged.
      * ``"STAY10"``: 10 percent off, with the discount capped at 5000 cents.
      * ``"SUMMER25"``: 25 percent off, with the discount capped at 12000 cents.

    A percentage discount is calculated before the cap, rounding half a cent up:
    ``(total_cents * percent + 50) // 100``. The returned amount is total_cents minus the
    final discount, and is never negative. Raises ValueError if ``total_cents`` is negative or
    not an int, or if ``voucher`` is any other string, including the empty string.
    """
    _check_nonnegative_int("total_cents", total_cents)

    if voucher == "NONE":
        return total_cents
    if voucher == "STAY10":
        discount = _percent_cents(total_cents, 10)
        if discount > 5000:
            discount = 5000
    elif voucher == "SUMMER25":
        discount = _percent_cents(total_cents, 25)
        if discount > 12000:
            discount = 12000
    else:
        raise ValueError(f"unknown voucher: {voucher!r}")
    return total_cents - discount
'''


_GREGORIAN_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _is_leap(y):
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


def _days_in_month(y, m):
    if m == 2:
        return 29 if _is_leap(y) else 28
    return _GREGORIAN_DAYS[m - 1]


def _valid_date(rng: random.Random):
    y = rng.randint(1900, 2100)
    m = rng.randint(1, 12)
    d = rng.randint(1, _days_in_month(y, m))
    return (y, m, d)


def _add_days(day, count):
    y, m, d = day
    for _ in range(count):
        if d < _days_in_month(y, m):
            d += 1
        else:
            d = 1
            if m == 12:
                y += 1
                m = 1
            else:
                m += 1
    return (y, m, d)


def _previous_date(day):
    y, m, d = day
    if d > 1:
        return (y, m, d - 1)
    if m > 1:
        return (y, m - 1, _days_in_month(y, m - 1))
    return (y - 1, 12, 31)


def _bad_date(rng: random.Random):
    return rng.choice(
        [
            "2024-01-01",
            [2024, 1, 1],
            None,
            (2024, 1),
            (2024, 1, 1, 1),
            (2024, 1, True),
            (0, 1, 1),
            (10000, 1, 1),
            (2024, 0, 1),
            (2024, 13, 1),
            (2024, 2, 30),
            (1900, 2, 29),
            (2023, 4, 31),
            (2024, "1", 1),
        ]
    )


def _draw_is_valid_date(rng: random.Random, bad: bool):
    if bad:
        return (_bad_date(rng),)
    if rng.random() < 0.1:
        return ((2000, 2, 29),)
    return (_valid_date(rng),)


def _draw_date_pair(rng: random.Random, bad: bool):
    if not bad:
        start = _valid_date(rng)
        end = _add_days(start, rng.randint(1, 120))
        return start, end

    start = _valid_date(rng)
    roll = rng.random()
    if roll < 0.35:
        return (_bad_date(rng), start)
    if roll < 0.6:
        return (start, _bad_date(rng))
    if roll < 0.8:
        return (start, start)
    return (start, _previous_date(start))


def _valid_rates(rng: random.Random):
    rate = rng.choice((0, 0, 100, 125, 10000, rng.randint(0, 2000)))
    multiplier = rng.choice((0, 100, 125, 130, 200, rng.randint(0, 250)))
    return rate, multiplier


def _draw_nightly_costs(rng: random.Random, bad: bool):
    if not bad:
        start, end = _draw_date_pair(rng, False)
        rate, multiplier = _valid_rates(rng)
        return (start, end, rate, multiplier)

    if rng.random() < 0.5:
        start, end = _draw_date_pair(rng, True)
        rate, multiplier = _valid_rates(rng)
    else:
        start, end = _draw_date_pair(rng, False)
        if rng.random() < 0.5:
            rate, multiplier = -1, 125
        else:
            rate, multiplier = 100, -1
    return (start, end, rate, multiplier)


def _draw_total_charge(rng: random.Random, bad: bool):
    base = list(_draw_nightly_costs(rng, bad))
    discount = rng.randint(0, 100) if not bad else rng.choice((-1, 101))
    base.append(discount)
    return tuple(base)


def _draw_apply_voucher(rng: random.Random, bad: bool):
    if bad:
        total = -1 if rng.random() < 0.5 else rng.randint(0, 200)
        code = rng.choice(("", "stay10", "STAY10 ", "SAVE", "SUMMER25x"))
        return (total, code)
    total = rng.randint(0, 50000)
    code = rng.choice(("NONE", "STAY10", "SUMMER25"))
    return (total, code)


_DRAWERS = {
    "is_valid_date": _draw_is_valid_date,
    "nights": lambda rng, bad: _draw_date_pair(rng, bad),
    "nightly_costs": _draw_nightly_costs,
    "total_charge": _draw_total_charge,
    "apply_voucher": _draw_apply_voucher,
}


def _draw_case(rng: random.Random) -> Any:
    function = rng.choice(tuple(_DRAWERS))
    bad = rng.random() < 0.16
    return (function, _DRAWERS[function](rng, bad))


MODULE = ReferenceModule(
    name="stay_ledger",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("is_valid_date", ((1900, 2, 29),)),
        ("is_valid_date", ((2000, 2, 29),)),
        ("nights", ((2024, 1, 31), (2024, 2, 2))),
        ("nights", ((2023, 12, 31), (2024, 1, 2))),
        ("nights", ((2024, 1, 1), (2024, 1, 1))),
        ("nightly_costs", ((2024, 2, 2), (2024, 2, 4), 100, 200)),
        ("total_charge", ((2024, 2, 2), (2024, 2, 4), 100, 125, 25)),
        ("apply_voucher", (10000, "SUMMER25")),
        ("apply_voucher", (30000, "STAY10")),
        ("nights", ((2024, 2, 30), (2024, 3, 1))),
        ("nightly_costs", ((2024, 2, 2), (2024, 2, 4), -1, 125)),
        ("total_charge", ((2024, 2, 2), (2024, 2, 4), 100, 125, 101)),
    ),
    split="train",
    origin=ModuleOrigin(
        service="api.tokenfactory.nebius.com",
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        rewrite_model="moonshotai/Kimi-K3.1-Pro",
    ),
)
