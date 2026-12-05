"""Reference module ``vending_machine``: A coin-operated vending machine modelled as an explicit state. Drafted by
deepseek-ai/DeepSeek-V4-Pro-0813."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ModuleOrigin, ReferenceModule

_SOURCE = '''
"""A coin-operated vending machine modelled as an explicit state.

The machine sells three items:

    A --- 65 cents
    B --- 100 cents
    C --- 120 cents

It accepts only integer coins worth 5, 10 or 25 cents.  The machine keeps an
inserted credit and sells an item only when the credit equals the item price
exactly; it gives no change.

A machine state is a dict with exactly these keys:

    stock      -- dict mapping each of "A", "B", "C" to a non-negative int count
    credit     -- int, the number of cents inserted and not yet spent
    status     -- "idle" when credit is 0, otherwise "ready"
    message    -- str describing the last event
    returned   -- int, the amount returned by the most recent cancel, or 0

No function mutates its input state; every function returns a new state dict.
"""

PRICES = {"A": 65, "B": 100, "C": 120}
COINS = (5, 10, 25)
ITEMS = ("A", "B", "C")


def _check_count(value, name):
    """Raise TypeError or ValueError when value is not a valid stock count."""
    if type(value) is not int:
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} cannot be negative")


def new_machine(count_a, count_b, count_c):
    """Return a new machine state with the given stock counts.

    count_a, count_b and count_c are the starting counts for items A, B and C.
    Each must be an int exactly (bool is not accepted) and non-negative.  A
    non-int raises TypeError; a negative int raises ValueError.

    The returned state has credit 0, status "idle", message "ready" and
    returned 0.
    """
    _check_count(count_a, "count_a")
    _check_count(count_b, "count_b")
    _check_count(count_c, "count_c")
    stock = {"A": count_a, "B": count_b, "C": count_c}
    return {
        "stock": stock,
        "credit": 0,
        "status": "idle",
        "message": "ready",
        "returned": 0,
    }


def insert_coin(state, coin):
    """Return the state after inserting a coin.

    coin must be an int exactly (bool is not accepted); any other type raises
    TypeError.  The accepted coin values are 5, 10 and 25 cents.

    If coin is accepted, the new credit is the old credit plus coin, status is
    "ready", message is "credit <new credit>" and returned is set to 0.  If
    coin is any other int, the coin is rejected without raising: the returned
    state has message "bad coin" and returned 0, while credit, status and stock
    are unchanged.

    The input state is not modified.
    """
    if type(coin) is not int:
        raise TypeError("coin must be an int")
    if coin in COINS:
        credit = state["credit"] + coin
        return {
            **state,
            "credit": credit,
            "status": "ready",
            "message": f"credit {credit}",
            "returned": 0,
        }
    return {**state, "message": "bad coin", "returned": 0}


def select_item(state, item):
    """Return the state after attempting to vend item.

    item must be exactly one of the strings "A", "B" or "C"; any other value,
    including a non-string, raises ValueError.

    The machine checks conditions in this order:

      * If stock[item] is 0, it returns a state with message "sold out";
        credit and stock are unchanged.
      * If credit is less than the item price, it returns a state with message
        "need N more", where N is the difference price - credit.
      * If credit is greater than the item price, it returns a state with
        message "exact change only"; the machine gives no change.
      * Otherwise credit equals the price and stock[item] is positive.  The
        returned state has stock[item] reduced by one, credit 0, status
        "idle", message "vended X" and returned 0.

    On every non-vend outcome returned is 0 and status is left at its previous
    value.  The input state is not modified.
    """
    if type(item) is not str or item not in PRICES:
        raise ValueError(f"unknown item {item!r}")
    stock = state["stock"]
    credit = state["credit"]
    price = PRICES[item]

    if stock[item] == 0:
        return {**state, "message": "sold out", "returned": 0}
    if credit < price:
        return {**state, "message": f"need {price - credit} more", "returned": 0}
    if credit > price:
        return {**state, "message": "exact change only", "returned": 0}

    new_stock = dict(stock)
    new_stock[item] -= 1
    return {
        **state,
        "stock": new_stock,
        "credit": 0,
        "status": "idle",
        "message": f"vended {item}",
        "returned": 0,
    }


def cancel(state):
    """Return the state after the cancellation lever is pulled.

    The machine returns all currently inserted credit.  In the returned state
    credit is 0, status is "idle", message is "returned N" where N is the old
    credit, and returned is set to N.  Stock and all other fields are
    unchanged.

    No exception is raised.
    """
    credit = state["credit"]
    return {
        **state,
        "credit": 0,
        "status": "idle",
        "message": f"returned {credit}",
        "returned": credit,
    }


def summarise(state):
    """Return a small summary of the machine.

    The result is a dict with three keys:

        "credit"      -- the current credit
        "stock_value" -- the total retail value of all remaining stock, as
                         count_a * 65 + count_b * 100 + count_c * 120
        "counts"      -- a copy of the stock mapping: {"A": n_a, "B": n_b,
                         "C": n_c}

    No exception is raised.
    """
    stock = state["stock"]
    return {
        "credit": state["credit"],
        "stock_value": sum(stock[item] * PRICES[item] for item in ITEMS),
        "counts": {"A": stock["A"], "B": stock["B"], "C": stock["C"]},
    }
'''


_PRICES = {"A": 65, "B": 100, "C": 120}


_ITEMS = ("A", "B", "C")


_COINS = (5, 10, 25)


def _stock(rng: random.Random):
    return {item: rng.randint(0, 3) for item in _ITEMS}


def _credit(rng: random.Random):
    return rng.randrange(0, 61) * 5


def _state(rng: random.Random, stock=None, credit=None):
    if stock is None:
        stock = _stock(rng)
    if credit is None:
        credit = _credit(rng)
    return {
        "stock": stock,
        "credit": credit,
        "status": "idle" if credit == 0 else "ready",
        "message": rng.choice(("ready", "credit 5", "vended A", "sold out")),
        "returned": 0,
    }


def _draw_new_machine(rng: random.Random, bad: bool):
    def count():
        if bad and rng.random() < 0.7:
            return rng.choice([-1, -5, 1.5, "2", True])
        return rng.randint(0, 3)

    return (count(), count(), count())


def _draw_insert_coin(rng: random.Random, bad: bool):
    state = _state(rng)
    if bad and rng.random() < 0.7:
        coin = rng.choice([1.5, "5", None, True, -1])
    elif bad:
        coin = rng.choice([0, 1, 3, 7, 50, -5])
    else:
        coin = rng.choice((5, 10, 25))
    return (state, coin)


def _draw_select_item(rng: random.Random, bad: bool):
    if bad:
        return (_state(rng), rng.choice(["X", "a", "", 1, None]))

    item = rng.choice(_ITEMS)
    price = _PRICES[item]
    branch = rng.choice(["sold_out", "need", "exact", "high"])

    if branch == "sold_out":
        stock = _stock(rng)
        stock[item] = 0
        state = _state(rng, stock=stock)
    elif branch == "need":
        stock = _stock(rng)
        if stock[item] == 0:
            stock[item] = 1
        credit = rng.randrange(0, price // 5) * 5
        state = _state(rng, stock=stock, credit=credit)
    elif branch == "exact":
        stock = _stock(rng)
        if stock[item] == 0:
            stock[item] = 1
        state = _state(rng, stock=stock, credit=price)
    else:
        stock = _stock(rng)
        if stock[item] == 0:
            stock[item] = 1
        credit = price + 5 * rng.randint(1, 8)
        state = _state(rng, stock=stock, credit=credit)

    return (state, item)


def _draw_cancel(rng: random.Random, bad: bool):
    credit = rng.choice([0, 5, 30, 65, 120, _credit(rng)])
    return (_state(rng, credit=credit),)


def _draw_summarise(rng: random.Random, bad: bool):
    return (_state(rng),)


_DRAWERS = {
    "new_machine": _draw_new_machine,
    "insert_coin": _draw_insert_coin,
    "select_item": _draw_select_item,
    "cancel": _draw_cancel,
    "summarise": _draw_summarise,
}


def _draw_case(rng: random.Random) -> Any:
    function = rng.choice(tuple(_DRAWERS))
    bad = rng.random() < 0.16
    return (function, _DRAWERS[function](rng, bad))


MODULE = ReferenceModule(
    name="vending_machine",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("new_machine", (-1, 0, 0)),
        ("new_machine", (True, 0, 0)),
        (
            "insert_coin",
            (
                {"stock": {"A": 1, "B": 0, "C": 0}, "credit": 0, "status": "idle", "message": "ready", "returned": 0},
                25,
            ),
        ),
        (
            "insert_coin",
            ({"stock": {"A": 1, "B": 0, "C": 0}, "credit": 0, "status": "idle", "message": "ready", "returned": 0}, 1),
        ),
        (
            "select_item",
            (
                {
                    "stock": {"A": 0, "B": 1, "C": 1},
                    "credit": 65,
                    "status": "ready",
                    "message": "ready",
                    "returned": 0,
                },
                "A",
            ),
        ),
        (
            "select_item",
            (
                {
                    "stock": {"A": 1, "B": 1, "C": 1},
                    "credit": 60,
                    "status": "ready",
                    "message": "ready",
                    "returned": 0,
                },
                "A",
            ),
        ),
        (
            "select_item",
            (
                {
                    "stock": {"A": 1, "B": 1, "C": 1},
                    "credit": 65,
                    "status": "ready",
                    "message": "ready",
                    "returned": 0,
                },
                "A",
            ),
        ),
        (
            "select_item",
            (
                {
                    "stock": {"A": 1, "B": 1, "C": 1},
                    "credit": 70,
                    "status": "ready",
                    "message": "ready",
                    "returned": 0,
                },
                "A",
            ),
        ),
        (
            "select_item",
            (
                {
                    "stock": {"A": 1, "B": 1, "C": 1},
                    "credit": 65,
                    "status": "ready",
                    "message": "ready",
                    "returned": 0,
                },
                "X",
            ),
        ),
        (
            "cancel",
            ({"stock": {"A": 1, "B": 1, "C": 1}, "credit": 45, "status": "ready", "message": "ready", "returned": 0},),
        ),
        (
            "insert_coin",
            (
                {"stock": {"A": 1, "B": 1, "C": 1}, "credit": 0, "status": "idle", "message": "ready", "returned": 0},
                "5",
            ),
        ),
        (
            "summarise",
            ({"stock": {"A": 1, "B": 2, "C": 0}, "credit": 25, "status": "ready", "message": "ready", "returned": 0},),
        ),
    ),
    split="train",
    origin=ModuleOrigin(
        service="api.tokenfactory.nebius.com",
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        rewrite_model="moonshotai/Kimi-K3.1-Pro",
    ),
)
