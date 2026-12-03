"""The ``inventory`` reference module: stock kept in lots with unit costs, reserved for orders and shipped FIFO."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule, reference_member

_SOURCE = '''
"""Stock kept in lots with unit costs, and quantities reserved for orders.

An item is named by a string SKU. It becomes known when it is first received and stays known when its stock runs
out; an item never received is unknown. The stock of an item is a queue of lots, oldest first: a lot is a number of
units received together at one unit cost, an int number of cents. Units leave the stock first-in first-out: the
oldest lot is drawn down first, and a lot left with 0 units is removed from the queue.

An order is named by a string id. It holds reservations: for each item, a number of units set aside for it. Reserved
units stay in the stock until they are shipped. An order exists while it holds at least one unit of some item: a
holding that drops to 0 is removed, and an order left holding nothing is forgotten (it can hold units again later).

For an item: on hand is the number of units in its lots; reserved is the sum of the units every order holds of it;
available is on hand minus reserved. The cost of a set of units is the sum, over the lots they come from, of units
taken from the lot times the lot's unit cost.

Quantities are ints. A method that raises leaves the inventory unchanged. When several checks of a method fail, the
first one in the order the method lists decides the exception.
"""


class Inventory:
    """An inventory with no item and no order."""

    def __init__(self):
        self._lots = {}
        self._orders = {}

    def receive(self, sku, quantity, unit_cost):
        """Add `quantity` units of `sku` at `unit_cost` cents each, making the item known if it was not.

        The units join the newest lot of the item when that lot has the same unit cost; otherwise (or when the
        item has no lot) they form a new lot at the end of the queue.
        Checks: quantity below 1, or unit_cost below 0, raises ValueError.
        Returns the on-hand quantity of `sku` after the call.
        """
        if quantity < 1 or unit_cost < 0:
            raise ValueError("quantity must be at least 1 and unit_cost at least 0")
        lots = self._lots.setdefault(sku, [])
        if lots and lots[-1][1] == unit_cost:
            lots[-1][0] += quantity
        else:
            lots.append([quantity, unit_cost])
        return self._on_hand(sku)

    def reserve(self, order_id, sku, quantity):
        """Set aside `quantity` units of `sku` for `order_id`, adding to what the order already holds of it.

        Checks, in order: quantity below 1 raises ValueError; an unknown sku raises KeyError; quantity above the
        available quantity of `sku` raises ValueError (reserving exactly the available quantity is allowed).
        Returns the number of units of `sku` the order holds after the call.
        """
        if quantity < 1:
            raise ValueError("quantity must be at least 1")
        self._require_lots(sku)
        if quantity > self._available(sku):
            raise ValueError(f"only {self._available(sku)} units of {sku!r} are available")
        holdings = self._orders.setdefault(order_id, {})
        holdings[sku] = holdings.get(sku, 0) + quantity
        return holdings[sku]

    def release(self, order_id, sku, quantity):
        """Give back `quantity` of the units of `sku` that `order_id` holds, so that they are available again.

        Checks, in order: quantity below 1 raises ValueError; an order that holds no unit of `sku` (an order that
        does not exist included) raises KeyError; quantity above the units of `sku` the order holds raises
        ValueError.
        Returns the number of units of `sku` the order still holds (0 when the holding is removed).
        """
        if quantity < 1:
            raise ValueError("quantity must be at least 1")
        held = self._require_holding(order_id, sku)
        if quantity > held:
            raise ValueError(f"order {order_id!r} holds only {held} units of {sku!r}")
        return self._reduce_holding(order_id, sku, quantity)

    def ship(self, order_id, sku, quantity):
        """Ship `quantity` units of `sku` for `order_id`, taking them from the lots of `sku` first-in first-out.

        The order's holding of `sku` is reduced by `quantity`, and removed when `quantity` is at least the
        holding. Units shipped beyond the holding are taken from the available quantity of `sku`.
        Checks, in order: quantity below 1 raises ValueError; an order that holds no unit of `sku` raises
        KeyError; quantity minus the holding above the available quantity raises ValueError.
        Returns the cost of the units shipped.
        """
        if quantity < 1:
            raise ValueError("quantity must be at least 1")
        held = self._require_holding(order_id, sku)
        if quantity - held > self._available(sku):
            raise ValueError(f"not enough units of {sku!r} to ship {quantity}")
        self._reduce_holding(order_id, sku, min(quantity, held))
        return self._consume(sku, quantity)

    def write_off(self, sku, quantity):
        """Remove `quantity` lost units of `sku` from its lots, first-in first-out. Reserved units cannot be lost.

        Checks, in order: quantity below 1 raises ValueError; an unknown sku raises KeyError; quantity above the
        available quantity of `sku` raises ValueError.
        Returns the cost of the units removed.
        """
        if quantity < 1:
            raise ValueError("quantity must be at least 1")
        self._require_lots(sku)
        if quantity > self._available(sku):
            raise ValueError(f"only {self._available(sku)} units of {sku!r} are available")
        return self._consume(sku, quantity)

    def status(self, sku):
        """The tuple (on_hand, reserved, available) of `sku`. An unknown sku raises KeyError."""
        self._require_lots(sku)
        return (self._on_hand(sku), self._reserved(sku), self._available(sku))

    def value(self, sku=None):
        """The cost of the units on hand, reserved units included: of `sku`, or of every item when sku is None.

        Returns 0 for an item out of stock, and for sku None when no item is known. An unknown sku raises
        KeyError.
        """
        if sku is None:
            return sum(units * cost for lots in self._lots.values() for units, cost in lots)
        return sum(units * cost for units, cost in self._require_lots(sku))

    def lots(self, sku):
        """The lots of `sku` oldest first, as a list of (units, unit_cost) tuples; [] when it is out of stock.

        An unknown sku raises KeyError.
        """
        return [(units, cost) for units, cost in self._require_lots(sku)]

    def order(self, order_id):
        """What `order_id` holds, as a list of (sku, units) tuples sorted by sku ascending.

        An order that does not exist (one that holds nothing) raises KeyError.
        """
        if order_id not in self._orders:
            raise KeyError(order_id)
        return sorted(self._orders[order_id].items())

    def _require_lots(self, sku):
        if sku not in self._lots:
            raise KeyError(sku)
        return self._lots[sku]

    def _require_holding(self, order_id, sku):
        holdings = self._orders.get(order_id, {})
        if sku not in holdings:
            raise KeyError((order_id, sku))
        return holdings[sku]

    def _on_hand(self, sku):
        return sum(units for units, _ in self._lots[sku])

    def _reserved(self, sku):
        return sum(holdings.get(sku, 0) for holdings in self._orders.values())

    def _available(self, sku):
        return self._on_hand(sku) - self._reserved(sku)

    def _reduce_holding(self, order_id, sku, quantity):
        holdings = self._orders[order_id]
        remaining = holdings[sku] - quantity
        if remaining > 0:
            holdings[sku] = remaining
            return remaining
        del holdings[sku]
        if not holdings:
            del self._orders[order_id]
        return 0

    def _consume(self, sku, quantity):
        lots = self._lots[sku]
        cost = 0
        while quantity > 0:
            lot = lots[0]
            taken = min(lot[0], quantity)
            lot[0] -= taken
            quantity -= taken
            cost += taken * lot[1]
            if lot[0] == 0:
                lots.pop(0)
        return cost
'''

_RUN_SOURCE = """
import copy


def run(mod, case):
    arguments, operations = case
    inventory = mod.Inventory(*arguments)
    results = []
    for name, *operands in operations:
        try:
            results.append(copy.deepcopy(getattr(inventory, name)(*copy.deepcopy(operands))))
        except Exception as error:
            results.append("!" + type(error).__name__)
    return results
"""

_SKUS = ("A", "B", "C")
_ORDERS = ("o1", "o2", "o3")
_COSTS = (100, 100, 120, 150, 0)
_OPERATIONS = ("receive", "reserve", "release", "ship", "write_off", "status", "value", "lots", "order")
_OPERATION_WEIGHTS = (2, 5, 6, 6, 2, 2, 1, 2, 5)
# Draws in which one operation is made to raise, and the shares of short and of long operation lists.
_ERROR_SHARE = 0.16
_SHORT_SHARE = 0.6


# A draw reads the state its operations reach from the reference itself.
_INVENTORY = reference_member(_SOURCE, "Inventory")


def _stock(inventory: Any) -> dict[str, int]:
    """The available quantity of each known item."""
    stock = {}
    for sku in _SKUS:
        try:
            stock[sku] = inventory.status(sku)[2]
        except KeyError:
            continue
    return stock


def _holdings(inventory: Any) -> dict[tuple[str, str], int]:
    """The units each order holds of each item, keyed by (order_id, sku)."""
    holdings = {}
    for order_id in _ORDERS:
        try:
            holdings.update({(order_id, sku): units for sku, units in inventory.order(order_id)})
        except KeyError:
            continue
    return holdings


def _draw_names(
    rng: random.Random, name: str, stock: dict[str, int], holdings: dict[tuple[str, str], int]
) -> tuple[str, str]:
    """The (order_id, sku) an operation acts on: most often names the state holds, since a random pair seldom
    names a holding or an item in stock and the draw would be refused."""
    order_id, sku = rng.choice(_ORDERS), rng.choice(_SKUS)
    if name == "receive" or rng.random() < 0.2:
        return order_id, sku
    if name in ("release", "ship", "order") and holdings:
        return rng.choice(list(holdings))
    in_stock = [known for known, available in stock.items() if available > 0]
    if name in ("reserve", "write_off") and in_stock:
        return order_id, rng.choice(in_stock)
    return order_id, rng.choice(list(stock)) if stock else sku


def _can_succeed(name: str, stock: dict[str, int], holdings: dict[tuple[str, str], int]) -> bool:
    if name in ("release", "ship", "order"):
        return bool(holdings)
    if name in ("reserve", "write_off"):
        return any(available > 0 for available in stock.values())
    return name in ("receive", "value") or bool(stock)


def _draw_operation(rng: random.Random, inventory: Any, faulty: bool) -> tuple:
    """One operation; a ``faulty`` one carries a defect (a bad quantity, an unknown name or too many units). Other
    operations come from those the state lets succeed, so that each takes a fair share of the kept draws."""
    stock, holdings = _stock(inventory), _holdings(inventory)
    weighted = [
        (name, weight)
        for name, weight in zip(_OPERATIONS, _OPERATION_WEIGHTS, strict=True)
        if faulty or _can_succeed(name, stock, holdings)
    ]
    names, weights = zip(*weighted, strict=True)
    name = rng.choices(names, weights=weights)[0]
    order_id, sku = _draw_names(rng, name, stock, holdings)
    defect = rng.choice(("quantity", "unknown", "excess")) if faulty else None
    if defect == "unknown":
        sku, order_id = rng.choice(((sku, "o9"), ("Z", order_id)))
    if name == "receive":
        if defect is None:
            return (name, sku, rng.randint(1, 6), rng.choice(_COSTS))
        return (name, sku, *rng.choice(((0, 100), (-2, 120), (3, -1))))
    if name in ("status", "lots", "order"):
        return (name, order_id) if name == "order" else (name, sku)
    if name == "value":
        return (name,) if rng.random() < 0.4 and defect is None else (name, sku)
    available = stock.get(sku, 0)
    held = holdings.get((order_id, sku), 0)
    limit = {"reserve": available, "write_off": available, "release": held, "ship": held + available}[name]
    if defect == "quantity":
        quantity = rng.choice((0, -1))
    elif defect == "excess":
        quantity = limit + 1
    else:
        quantity = rng.choice((1, 2, held, held, limit, limit, rng.randint(1, max(limit, 1))))
    return (name, sku, quantity) if name == "write_off" else (name, order_id, sku, quantity)


def _raises(inventory: Any, operation: tuple) -> bool:
    try:
        getattr(inventory, operation[0])(*operation[1:])
    except (KeyError, ValueError):
        return True
    return False


def _draw_case(rng: random.Random) -> Any:
    """Operations played on the reference as they are drawn: one that raises is kept only where the draw wants an
    error, which leaves the state unchanged, since a raising method changes nothing."""
    length = rng.randint(1, 5) if rng.random() < _SHORT_SHARE else rng.randint(6, 14)
    error_at = rng.randrange(length) if rng.random() < _ERROR_SHARE else None
    inventory = _INVENTORY()
    operations: list[tuple] = []
    while len(operations) < length:
        faulty = error_at is not None and len(operations) >= error_at
        operation = _draw_operation(rng, inventory, faulty)
        raised = _raises(inventory, operation)
        if raised and not faulty:
            continue
        operations.append(operation)
        if raised:
            error_at = None
    return ((), operations)


def _describe_case(case: Any) -> str:
    arguments, operations = case
    calls = [f"{name}({', '.join(repr(operand) for operand in operands)})" for name, *operands in operations]
    return f"Inventory({', '.join(repr(argument) for argument in arguments)}) then {', '.join(calls)}"


MODULE = ReferenceModule(
    name="inventory",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        (
            (),
            [("receive", "A", 3, 1), ("reserve", "o1", "A", 2), ("release", "o1", "A", 3), ("release", "o1", "A", 1)],
        ),
        ((), [("receive", "A", 2, 100), ("receive", "A", 3, 100), ("receive", "A", 1, 150), ("lots", "A")]),
        ((), [("receive", "A", 3, 100), ("receive", "A", 3, 150), ("write_off", "A", 4), ("lots", "A")]),
        ((), [("receive", "A", 2, 100), ("receive", "A", 2, 150), ("reserve", "o1", "A", 1), ("ship", "o1", "A", 3)]),
        ((), [("receive", "A", 2, 100), ("reserve", "o1", "A", 2), ("ship", "o1", "A", 3)]),
        ((), [("receive", "A", 2, 100), ("reserve", "o1", "A", 2), ("reserve", "o2", "A", 1)]),
        ((), [("receive", "B", 5, 120), ("reserve", "o1", "B", 3), ("release", "o1", "B", 3), ("order", "o1")]),
        ((), [("receive", "B", 4, 120), ("reserve", "o1", "B", 3), ("write_off", "B", 2), ("status", "B")]),
        ((), [("receive", "A", 1, 100), ("reserve", "o1", "A", 0), ("reserve", "o1", "Z", 1), ("value",)]),
        ((), [("receive", "A", 2, 100), ("ship", "o1", "A", 1), ("release", "o1", "A", 1), ("value", "A")]),
        ((), [("receive", "C", 1, 0), ("receive", "C", 2, 0), ("write_off", "C", 3), ("lots", "C"), ("status", "C")]),
    ),
    run_source=_RUN_SOURCE,
    describe_case=_describe_case,
    kind="class",
    split="train",
)
