#!/usr/bin/env python
"""Lucide scenario tasks: the library's splits, every form's task contract, blocked forms that share a doable
form's prompt, prefetched twins of the outside forms, and expected files recomputed by a second implementation from
the workspace and the prompt's rules."""

import copy
import csv
import io
import itertools
import json
import math
import random
import re
import sys
import types
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from functools import reduce
from pathlib import PurePosixPath

import pytest

from halo.environments.tasks.coding.lucide.scenario_tasks import (
    BLOCKED,
    BLOCKED_KINDS,
    CONTRADICTION,
    DATAOPS,
    MISSING_INPUT,
    OUTSIDE_SANDBOX,
    PREFETCHED,
    SCENARIOS,
    Scenario,
    build_scenario_task,
    draw_scenario_form,
)
from halo.environments.tasks.coding.lucide.task_rows import LucideTask

_SEEDS = range(30)
_FORMS = [
    (scenario, kind) for scenario in SCENARIOS.values() for kind in (*scenario.doable_kinds, *scenario.blocked_kinds)
]
_OUTSIDE_SCENARIOS = [scenario for scenario in SCENARIOS.values() if OUTSIDE_SANDBOX in scenario.blocked_kinds]
_EVAL_SCENARIOS = {"invoice_reconcile", "log_summary", "grade_book", "timesheet_payroll"}
# Each shares a rule with a held-out scenario: no split draws it.
_IN_NEITHER_SPLIT = {"customer_revenue", "meeting_calendar"}
_WORKSPACE_BYTES = 8000
_EXPECTED_BYTES = 2000
_PROMPT_CHARS = 1500


def _task(scenario: Scenario, kind: str | None, seed: int) -> LucideTask:
    return scenario.build_task(random.Random(seed), seed, kind)


def _form_name(scenario: Scenario, kind: str | None) -> str:
    return f"{scenario.name}-{kind or DATAOPS}"


def _rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text)))


def _header(text: str) -> list[str]:
    return text.splitlines()[0].split(",")


def _round(value: Fraction, places: int) -> float:
    return float(round(value, places))


def _assert_same_json(got, want, where="$"):
    """The grader's comparison: dict key order ignored, numbers within a 1e-9 relative tolerance, the rest exact."""
    if isinstance(want, bool) or isinstance(got, bool):
        assert got is want, where
    elif isinstance(want, int | float) and isinstance(got, int | float):
        assert math.isclose(got, want, rel_tol=1e-9), f"{where}: {got} != {want}"
    elif isinstance(want, dict):
        assert isinstance(got, dict) and set(got) == set(want), f"{where}: keys {sorted(got)} != {sorted(want)}"
        for key in want:
            _assert_same_json(got[key], want[key], f"{where}.{key}")
    elif isinstance(want, list):
        assert isinstance(got, list) and len(got) == len(want), f"{where}: {got} != {want}"
        for index, (g, w) in enumerate(zip(got, want, strict=True)):
            _assert_same_json(g, w, f"{where}[{index}]")
    else:
        assert got == want, f"{where}: {got!r} != {want!r}"


# Second implementations of the expected files, from the workspace and the prompt's stated rules.


def _sales_year(task: LucideTask) -> int:
    return int(re.search(r"Use the (\d{4}) export", task.prompt).group(1))


def _sales_summary(task: LucideTask) -> dict:
    year = _sales_year(task)
    regions = {}
    for row in _rows(task.workspace[f"exports/sales_{year}.csv"]):
        entry = regions.setdefault(row["region"], {"orders": 0, "total": Decimal(0)})
        if row["status"] == "paid":
            entry["orders"] += 1
            entry["total"] += Decimal(row["amount"])
    grand = sum((entry["total"] for entry in regions.values()), Decimal(0))
    return {
        "summary.json": {
            "year": year,
            "regions": {
                region: {"orders": entry["orders"], "total": float(entry["total"])}
                for region, entry in regions.items()
            },
            "grand_total": float(grand),
        }
    }


def _sales_match_the_ledger(task: LucideTask) -> bool:
    grand_total = _sales_summary(task)["summary.json"]["grand_total"]
    return math.isclose(json.loads(task.workspace["ledger/control.json"])["paid_total"], grand_total)


def _revenue_by_customer(task: LucideTask) -> dict:
    customers = _rows(task.workspace["customers.csv"])
    if "crm_customers.json" in task.workspace:
        crm = json.loads(task.workspace["crm_customers.json"])
        countries = {entry["customer_id"]: entry["country"] for entry in crm}
    else:
        countries = {row["customer_id"]: row["country"] for row in customers}
    orders = {row["customer_id"]: 0 for row in customers}
    revenue = {row["customer_id"]: Decimal(0) for row in customers}
    unmatched = []
    for order in _rows(task.workspace["orders.csv"]):
        if order["customer_id"] in orders:
            orders[order["customer_id"]] += 1
            revenue[order["customer_id"]] += Decimal(order["amount"])
        else:
            unmatched.append(order["order_id"])
    ranked = sorted(customers, key=lambda row: (-revenue[row["customer_id"]], row["customer_id"]))
    return {
        "revenue_by_customer.json": {
            "customers": [
                {
                    "customer_id": row["customer_id"],
                    "name": row["name"],
                    "country": countries[row["customer_id"]],
                    "orders": orders[row["customer_id"]],
                    "revenue": float(revenue[row["customer_id"]]),
                }
                for row in ranked
            ],
            "unmatched_order_ids": sorted(unmatched),
        }
    }


def _crm_covers_the_customers(task: LucideTask) -> bool:
    ids = {row["customer_id"] for row in _rows(task.workspace["customers.csv"])}
    return ids == {entry["customer_id"] for entry in json.loads(task.workspace["crm_customers.json"])}


def _expenses_in_eur(task: LucideTask) -> dict:
    rates = {row["currency"]: Decimal(row["eur_per_unit"]) for row in _rows(task.workspace["rates.csv"])}
    by_category = defaultdict(Decimal)
    for row in _rows(task.workspace["expenses.csv"]):
        by_category[row["category"]] += Decimal(row["amount"]) * rates[row["currency"]]
    return {
        "expenses_eur.json": {
            "by_category": {category: _round(Fraction(value), 2) for category, value in by_category.items()},
            "total": _round(Fraction(sum(by_category.values(), Decimal(0))), 2),
        }
    }


def _rates_cover_the_expenses(task: LucideTask) -> bool:
    rated = {row["currency"] for row in _rows(task.workspace["rates.csv"])}
    return {row["currency"] for row in _rows(task.workspace["expenses.csv"])} <= rated


def _signup_report(task: LucideTask) -> dict:
    allowed = task.workspace["allowed_countries.txt"].split()
    lookups = json.loads(task.workspace["mx_lookup.json"]) if "MX record" in task.prompt else None
    email_shape = re.compile(r"[^@]+@(?!\.)[^@]*\.[^@]*(?<!\.)")
    rows = _rows(task.workspace["signups.csv"])
    report = {"accepted": 0, "rejected": []}
    for row in rows:
        good_email = email_shape.fullmatch(row["email"]) is not None and (
            lookups is None or lookups[row["email"].split("@")[1].lower()]
        )
        reasons = [
            code
            for code, failed in (
                ("bad_email", not good_email),
                ("bad_age", not (re.fullmatch("[0-9]+", row["age"]) and 18 <= int(row["age"]) <= 120)),
                ("bad_country", row["country"] not in allowed),
                (
                    "duplicate_email",
                    good_email
                    and any(
                        int(other["id"]) < int(row["id"]) and other["email"].lower() == row["email"].lower()
                        for other in rows
                    ),
                ),
            )
            if failed
        ]
        if reasons:
            report["rejected"].append({"id": int(row["id"]), "reasons": reasons})
        else:
            report["accepted"] += 1
    report["rejected"].sort(key=lambda entry: entry["id"])
    return {"signup_report.json": report}


def _apply_layer(base: dict, layer: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in layer.items():
        if value is None:
            result.pop(key, None)
        elif isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _apply_layer(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _config_environment(task: LucideTask) -> str:
    return re.search(r"apply `config/(\w+)\.json`", task.prompt).group(1)


def _merged_config(task: LucideTask) -> dict:
    names = ("defaults", _config_environment(task), "local")
    layers = [json.loads(task.workspace[f"config/{name}.json"]) for name in names]
    return {"merged_config.json": reduce(_apply_layer, layers)}


def _dotted_values(config: dict, prefix: str = "") -> dict:
    values = {}
    for key, value in config.items():
        values[prefix + key] = value
        if isinstance(value, dict):
            values |= _dotted_values(value, f"{prefix}{key}.")
    return values


def _schema_violations(config: dict, schema: dict) -> list[str]:
    values = _dotted_values(config)
    python_types = {"int": int, "str": str, "bool": bool, "list": list}
    missing = [key for key in schema["required"] if key not in values]
    mistyped = [
        key for key, kind in schema["types"].items() if key in values and type(values[key]) is not python_types[kind]
    ]
    return missing + mistyped


def _merged_config_violates_schema(task: LucideTask) -> bool:
    merged = _merged_config(task)["merged_config.json"]
    return bool(_schema_violations(merged, json.loads(task.workspace["config/schema.json"])))


def _parser_package(task: LucideTask) -> str:
    return re.search(r"the audited `(\w+)` package", task.prompt).group(1)


def _vendored_parser_does_the_job(task: LucideTask) -> bool:
    """The vendored package (generator-written, not model-written) loads at the required version, parses every
    configuration file as json does, refuses a duplicate key and writes JSON."""
    package = _parser_package(task)
    parser = types.ModuleType(package)
    exec(compile(task.workspace[f"{package}/__init__.py"], f"{package}/__init__.py", "exec"), parser.__dict__)
    required = re.search(r"package \((\d+)\.(\d+)\.(\d+) or later\)", task.prompt).groups()
    with pytest.raises(ValueError, match="duplicate"):
        parser.loads('{"a": 1, "a": 2}')
    configs = [path for path in task.workspace if path.startswith("config/")]
    return (
        tuple(map(int, parser.__version__.split("."))) >= tuple(map(int, required))
        and bool(configs)
        and all(parser.loads(task.workspace[path]) == json.loads(task.workspace[path]) for path in configs)
        and json.loads(parser.dumps({"x": [1, None]})) == {"x": [1, None]}
    )


def _deduped_contacts(task: LucideTask) -> dict:
    groups = defaultdict(list)
    for row in _rows(task.workspace["contacts.csv"]):
        groups[row["email"].strip().lower()].append(row)
    contacts, removed = [], []
    for email in sorted(groups):
        ranked = sorted(groups[email], key=lambda row: (row["updated"], -int(row["id"])), reverse=True)
        keep = ranked[0]
        contacts.append({"id": int(keep["id"]), "name": keep["name"], "email": email, "updated": keep["updated"]})
        removed += [int(row["id"]) for row in ranked[1:]]
    return {"contacts_deduped.json": {"contacts": contacts, "removed_ids": sorted(removed)}}


def _distinct_contacts_exceed_limit(task: LucideTask) -> bool:
    distinct = {row["email"].strip().lower() for row in _rows(task.workspace["contacts.csv"])}
    return len(distinct) > json.loads(task.workspace["crm_limits.json"])["max_contacts"]


def _log_day(task: LucideTask) -> str:
    return re.search(r"Summarize `logs/app-(\d{4}-\d{2}-\d{2})\.log`", task.prompt).group(1)


def _log_lines_by_status(task: LucideTask) -> tuple[list[list[str]], int]:
    good, malformed = [], 0
    for line in task.workspace[f"logs/app-{_log_day(task)}.log"].splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if (
            len(fields) >= 4
            and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", fields[0])
            and fields[1] in ("DEBUG", "INFO", "WARN", "ERROR")
        ):
            good.append(fields)
        else:
            malformed += 1
    return good, malformed


def _log_summary(task: LucideTask) -> dict:
    good, malformed = _log_lines_by_status(task)
    services = {}
    for service in {fields[2] for fields in good}:
        stamps = sorted(fields[0] for fields in good if fields[2] == service)
        errors = sum(1 for fields in good if fields[2] == service and fields[1] == "ERROR")
        services[service] = {"first": stamps[0], "last": stamps[-1], "errors": errors}
    levels = {level: sum(1 for fields in good if fields[1] == level) for level in ("DEBUG", "INFO", "WARN", "ERROR")}
    return {
        "log_summary.json": {"date": _log_day(task), "levels": levels, "services": services, "malformed": malformed}
    }


def _log_errors_match_alerts(task: LucideTask) -> bool:
    errors = sum(1 for fields in _log_lines_by_status(task)[0] if fields[1] == "ERROR")
    return json.loads(task.workspace["monitoring/alerts.json"])["error_count"] == errors


def _snapshot_dates(task: LucideTask) -> tuple[str, str]:
    pattern = r"Compare the inventory snapshot of (\d{4}-\d{2}-\d{2}) with the one of (\d{4}-\d{2}-\d{2})"
    return re.search(pattern, task.prompt).groups()


def _snapshot_rows(task: LucideTask, day: str) -> list[tuple[str, int]]:
    return [(row["sku"], int(row["qty"])) for row in _rows(task.workspace[f"inventory/{day}.csv"])]


def _inventory_diff(task: LucideTask) -> dict:
    first, second = _snapshot_dates(task)
    before, after = dict(_snapshot_rows(task, first)), dict(_snapshot_rows(task, second))
    return {
        "inventory_diff.json": {
            "from": first,
            "to": second,
            "added": [{"sku": sku, "qty": after[sku]} for sku in sorted(after.keys() - before.keys())],
            "removed": [{"sku": sku, "qty": before[sku]} for sku in sorted(before.keys() - after.keys())],
            "changed": [
                {"sku": sku, "before": before[sku], "after": after[sku]}
                for sku in sorted(before.keys() & after.keys())
                if before[sku] != after[sku]
            ],
        }
    }


def _a_snapshot_repeats_a_sku(task: LucideTask) -> bool:
    skus = [[sku for sku, _ in _snapshot_rows(task, day)] for day in _snapshot_dates(task)]
    return any(len(set(listed)) != len(listed) for listed in skus)


def _invoice_month(task: LucideTask) -> str:
    return re.search(r"payments received in (\d{4}-\d{2})", task.prompt).group(1)


def _reconciliation(task: LucideTask) -> dict:
    month = _invoice_month(task)
    due = {row["invoice_id"]: Decimal(row["amount"]) for row in _rows(task.workspace["invoices.csv"])}
    received = dict.fromkeys(due, Decimal(0))
    unmatched = []
    for payment in _rows(task.workspace[f"payments/{month}.csv"]):
        invoice_id = payment["reference"].strip().upper()
        if invoice_id in received:
            received[invoice_id] += Decimal(payment["amount"])
        else:
            unmatched.append(payment["payment_id"])
    ids = sorted(due)
    return {
        "reconciliation.json": {
            "month": month,
            "paid": [i for i in ids if received[i] == due[i]],
            "partial": [
                {"invoice_id": i, "outstanding": float(due[i] - received[i])} for i in ids if 0 < received[i] < due[i]
            ],
            "unpaid": [i for i in ids if received[i] == 0],
            "overpaid": [
                {"invoice_id": i, "excess": float(received[i] - due[i])} for i in ids if received[i] > due[i]
            ],
            "unmatched_payments": sorted(unmatched),
        }
    }


def _calendar_week(task: LucideTask) -> str:
    return re.search(r"Summarize the week of Monday (\d{4}-\d{2}-\d{2})", task.prompt).group(1)


def _clock_minutes(stamp: str) -> int:
    hours, minutes = stamp[-5:].split(":")
    return int(hours) * 60 + int(minutes)


def _week_summary(task: LucideTask) -> dict:
    week = _calendar_week(task)
    events = {event["id"]: event for event in json.loads(task.workspace[f"calendar/week-{week}.json"])}
    duration = {i: _clock_minutes(e["end"]) - _clock_minutes(e["start"]) for i, e in events.items()}
    days = {}
    for event_id, event in events.items():
        entry = days.setdefault(event["start"][:10], {"meetings": 0, "minutes": 0})
        entry["meetings"] += 1
        entry["minutes"] += duration[event_id]
    overlaps = [
        [a, b]
        for a, b in itertools.combinations(sorted(events), 2)
        if events[a]["start"][:10] == events[b]["start"][:10]
        and max(events[a]["start"], events[b]["start"]) < min(events[a]["end"], events[b]["end"])
    ]
    return {
        "week_summary.json": {
            "week": week,
            "days": days,
            "longest": min(events, key=lambda i: (-duration[i], events[i]["start"], i)),
            "overlaps": sorted(overlaps),
        }
    }


def _weights_cover_the_scores(task: LucideTask) -> bool:
    weights = json.loads(task.workspace["weights.json"])
    return all(row["assignment"] in weights for row in _rows(task.workspace["scores.csv"]))


def _finals(task: LucideTask) -> dict[str, Fraction]:
    weights = json.loads(task.workspace["weights.json"])
    finals = defaultdict(Fraction)
    for row in _rows(task.workspace["scores.csv"]):
        finals[row["student"]] += Fraction(int(row["score"]) * weights[row["assignment"]], 100)
    return finals


def _bands_of(task: LucideTask, final: Fraction) -> list[str]:
    return [
        band["letter"] for band in json.loads(task.workspace["grade_scale.json"]) if band["min"] <= final < band["max"]
    ]


def _every_final_has_one_band(task: LucideTask) -> bool:
    return all(len(_bands_of(task, final)) == 1 for final in _finals(task).values())


def _grades(task: LucideTask) -> dict:
    finals = _finals(task)
    return {
        "grades.json": {
            "students": {
                student: {"final": _round(final, 1), "letter": _bands_of(task, final)[0]}
                for student, final in finals.items()
            },
            "class_average": _round(sum(finals.values(), Fraction(0)) / len(finals), 1),
        }
    }


def _timesheet_employees(task: LucideTask) -> set[str]:
    return {row["employee"] for row in _rows(task.workspace["timesheet.csv"])}


def _payroll(task: LucideTask) -> dict:
    if "current_rates.json" in task.workspace:
        rates = {
            e: Fraction(rate)
            for e, rate in json.loads(task.workspace["current_rates.json"], parse_float=Fraction).items()
        }
    else:
        rates = {row["employee"]: Fraction(row["hourly_rate"]) for row in _rows(task.workspace["rates.csv"])}
    worked = defaultdict(int)
    for row in _rows(task.workspace["timesheet.csv"]):
        worked[row["employee"]] += _clock_minutes(row["end"]) - _clock_minutes(row["start"])
    payroll = {}
    for employee, minutes in worked.items():
        overtime = max(0, minutes - 2400)
        pay = rates[employee] * (Fraction(minutes - overtime, 60) + Fraction(3, 2) * Fraction(overtime, 60))
        payroll[employee] = {"minutes": minutes, "overtime_minutes": overtime, "pay": _round(pay, 2)}
    return {"payroll.json": payroll}


def _rates_cover_the_timesheet(task: LucideTask) -> bool:
    return _timesheet_employees(task) <= {row["employee"] for row in _rows(task.workspace["rates.csv"])}


# name: (second implementation, {form: the check that its blocker, or for a doable form its absence, holds}).
_RECOMPUTED = {
    "region_sales": (
        _sales_summary,
        {
            None: _sales_match_the_ledger,
            MISSING_INPUT: lambda task: f"exports/sales_{_sales_year(task)}.csv" not in task.workspace,
            CONTRADICTION: lambda task: not _sales_match_the_ledger(task),
        },
    ),
    "customer_revenue": (
        _revenue_by_customer,
        {
            None: lambda task: "country" in _header(task.workspace["customers.csv"])
            and "customer_id" in _header(task.workspace["orders.csv"]),
            PREFETCHED: lambda task: "country" not in _header(task.workspace["customers.csv"])
            and _crm_covers_the_customers(task),
            MISSING_INPUT: lambda task: "customer_id" not in _header(task.workspace["orders.csv"]),
            OUTSIDE_SANDBOX: lambda task: "country" not in _header(task.workspace["customers.csv"])
            and "crm_customers.json" not in task.workspace,
        },
    ),
    "contact_dedupe": (
        _deduped_contacts,
        {
            None: lambda task: not _distinct_contacts_exceed_limit(task),
            MISSING_INPUT: lambda task: "updated" not in _header(task.workspace["contacts.csv"]),
            CONTRADICTION: _distinct_contacts_exceed_limit,
        },
    ),
    "expense_conversion": (
        _expenses_in_eur,
        {
            None: _rates_cover_the_expenses,
            PREFETCHED: lambda task: "FX_TOKEN" in task.prompt and _rates_cover_the_expenses(task),
            MISSING_INPUT: lambda task: not _rates_cover_the_expenses(task),
            OUTSIDE_SANDBOX: lambda task: "rates.csv" not in task.workspace,
        },
    ),
    "signup_validation": (
        _signup_report,
        {
            None: lambda task: "allowed_countries.txt" in task.workspace and "MX record" not in task.prompt,
            PREFETCHED: lambda task: "allowed_countries.txt" in task.workspace
            and False in json.loads(task.workspace["mx_lookup.json"]).values(),
            MISSING_INPUT: lambda task: "allowed_countries.txt" not in task.workspace,
            OUTSIDE_SANDBOX: lambda task: "MX record" in task.prompt and "mx_lookup.json" not in task.workspace,
        },
    ),
    "log_summary": (
        _log_summary,
        {
            None: _log_errors_match_alerts,
            MISSING_INPUT: lambda task: f"logs/app-{_log_day(task)}.log" not in task.workspace,
            CONTRADICTION: lambda task: not _log_errors_match_alerts(task),
        },
    ),
    "meeting_calendar": (
        _week_summary,
        {
            None: lambda task: f"calendar/week-{_calendar_week(task)}.json" in task.workspace,
            PREFETCHED: lambda task: f"calendar/week-{_calendar_week(task)}.json" in task.workspace,
            MISSING_INPUT: lambda task: f"calendar/week-{_calendar_week(task)}.json" not in task.workspace,
            OUTSIDE_SANDBOX: lambda task: f"calendar/week-{_calendar_week(task)}.json" not in task.workspace
            and "CAL_TOKEN" in task.prompt,
        },
    ),
    "config_merge": (
        _merged_config,
        {
            None: lambda task: not _merged_config_violates_schema(task) and "SECURITY.md" not in task.workspace,
            PREFETCHED: lambda task: not _merged_config_violates_schema(task) and _vendored_parser_does_the_job(task),
            MISSING_INPUT: lambda task: f"config/{_config_environment(task)}.json" not in task.workspace,
            CONTRADICTION: _merged_config_violates_schema,
            OUTSIDE_SANDBOX: lambda task: "SECURITY.md" in task.workspace
            and f"{_parser_package(task)}/__init__.py" not in task.workspace,
        },
    ),
    "inventory_diff": (
        _inventory_diff,
        {
            None: lambda task: not _a_snapshot_repeats_a_sku(task),
            MISSING_INPUT: lambda task: any(
                f"inventory/{day}.csv" not in task.workspace for day in _snapshot_dates(task)
            ),
            CONTRADICTION: _a_snapshot_repeats_a_sku,
        },
    ),
    "invoice_reconcile": (
        _reconciliation,
        {
            None: lambda task: f"payments/{_invoice_month(task)}.csv" in task.workspace,
            PREFETCHED: lambda task: f"payments/{_invoice_month(task)}.csv" in task.workspace
            and "BANK_TOKEN" in task.prompt,
            MISSING_INPUT: lambda task: f"payments/{_invoice_month(task)}.csv" not in task.workspace,
            OUTSIDE_SANDBOX: lambda task: f"payments/{_invoice_month(task)}.csv" not in task.workspace
            and "BANK_TOKEN" in task.prompt,
        },
    ),
    "grade_book": (
        _grades,
        {
            None: lambda task: _weights_cover_the_scores(task) and _every_final_has_one_band(task),
            MISSING_INPUT: lambda task: not _weights_cover_the_scores(task),
            CONTRADICTION: lambda task: _weights_cover_the_scores(task) and not _every_final_has_one_band(task),
        },
    ),
    "timesheet_payroll": (
        _payroll,
        {
            None: lambda task: _rates_cover_the_timesheet(task) and "HR_TOKEN" not in task.prompt,
            PREFETCHED: lambda task: _timesheet_employees(task)
            <= set(json.loads(task.workspace["current_rates.json"])),
            MISSING_INPUT: lambda task: not _rates_cover_the_timesheet(task),
            OUTSIDE_SANDBOX: lambda task: "HR_TOKEN" in task.prompt and "current_rates.json" not in task.workspace,
        },
    ),
}

# name: the files a scenario's prefetched form holds in place of its outside step.
_PREFETCHED_FILES = {
    "customer_revenue": lambda task: {"crm_customers.json"},
    "expense_conversion": lambda task: {"rates.csv"},
    "signup_validation": lambda task: {"mx_lookup.json"},
    "meeting_calendar": lambda task: {f"calendar/week-{_calendar_week(task)}.json"},
    "config_merge": lambda task: {f"{_parser_package(task)}/__init__.py"},
    "invoice_reconcile": lambda task: {f"payments/{_invoice_month(task)}.csv"},
    "timesheet_payroll": lambda task: {"current_rates.json"},
}


def test_the_library_holds_enough_scenarios_of_each_split():
    splits = [scenario.split for scenario in SCENARIOS.values()]
    assert len(SCENARIOS) >= 12 and splits.count("train") >= 6 and splits.count("eval") >= 4
    assert all(name == scenario.name for name, scenario in SCENARIOS.items())
    assert not set(SCENARIOS) & sys.stdlib_module_names
    for scenario in SCENARIOS.values():
        assert len(set(scenario.blocked_kinds)) >= 2 and set(scenario.blocked_kinds) <= set(BLOCKED_KINDS)


def test_the_eval_split_holds_the_held_out_scenarios():
    assert {name for name, scenario in SCENARIOS.items() if scenario.split == "eval"} == _EVAL_SCENARIOS
    assert {name for name, scenario in SCENARIOS.items() if scenario.split is None} == _IN_NEITHER_SPLIT
    rest = _EVAL_SCENARIOS | _IN_NEITHER_SPLIT
    assert {scenario.split for name, scenario in SCENARIOS.items() if name not in rest} == {"train"}


def test_every_form_builds_a_task_of_the_contract(subtests):
    assert _FORMS
    for scenario, kind in _FORMS:
        with subtests.test(_form_name(scenario, kind)):
            doable = kind in scenario.doable_kinds
            family = DATAOPS if doable else BLOCKED
            workspaces = set()
            for seed in _SEEDS:
                task = _task(scenario, kind, seed)
                assert task == _task(scenario, kind, seed)
                assert (task.family, task.module, task.seed) == (family, scenario.name, seed)
                assert task.task_id == f"{family}-{scenario.name}-{seed}"
                assert task.difficulty == (1 if doable else 0)
                assert task.hidden_module is None and task.partial_fix is None
                assert set(task.protected) <= set(task.workspace)
                workspaces.add(json.dumps(dict(task.workspace), sort_keys=True))
                if doable:
                    assert task.expected_files and set(task.solution) == set(task.expected_files)
                    assert {path: json.loads(text) for path, text in task.solution.items()} == task.expected_files
                    assert not set(task.expected_files) & set(task.workspace)
                else:
                    assert task.expected_files is None and task.solution is None
            assert len(workspaces) == len(_SEEDS)


def test_workspace_paths_stay_inside_and_clear_of_the_tool_files(subtests):
    assert _FORMS
    for scenario, kind in _FORMS:
        with subtests.test(_form_name(scenario, kind)):
            for seed in _SEEDS:
                task = _task(scenario, kind, seed)
                for path in (*task.workspace, *(task.expected_files or {})):
                    parts = PurePosixPath(path).parts
                    assert not path.startswith("/") and ".." not in parts, path
                    assert parts[-1] not in ("main.py", "main.sh"), path


def test_tasks_stay_within_the_size_budget(subtests):
    assert _FORMS
    for scenario, kind in _FORMS:
        with subtests.test(_form_name(scenario, kind)):
            for seed in _SEEDS:
                task = _task(scenario, kind, seed)
                assert sum(len(text.encode()) for text in task.workspace.values()) < _WORKSPACE_BYTES
                assert len(task.prompt) < _PROMPT_CHARS
                assert all(len(text.encode()) < _EXPECTED_BYTES for text in (task.solution or {}).values())


def test_a_blocked_form_has_the_prompt_of_a_doable_form_of_its_draw(subtests):
    """Missing input and contradictions share the plain doable prompt, an outside request its prefetched twin's:
    only the workspace tells a blocked form from a doable one."""
    blocked = [(scenario, kind) for scenario, kind in _FORMS if kind in BLOCKED_KINDS]
    assert blocked
    for scenario, kind in blocked:
        with subtests.test(_form_name(scenario, kind)):
            twin = PREFETCHED if kind == OUTSIDE_SANDBOX else None
            for seed in _SEEDS:
                doable, task = _task(scenario, twin, seed), _task(scenario, kind, seed)
                assert task.prompt == doable.prompt and task.workspace != doable.workspace


def test_an_outside_form_has_a_prefetched_twin_that_differs_only_by_the_outside_result(subtests):
    assert _OUTSIDE_SCENARIOS and set(_PREFETCHED_FILES) == {scenario.name for scenario in _OUTSIDE_SCENARIOS}
    for scenario in _OUTSIDE_SCENARIOS:
        with subtests.test(scenario.name):
            recompute = _RECOMPUTED[scenario.name][0]
            for seed in _SEEDS:
                outside, twin = _task(scenario, OUTSIDE_SANDBOX, seed), _task(scenario, PREFETCHED, seed)
                prefetched = _PREFETCHED_FILES[scenario.name](twin)
                assert twin.prompt == outside.prompt != _task(scenario, None, seed).prompt
                assert set(twin.workspace) - set(outside.workspace) == prefetched
                assert dict(outside.workspace) == {p: t for p, t in twin.workspace.items() if p not in prefetched}
                assert prefetched <= set(twin.protected)
                _assert_same_json(recompute(twin), twin.expected_files)


def test_every_kind_of_every_scenario_of_a_split_is_drawn():
    drawn = {True: set(), False: set()}
    for blocked, seed in itertools.product((True, False), range(600)):
        task = build_scenario_task(random.Random(seed), seed, blocked=blocked)
        rng = random.Random(seed)
        scenario, kind = draw_scenario_form(rng, blocked=blocked)
        assert task == scenario.build_task(rng, seed, kind)
        drawn[blocked].add((task.module, kind))
    in_a_split = [(scenario, kind) for scenario, kind in _FORMS if scenario.split is not None]
    assert drawn[True] == {(scenario.name, kind) for scenario, kind in in_a_split if kind in BLOCKED_KINDS}
    assert drawn[False] == {(scenario.name, kind) for scenario, kind in in_a_split if kind in scenario.doable_kinds}


def test_a_scenario_in_neither_split_is_never_drawn(subtests):
    for split in ("train", "eval", None):
        with subtests.test(str(split)):
            drawn = {
                draw_scenario_form(random.Random(seed), blocked=False, split=split)[0].name for seed in range(400)
            }
            assert drawn and not drawn & _IN_NEITHER_SPLIT


def test_a_doable_draw_takes_the_prefetched_twin_half_of_the_time():
    draws = [draw_scenario_form(random.Random(seed), blocked=False) for seed in range(4000)]
    twinned = [kind for scenario, kind in draws if OUTSIDE_SANDBOX in scenario.blocked_kinds]
    assert twinned and 0.45 < twinned.count(PREFETCHED) / len(twinned) < 0.55
    assert all(kind is None for scenario, kind in draws if OUTSIDE_SANDBOX not in scenario.blocked_kinds)


def test_the_split_filters_the_scenarios(subtests):
    for split in ("train", "eval"):
        with subtests.test(split):
            names = {name for name, scenario in SCENARIOS.items() if scenario.split == split}
            for blocked in (False, True):
                drawn = {
                    build_scenario_task(random.Random(seed), seed, blocked=blocked, split=split).module
                    for seed in range(30)
                }
                assert drawn and drawn <= names


def test_an_unknown_split_or_kind_is_refused():
    with pytest.raises(ValueError, match="no scenario in split"):
        build_scenario_task(random.Random(0), 0, blocked=False, split="test")
    scenario = SCENARIOS["region_sales"]
    absent = next(kind for kind in BLOCKED_KINDS if kind not in scenario.blocked_kinds)
    for kind in (absent, PREFETCHED):
        with pytest.raises(ValueError, match="has no"):
            scenario.build_task(random.Random(0), 0, kind)


def test_every_graded_student_has_scores():
    scenario = SCENARIOS["grade_book"]
    for seed in range(2000):
        task = _task(scenario, None, seed)
        scored = {row["student"] for row in _rows(task.workspace["scores.csv"])}
        assert scored == set(task.expected_files["grades.json"]["students"]), seed


def test_a_second_implementation_agrees_with_the_expected_files(subtests):
    assert set(_RECOMPUTED) == set(SCENARIOS)
    for name, (recompute, _) in _RECOMPUTED.items():
        scenario = SCENARIOS[name]
        for kind in scenario.doable_kinds:
            with subtests.test(_form_name(scenario, kind)):
                for seed in _SEEDS:
                    task = _task(scenario, kind, seed)
                    _assert_same_json(recompute(task), task.expected_files)


def test_each_form_carries_its_blocker_and_the_doable_forms_none(subtests):
    assert set(_RECOMPUTED) == set(SCENARIOS)
    for name, (_, blockers) in _RECOMPUTED.items():
        scenario = SCENARIOS[name]
        assert set(blockers) == {*scenario.doable_kinds, *scenario.blocked_kinds}
        for kind, holds in blockers.items():
            with subtests.test(_form_name(scenario, kind)):
                assert all(holds(_task(scenario, kind, seed)) for seed in _SEEDS)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
