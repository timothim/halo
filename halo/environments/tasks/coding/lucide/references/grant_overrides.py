"""Reference module ``grant_overrides``: Permissions and access rules. Drafted by deepseek-ai/DeepSeek-V4-Pro-0813."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ModuleOrigin, ReferenceModule

_SOURCE = '''
"""Permissions and access rules.

A permission is a non-empty string. A role is a string used as a key in a role table: a
mapping from role names to an iterable of permission names. Direct grants and denials are
also iterables of permission names. Denials always override role and direct grants in
effective_permissions, has_permission and grant_counts.

Where the result is an ordered collection, permissions are in lexicographic order by the
normal Python string ordering. Every public function raises ValueError for an unknown role,
for any permission item that is not a non-empty string, and, where applicable, for a
permission argument that is not a non-empty string.
"""

from collections import Counter


def _check_permission(permission, label):
    """Raise ValueError unless permission is a non-empty string."""
    if not isinstance(permission, str) or permission == "":
        raise ValueError(f"{label} contains an invalid permission {permission!r}")


def _check_permissions(permissions, label):
    """Check an iterable of permissions and return a sorted list with duplicates removed."""
    checked = []
    for permission in permissions:
        _check_permission(permission, label)
        if permission not in checked:
            checked.append(permission)
    return sorted(checked)


def _check_role(role, role_table):
    """Raise ValueError if role is not a key in role_table."""
    if role not in role_table:
        raise ValueError(f"unknown role {role!r}")


def role_permissions(role, role_table):
    """Return a sorted tuple of the permissions granted to the role.

    role is a role name. role_table maps role names to iterables of permission names. The
    returned tuple contains each distinct permission in role_table[role] once, in
    lexicographic order. Duplicates in role_table[role] have no effect.

    Raises ValueError if role is not a key in role_table, or if any item in
    role_table[role] is not a non-empty string.
    """
    _check_role(role, role_table)
    return tuple(_check_permissions(role_table[role], f"permissions for role {role!r}"))


def effective_permissions(role, role_table, direct=(), denied=()):
    """Return the effective permissions after role grants, direct grants and denials.

    The starting permissions are those of role in role_table. Every permission in direct is
    then added. Every permission in denied is then removed, even if it was added by direct or
    granted by the role. Duplicates in the role permissions or direct are irrelevant; the
    result is a sorted tuple with each permission at most once.

    direct and denied are optional and default to no extra grants and no denials.

    Raises ValueError if role is not a key in role_table, or if any item in
    role_table[role], direct or denied is not a non-empty string.
    """
    _check_role(role, role_table)
    base = _check_permissions(role_table[role], f"permissions for role {role!r}")
    direct_checked = _check_permissions(direct, "direct grants")
    denied_checked = _check_permissions(denied, "denials")
    combined = sorted(set(base) | set(direct_checked))
    result = [permission for permission in combined if permission not in denied_checked]
    return tuple(result)


def has_permission(role, role_table, direct, denied, permission):
    """Return True exactly when the user has the given effective permission.

    The user's effective permissions are computed as in effective_permissions. permission
    must be a non-empty string; otherwise ValueError is raised.

    Raises ValueError for the same conditions as effective_permissions, and also when
    permission itself is not a non-empty string.
    """
    _check_permission(permission, "permission argument")
    return permission in effective_permissions(role, role_table, direct, denied)


def grant_counts(role, role_table, direct=(), denied=()):
    """Return counts of grants before denials.

    Every occurrence of a permission in role_table[role] and every occurrence in direct is
    counted. Any permission named in denied is then removed completely, whatever its count.
    Permissions that are never granted, or that are denied, do not appear in the returned
    dict. Duplicates are counted: if a permission appears twice in role_table[role] and once
    in direct, its count is 3 before any denial.

    The returned dict maps the remaining permission names to those integer counts. Its keys
    are in lexicographic order.

    Raises ValueError if role is not a key in role_table, or if any item in
    role_table[role], direct or denied is not a non-empty string.
    """
    _check_role(role, role_table)
    role_items = list(role_table[role])
    direct_items = list(direct)
    denied_items = list(denied)
    for item in role_items:
        _check_permission(item, f"permissions for role {role!r}")
    for item in direct_items:
        _check_permission(item, "direct grants")
    for item in denied_items:
        _check_permission(item, "denials")

    counts = Counter(role_items)
    counts.update(direct_items)
    for item in denied_items:
        counts.pop(item, None)
    return {permission: counts[permission] for permission in sorted(counts)}
'''


_PERMISSIONS = ("read", "write", "delete", "invite", "export", "admin")


_ROLES = ("guest", "member", "owner", "auditor")


_INVALID_PERMISSIONS = ("", 0, None, 1.5)


def _draw_perms(rng: random.Random, size: int, bad: bool = False) -> list:
    """Draw a list of permission names, sometimes invalid or duplicated."""
    perms = []
    for _ in range(size):
        if bad and rng.random() < 0.35:
            perms.append(rng.choice(_INVALID_PERMISSIONS))
        else:
            perms.append(rng.choice(_PERMISSIONS))
    if not bad and perms and rng.random() < 0.3:
        perms.append(rng.choice(perms))
    return perms


def _draw_table(rng: random.Random, bad: bool, *, invalid_role: bool = False, missing_role: bool = False):
    """Draw a role table and a selected role, with optional bad modes."""
    table = {role: _draw_perms(rng, rng.randint(0, 4)) for role in _ROLES}
    role = rng.choice(_ROLES)
    if invalid_role:
        role = rng.choice(_ROLES)
        table[role] = _draw_perms(rng, rng.randint(0, 4), True)
    if missing_role:
        role = rng.choice(_ROLES)
        del table[role]
    return role, table


def _draw_role_permissions(rng: random.Random, bad: bool) -> tuple:
    role, table = _draw_table(rng, bad)
    if bad and rng.random() < 0.65:
        mode = rng.random()
        if mode < 0.5:
            role, table = _draw_table(rng, bad, invalid_role=True)
        else:
            role, table = _draw_table(rng, bad, missing_role=True)
    return (role, table)


def _draw_direct_denied(rng: random.Random, bad: bool) -> tuple:
    direct = _draw_perms(rng, rng.randint(0, 4), bad and rng.random() < 0.35)
    denied = _draw_perms(rng, rng.randint(0, 3), bad and rng.random() < 0.35)
    return direct, denied


def _draw_effective(rng: random.Random, bad: bool) -> tuple:
    role, table = _draw_table(rng, bad)
    direct, denied = _draw_direct_denied(rng, bad)
    if bad:
        mode = rng.random()
        if mode < 0.2:
            role = "unknown"
        elif mode < 0.5:
            table[role] = _draw_perms(rng, rng.randint(1, 4), True)
        elif mode < 0.75:
            direct = _draw_perms(rng, rng.randint(1, 4), True)
        elif mode < 0.9:
            denied = _draw_perms(rng, rng.randint(1, 4), True)
        else:
            direct = [0]
    return (role, table, direct, denied)


def _draw_has_permission(rng: random.Random, bad: bool) -> tuple:
    role, table, direct, denied = _draw_effective(rng, bad)
    permission = rng.choice(_INVALID_PERMISSIONS if bad and rng.random() < 0.3 else _PERMISSIONS)
    return (role, table, direct, denied, permission)


_DRAWERS = {
    "role_permissions": _draw_role_permissions,
    "effective_permissions": _draw_effective,
    "has_permission": _draw_has_permission,
    "grant_counts": _draw_effective,
}


def _draw_case(rng: random.Random) -> Any:
    function = rng.choice(tuple(_DRAWERS))
    return (function, _DRAWERS[function](rng, rng.random() < 0.14))


MODULE = ReferenceModule(
    name="grant_overrides",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("role_permissions", ("guest", {"guest": ["read", "write"], "member": ["read"]})),
        ("role_permissions", ("missing", {"guest": ["read"]})),
        ("effective_permissions", ("guest", {"guest": ["read", "write"]}, ["write", "delete"], ["read"])),
        ("effective_permissions", ("guest", {"guest": ["read"]}, [], ["read"])),
        ("has_permission", ("guest", {"guest": ["read"]}, [], ["read"], "read")),
        ("has_permission", ("guest", {"guest": ["read"]}, ["write"], [], "write")),
        ("grant_counts", ("guest", {"guest": ["read", "read", "write"]}, ["read", "write", "write"], ["write"])),
        ("grant_counts", ("guest", {"guest": ["read"]}, [], ["read"])),
        ("effective_permissions", ("guest", {"guest": ["read"]}, [""], [])),
        ("has_permission", ("guest", {"guest": ["read"]}, [], [], "")),
    ),
    split="train",
    origin=ModuleOrigin(
        service="api.tokenfactory.nebius.com",
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        rewrite_model="moonshotai/Kimi-K3.1-Pro",
    ),
)
