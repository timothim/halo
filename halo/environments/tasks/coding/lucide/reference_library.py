"""Every reference module Lucide's bug tasks draw from, by name: the short ones of ``reference_modules`` and the
longer ones of ``references``."""

from types import MappingProxyType

from halo.environments.tasks.coding.lucide.reference_modules import SHORT_MODULES
from halo.environments.tasks.coding.lucide.references import (
    calendar_slots,
    cron_fields,
    csv_lines,
    diff_lines,
    duration_text,
    expr_eval,
    inventory,
    json_patch,
    markdown_inline,
    range_set,
    task_graph,
    template_fill,
    text_table,
    ttl_cache,
    version_ranges,
)

REFERENCE_MODULES = MappingProxyType(
    {
        module.name: module
        for module in (
            *SHORT_MODULES,
            calendar_slots.MODULE,
            cron_fields.MODULE,
            csv_lines.MODULE,
            diff_lines.MODULE,
            duration_text.MODULE,
            expr_eval.MODULE,
            inventory.MODULE,
            json_patch.MODULE,
            markdown_inline.MODULE,
            range_set.MODULE,
            task_graph.MODULE,
            template_fill.MODULE,
            text_table.MODULE,
            ttl_cache.MODULE,
            version_ranges.MODULE,
        )
    }
)
