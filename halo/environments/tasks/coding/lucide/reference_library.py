"""Every reference module Lucide's bug tasks draw from, by name: the short ones of ``reference_modules`` and the
longer ones of ``references``, hand-written or drafted by a model (those carry their ``origin`` and serve the train
split only)."""

from types import MappingProxyType

from halo.environments.tasks.coding.lucide.reference_modules import SHORT_MODULES
from halo.environments.tasks.coding.lucide.references import (
    alnum_check,
    base_ordinals,
    batch_code,
    calendar_slots,
    crc_hex,
    cron_fields,
    csv_lines,
    diff_lines,
    duration_text,
    expr_eval,
    factorial_base,
    grant_overrides,
    grid_path,
    headline_caser,
    inventory,
    json_patch,
    league_math,
    markdown_inline,
    pathnorm,
    print_queue_sim,
    range_set,
    score_rank,
    stay_ledger,
    string_match,
    task_graph,
    template_fill,
    text_cursor,
    text_table,
    ttl_cache,
    vending_machine,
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
            # Drafted by a model: each carries its origin.
            alnum_check.MODULE,
            base_ordinals.MODULE,
            batch_code.MODULE,
            crc_hex.MODULE,
            factorial_base.MODULE,
            grant_overrides.MODULE,
            grid_path.MODULE,
            headline_caser.MODULE,
            league_math.MODULE,
            pathnorm.MODULE,
            print_queue_sim.MODULE,
            score_rank.MODULE,
            stay_ledger.MODULE,
            string_match.MODULE,
            text_cursor.MODULE,
            vending_machine.MODULE,
        )
    }
)
