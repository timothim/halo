#!/usr/bin/env python
"""A workspace module rewritten between two runs runs as written. Python trusts a bytecode cache on its source's size
and whole-second mtime, so the sandbox writes none: an edit of the same length within the second would otherwise run
as the old code."""

import pytest

from halo.environments.sandbox.local import LocalSubprocessSandbox

_PIN_MTIME = "import os\nos.utime('helper.py', (1_000_000_000, 1_000_000_000))\n"


def test_a_module_rewritten_with_the_same_size_and_mtime_runs_as_written(subtests):
    programs = {
        "python": "import helper\nprint(helper.VALUE)\n",
        "bash": "python3 -c 'import helper; print(helper.VALUE)'\n",
    }
    for language, program in programs.items():
        with subtests.test(language), LocalSubprocessSandbox().open_session() as session:
            for value in (1, 2):
                session.write_file("helper.py", f"VALUE = {value}\n")
                assert session.run(_PIN_MTIME).ok
                result = session.run(program, language=language)
                assert result.stdout.strip() == str(value), result
            assert not [name for name in session.list_files() if "__pycache__" in name]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
