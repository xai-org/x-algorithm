# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

from xai_configlib import replace_cli_subs


@dataclass
class Stage:
    timeout: int | None


@dataclass
class Run:
    stage: Stage
    timeout: int | None


def test_clear_all_matching_timeouts():
    original = Run(stage=Stage(timeout=10), timeout=30)
    updated, used = replace_cli_subs(original, ["timeout=None"])

    assert updated == Run(stage=Stage(timeout=None), timeout=None)
    assert used == {"timeout": ["stage.timeout", "timeout"]}
    assert original == Run(stage=Stage(timeout=10), timeout=30)


def test_clear_only_the_named_timeout():
    original = Run(stage=Stage(timeout=10), timeout=30)
    updated, used = replace_cli_subs(original, ["stage.timeout=None"])

    assert updated == Run(stage=Stage(timeout=None), timeout=30)
    assert used == {"stage.timeout": ["stage.timeout"]}
