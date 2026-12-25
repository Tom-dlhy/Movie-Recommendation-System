from pathlib import Path

import pytest

from films import report

ROOT = Path(__file__).parent.parent


@pytest.mark.parametrize("table", [report.first_version, report.settings, report.test, report.variety])
def test_the_readme_holds_the_measured_values(table):
    assert table(ROOT / "results") in (ROOT / "README.md").read_text(), "run `films tables` and copy the tables into the README"
