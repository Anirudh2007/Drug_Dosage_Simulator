"""The warning everywhere, the command line tool and the Streamlit app."""

import re
import subprocess
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from simulate import WARNING

ROOT = Path(__file__).parent.parent


def run_cli(*options):
    return subprocess.run([sys.executable, "simulate.py", *options],
                          cwd=ROOT, capture_output=True, text=True)


def test_command_line_shows_the_warning_and_a_result():
    done = run_cli("--doses", "3", "--miss", "1", "2")
    assert done.returncode == 0
    assert done.stdout.startswith("For learning only. This is not dosing advice.")
    assert "Highest level:" in done.stdout


def test_command_line_default_numbers():
    shown = run_cli().stdout
    for line in ["Highest level: 17.7 mg/L at 41.5 h", "Just before the last dose: 10.9 mg/L",
                 "Share of the steady level reached: 96%",
                 "Highest level across the 12 people: 11.6 to 26.2 mg/L"]:
        assert line in shown


@pytest.mark.parametrize("option, value", [
    ("--size", "5"), ("--every", "0.001"), ("--doses", "100000"), ("--hours", "nan"), ("--miss", "9"), ("--miss", "0")])
def test_command_line_refuses_bad_input(option, value):
    assert run_cli(option, value).returncode != 0


def test_streamlit_app_opens_with_the_warning_first():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.main[0].type == "warning"
    assert app.main[0].value == WARNING
    assert "Highest level" in app.main.markdown[0].value


def test_streamlit_app_with_one_dose_and_with_a_missed_dose():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    app.multiselect[0].set_value([1, 3]).run()
    assert not app.exception
    app.slider[2].set_value(1).run()  # fewer doses than the missed one
    assert not app.exception


def test_warning_says_what_it_must():
    # The other tests compare with WARNING, so its own words are fixed here.
    assert WARNING == ("For learning only. This is not dosing advice. Never use it to decide a dose "
                       "of any medicine. Ask a doctor or pharmacist.")


def test_readme_opens_with_the_warning():
    lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    assert lines[2] == f"**{WARNING}**"


def test_page_source_opens_with_the_warning():
    page = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    first = page.split("<body>")[1].split("</aside>")[0]
    assert re.sub("<.*?>", "", first).strip() == WARNING


def test_page_judges_no_level():
    page = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "docs" / "page.js").read_text(encoding="utf-8")
    for word in ["therapeutic", "toxic", "safe ", "recommend", "optimal"]:
        assert word not in (page + script).lower()
