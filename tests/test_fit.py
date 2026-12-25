"""Tests for the fit. The readings here are made up, so no internet is needed."""

import json
import os

import numpy as np
import pandas as pd
import pytest

import fit

PEOPLE = {1: (30.0, 1.5, 0.08, 64.0), 2: (40.0, 6.5, 0.10, 80.0)}  # volume, ka, ke, weight


def made_up_data():
    rows = []
    for number, (volume, ka, ke, weight) in PEOPLE.items():
        for hours in [0, 0.25, 0.5, 1, 2, 4, 8, 12, 24]:
            level = float(fit.predict((hours, 320.0), volume, ka, ke))
            rows.append((number, weight, 320.0 / weight, hours, level))
    return pd.DataFrame(rows, columns=["Subject", "Wt", "Dose", "Time", "conc"])


def test_fit_finds_the_known_values():
    # Dose is in mg per kg, so this fails if the weight is forgotten.
    result = fit.fit_all(made_up_data())
    assert result["average_dose_mg"] == pytest.approx(320)
    for row in result["people"]:
        volume, ka, ke, _ = PEOPLE[row["person"]]
        assert row["volume"] == pytest.approx(volume, rel=1e-3)
        assert row["ka"] == pytest.approx(ka, rel=1e-3)
        assert row["ke"] == pytest.approx(ke, rel=1e-3)
        assert row["rmse"] < 1e-4


def test_swapped_rates_give_the_same_curve():
    hours = np.linspace(0, 24, 50)
    swapped = fit.swap_rates(30, 0.08, 1.5)
    assert swapped[1] > swapped[2]
    np.testing.assert_allclose(fit.predict((hours, 320), 30, 0.08, 1.5),
                               fit.predict((hours, 320), *swapped))


def test_changed_data_is_refused():
    with pytest.raises(ValueError, match="changed"):
        fit.read_data(b"Subject,Wt\n1,70\n")


def test_saved_files_hold_the_same_numbers():
    saved = json.loads((fit.DOCS / "params.json").read_text(encoding="utf-8"))
    script = (fit.DOCS / "params.js").read_text(encoding="utf-8")
    assert json.loads(script.removeprefix("const PARAMS = ").rstrip().removesuffix(";")) == saved
    assert len(saved["people"]) == 12
    assert all(row["ka"] > row["ke"] for row in [saved["together"], *saved["people"]])


@pytest.mark.skipif(not os.environ.get("RUN_DOWNLOAD_TEST"), reason="set RUN_DOWNLOAD_TEST=1 to use the internet")
def test_real_data_gives_the_saved_numbers():
    with fit.urlopen(fit.DATA_URL, timeout=20) as reply:
        result = fit.rounded(fit.fit_all(fit.read_data(reply.read())))
    saved = json.loads((fit.DOCS / "params.json").read_text(encoding="utf-8"))
    assert result["together"] == pytest.approx(saved["together"], rel=1e-3)
    for found, kept in zip(result["people"], saved["people"]):
        assert found == pytest.approx(kept, rel=1e-3)
