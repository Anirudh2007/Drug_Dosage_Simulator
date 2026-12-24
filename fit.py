"""Fit the model to real readings and write the results for the page.

    python fit.py                    download the data, check it, fit, save
    python fit.py --data Theoph.csv  use a copy you already have

Only fitted numbers are saved. The data is not copied into the repo.
"""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

DATA_URL = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/Theoph.csv"
DATA_SHA256 = "f9b77033090644cf38c83056c25c8137bca71cf629d7c0159a72ef18095726b0"
DOCS = Path(__file__).parent / "docs"


def read_data(raw):
    """Check that the file is the one this project was tested with, then read it."""
    found = hashlib.sha256(raw).hexdigest()
    if found != DATA_SHA256:
        raise ValueError(f"The data file has changed. Its SHA-256 is {found}.")
    return pd.read_csv(io.BytesIO(raw))


def predict(x, volume, ka, ke):
    """Level after one dose. x holds two rows: hours since the dose, and dose in mg."""
    hours, dose_mg = x
    return dose_mg / volume * ka / (ka - ke) * (np.exp(-ke * hours) - np.exp(-ka * hours))


def fit_readings(data):
    """Find the volume, ka and ke that come closest to these readings."""
    x = np.array([data["Time"], data["Dose"] * data["Wt"]])  # Dose is in mg per kg
    measured = data["conc"].to_numpy()

    # Two different starting points, so a poor first guess cannot decide the answer.
    best = None
    for start in [(30, 1.5, 0.08), (30, 5.0, 0.05)]:
        values, spread = curve_fit(predict, x, measured, p0=start,
                                   bounds=([0.1, 1e-3, 1e-3], [500, 20, 5]), max_nfev=20000)
        rmse = math.sqrt(np.mean((predict(x, *values) - measured) ** 2))
        if best is None or rmse < best[0]:
            best = (rmse, values, spread)

    rmse, (volume, ka, ke), spread = best
    ka_error = math.sqrt(spread[1][1])
    if ka < ke:
        volume, ka, ke = swap_rates(volume, ka, ke)
        ka_error = math.sqrt(spread[2][2])
    return {"ka": ka, "ke": ke, "volume": volume, "rmse": rmse, "ka_error": ka_error}


def swap_rates(volume, ka, ke):
    """Swap ka and ke without changing the curve ("flip-flop").

    Readings from the blood cannot tell which rate is which. This project
    assumes that the medicine goes in faster than it goes out, so ka > ke.
    """
    return volume * ke / ka, ke, ka


def fit_all(data):
    people = [{"person": int(number), **fit_readings(rows)}
              for number, rows in data.groupby("Subject")]
    first_rows = data.groupby("Subject").first()
    average_dose = float((first_rows["Dose"] * first_rows["Wt"]).mean())
    return {"average_dose_mg": average_dose, "together": fit_readings(data), "people": people}


def rounded(value):
    """Keep 6 significant digits. The data does not support more."""
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return float(f"{value:.6g}") if isinstance(value, float) else value


def save(result, folder=DOCS):
    text = json.dumps(rounded(result), indent=2)
    (folder / "params.json").write_text(text + "\n", encoding="utf-8")
    # The same numbers as a script, so the page also works from a local file,
    # where browsers refuse to load JSON.
    (folder / "params.js").write_text(f"const PARAMS = {text};\n", encoding="utf-8")


def report(result):
    print(f"Average dose: {result['average_dose_mg']:.1f} mg")
    print("V/F is the volume divided by the share of the dose that reaches the blood.")
    print("Error is the typical gap between curve and readings (RMSE).\n")
    print("person      ka  (+/-)      ke  half-life h  V/F litres  error mg/L")
    for row in [{"person": "all", **result["together"]}, *result["people"]]:
        print(f"{row['person']!s:>6}  {row['ka']:6.2f}  {row['ka_error']:5.2f}  {row['ke']:6.4f}"
              f"  {math.log(2) / row['ke']:11.2f}  {row['volume']:10.1f}  {row['rmse']:10.2f}")
    worst = sorted(result["people"], key=lambda row: -row["rmse"])[:3]
    print("\nWorst fits: " + ", ".join(f"person {r['person']} ({r['rmse']:.2f})" for r in worst))


def main():
    parser = argparse.ArgumentParser(description="Fit the model to the Theoph readings.")
    parser.add_argument("--data", type=Path, help="use this file instead of downloading")
    args = parser.parse_args()
    if args.data:
        raw = args.data.read_bytes()
    else:
        with urlopen(DATA_URL, timeout=20) as reply:
            raw = reply.read()
    data = read_data(raw)
    print(f"{len(data)} readings from {data['Subject'].nunique()} people. Checksum matches.")
    doses = data["Dose"] * data["Wt"]
    result = fit_all(data)
    average = result["average_dose_mg"]
    print(f"Doses run from {doses.min():.0f} to {doses.max():.0f} mg, or "
          f"{doses.min() / average:.2f} to {doses.max() / average:.2f} times the average.")
    print(f"The last reading is {data['Time'].max():.2f} hours after the dose.")
    report(result)
    save(result)


if __name__ == "__main__":
    main()
