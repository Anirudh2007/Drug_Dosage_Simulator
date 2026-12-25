"""The page's JavaScript must give the same answers as the Python model."""

import json
import random
import subprocess
from pathlib import Path

import numpy as np
import pytest

import pk_model as pk

SCHEDULES = 200


def random_schedules():
    pick = random.Random(7)
    schedules = []
    for _ in range(SCHEDULES):
        count = pick.randint(1, 12)
        schedules.append({
            "ka": pick.uniform(0.3, 9), "ke": pick.uniform(0.03, 0.2),
            "volume": pick.uniform(20, 45), "dose": pick.uniform(80, 640),
            # Odd intervals such as 7.137 make doses fall between the steps.
            "every": round(pick.uniform(3, 24), 3), "count": count,
            "end": pick.randint(24, 168), "missed": pick.sample(range(1, count + 1), pick.randint(0, count // 2)),
            "step": pick.choice([0.05, 0.1, 0.17]),
        })
    return schedules


def test_javascript_equals_python():
    schedules = random_schedules()
    done = subprocess.run(["node", str(Path(__file__).parent / "run_sim.js")],
                          input=json.dumps(schedules), capture_output=True, text=True, check=True)
    answers = json.loads(done.stdout)
    assert len(answers) == SCHEDULES

    biggest = 0
    for s, js in zip(schedules, answers):
        ka, ke, dose = s["ka"], s["ke"], s["dose"]
        times = pk.dose_times(s["every"], s["count"], s["end"], s["missed"])
        visit, rk4 = pk.simulate(ka, ke, dose, times, s["end"], s["step"])
        _, euler = pk.simulate(ka, ke, dose, times, s["end"], s["step"], pk.euler_step)
        assert js["times"] == times
        assert js["visit"] == visit
        formula = [pk.exact(t, ka, ke, dose, times) for t in visit]
        for python, script in [(rk4, js["rk4"]), (euler, js["euler"]), (formula, js["exact"])]:
            biggest = max(biggest, np.abs(np.array(python) - np.array(script)).max())
        if times:
            summary = pk.summarise(visit, rk4, times, ka, ke, s["volume"], dose, s["every"])
            assert js["summary"].keys() == summary.keys()
            for name, value in summary.items():
                # One dose has no "before the last dose", so both sides must say None.
                expected = None if value is None else pytest.approx(value, rel=1e-9, abs=1e-9)
                assert js["summary"][name] == expected
    print(f"{SCHEDULES} schedules, biggest gap {biggest:.1e} mg")
    assert biggest < 1e-9
