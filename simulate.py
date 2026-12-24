"""Run the model from the command line.

    python simulate.py --every 8 --doses 6 --hours 72
    python simulate.py --miss 3
    python simulate.py --check-steps
"""

import argparse
import json
from pathlib import Path

import pk_model as pk

WARNING = ("For learning only. This is not dosing advice. Never use it to decide a dose "
           "of any medicine. Ask a doctor or pharmacist.")
PARAMS = Path(__file__).parent / "docs" / "params.json"
CHECK_STEPS = [1, 0.5, 0.25, 0.125, 0.0625]
CHECK_HOURS = 12


def load_params():
    return json.loads(PARAMS.read_text(encoding="utf-8"))


def run(person, average_dose, size=1.0, every=8.0, count=6, end=72.0, missed=()):
    """Simulate one set of fitted numbers. `size` 1 means the study's average dose."""
    ka, ke, volume = person["ka"], person["ke"], person["volume"]
    dose = size * average_dose
    times = pk.dose_times(every, count, end, missed)
    visit, states = pk.simulate(ka, ke, dose, times, end)
    levels = [blood / volume for _, blood, _ in states]
    return visit, levels, pk.summarise(visit, states, times, ka, ke, volume, dose, every)


def biggest_error(person, dose, step, method):
    """Largest gap from the exact formula, in mg/L, over the first hours of one dose."""
    ka, ke, volume = person["ka"], person["ke"], person["volume"]
    visit, states = pk.simulate(ka, ke, dose, [0.0], CHECK_HOURS, step, method)
    return max(abs(state[1] - pk.one_dose_exact(t, ka, ke, dose)[1]) / volume
               for t, state in zip(visit, states))


def print_step_check(params):
    print("Biggest gap from the exact formula, in mg/L. One dose, first 12 hours.\n")
    print("step h    RK4 error  shrinks by  Euler error  shrinks by")
    before = None
    for step in CHECK_STEPS:
        errors = [biggest_error(params["together"], params["average_dose_mg"], step, method)
                  for method in (pk.rk4_step, pk.euler_step)]
        shrink = [f"{old / new:.1f}" for old, new in zip(before, errors)] if before else ["", ""]
        print(f"{step:6}  {errors[0]:11.2e}  {shrink[0]:>10}  {errors[1]:11.2e}  {shrink[1]:>10}")
        before = errors

    curves = {"the shared curve": params["together"]}
    curves.update({f"person {row['person']}": row for row in params["people"]})
    errors = {name: biggest_error(row, params["average_dose_mg"], pk.STEP_HOURS, pk.rk4_step)
              for name, row in curves.items()}
    worst = max(errors, key=errors.get)
    print(f"\nAt the {pk.STEP_HOURS * 60:g}-minute step the page uses, the worst of the 13 curves is "
          f"{worst}: {errors[worst]:.4f} mg/L.")


def main():
    parser = argparse.ArgumentParser(description="Simulate repeated doses. " + WARNING)
    parser.add_argument("--size", type=float, default=1, help="dose, 1 = the study's average dose")
    parser.add_argument("--every", type=float, default=8, help="hours between doses")
    parser.add_argument("--doses", type=int, default=6, help="number of doses")
    parser.add_argument("--hours", type=float, default=72, help="hours to simulate")
    parser.add_argument("--miss", type=int, nargs="*", default=[], metavar="DOSE",
                        help="skip these doses, counting from 1")
    parser.add_argument("--check-steps", action="store_true", help="compare with the exact formula")
    args = parser.parse_args()
    # The same limits as the page.
    for name, low, high in [("size", 0.5, 1.5), ("every", 4, 24), ("doses", 1, 12), ("hours", 24, 168)]:
        if not low <= getattr(args, name) <= high:
            parser.error(f"--{name} must be {low} to {high}")
    if any(not 1 <= dose <= args.doses for dose in args.miss):
        parser.error("--miss takes doses from 1 up to the number of doses")

    print(WARNING + "\n")
    params = load_params()
    if args.check_steps:
        print_step_check(params)
        return

    dose = params["average_dose_mg"]
    _, _, together = run(params["together"], dose, args.size, args.every, args.doses, args.hours, args.miss)
    print(f"Highest level: {together['highest']:.1f} mg/L at {together['highest_at']:.1f} h")
    if together["before_last"] is not None:
        print(f"Just before the last dose: {together['before_last']:.1f} mg/L")
        print(f"Share of the steady level reached: {together['steady_share']:.0%}")
    peaks = [run(p, dose, args.size, args.every, args.doses, args.hours, args.miss)[2]["highest"]
             for p in params["people"]]
    print(f"Highest level across the 12 people: {min(peaks):.1f} to {max(peaks):.1f} mg/L")


if __name__ == "__main__":
    main()
