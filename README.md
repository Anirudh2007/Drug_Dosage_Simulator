# Drug dosage simulator

**For learning only. This is not dosing advice. Never use it to decide a dose of any medicine. Ask a doctor or pharmacist.**

A page that shows how the level of a medicine in the blood rises and falls over repeated doses. It uses a simple model fitted to real readings from 12 people.

Live demo: https://anirudh2007.github.io/Drug_Dosage_Simulator/

![The simulator with six doses, eight hours apart](docs/screenshot.png)

## What you can do

- Press capsules in the blister pack to skip doses, and see the level with and without the skip. This is for the model only.
- Press Play and follow a capsule from the pack to the stomach, the blood and out again.
- Change the dose and the time between doses, and see 12 curves for the same dose, one for each person in the study.
- Make the time step longer and see when the simulation goes wrong.

The dose is set against the study's average dose, from 0.5 to 1.5 times, not in milligrams. The page does not judge any level or suggest a schedule.

## Results

**The fit.** One curve for all 12 people misses the readings by 1.38 mg/L (root mean square error). A separate curve for each person misses by 0.20 to 1.11 mg/L.

| | All 12 together | Lowest person | Highest person |
| --- | --- | --- | --- |
| Rate into the blood, ka, per hour | 1.55 | 0.68 | 8.87 |
| Half-life in the blood, hours | 8.7 | 6.6 | 12.8 |
| Volume, V/F, litres | 32.9 | 24.1 | 41.1 |

The worst fits are person 5 (1.11), person 2 (0.90) and person 4 (0.72). The highest ka, for person 9, is uncertain: 8.87 with a standard error of 3.89.

**The spread.** With six average doses, eight hours apart, the shared curve peaks at 17.7 mg/L. The 12 separate curves peak at 11.6 to 26.2 mg/L.

**The arithmetic.** The simulation uses RK4, a standard way to step through time. This table gives its biggest gap from the exact formula, for the shared curve, one dose and 12 hours. It tests only the arithmetic.

| Step | RK4, mg/L | Smaller by | Euler, mg/L | Smaller by |
| --- | --- | --- | --- | --- |
| 60 min | 0.60 | | 7.7 | |
| 30 min | 0.021 | 28.6 times | 2.4 | 3.2 times |
| 15 min | 0.00096 | 21.8 times | 0.86 | 2.8 times |
| 7.5 min | 0.000052 | 18.6 times | 0.39 | 2.2 times |
| 3.75 min | 0.0000030 | 17.4 times | 0.19 | 2.1 times |

Halving the step should make a fourth-order method such as RK4 about 16 times better, and Euler about 2 times better. The page uses 3-minute steps. There the worst of the 13 curves, person 9, is off by 0.0017 mg/L.

**Two languages.** The JavaScript on the page and the Python model agree to within 0.000000001 mg on 200 random schedules.

## How it works

```
gut  --(ka)-->  blood  --(ke)-->  gone

change in gut   = -ka * gut
change in blood =  ka * gut - ke * blood
change in gone  =  ke * blood
level           =  blood / V
```

1. `fit.py` downloads the readings, checks the file's checksum and finds ka, ke and V with SciPy. It writes only the fitted numbers to `docs/`.
2. `docs/sim.js` steps through time in the browser. When a dose falls between two steps, it shortens the step to land on the dose.
3. `docs/page.js` draws the pack and the chart. `docs/motion.js` moves time, the capsule and the liquid.

V is really V/F: the volume divided by the share of the dose that reaches the blood. Doses taken by mouth cannot separate the two.

## Run it

To see the page, open `docs/index.html` in a browser. It needs no server and no internet.

For the Python version:

```bash
pip install -r requirements.txt
python simulate.py --miss 3 5
python simulate.py --check-steps
python fit.py                      # needs the internet
streamlit run streamlit_app.py
```

## Run the tests

```bash
pip install pytest playwright==1.63.0
playwright install chromium
python -m pytest
```

You also need Node. The tests compare the JavaScript with the Python, and open the page in Chromium. Without the browser those page tests are skipped. One test downloads the real data and runs only if you set `RUN_DOWNLOAD_TEST=1`.

## Limits

- The data covers one dose per person, and the readings stop after 24.65 hours. Repeated doses are the model's prediction and have not been checked against real readings.
- The model says twice the dose gives twice the level. The data cannot test that, because the doses were similar: 268 to 321 mg, or 0.85 to 1.02 times the average.
- Blood readings cannot tell ka and ke apart. Swapping them and changing V gives the same curve. The code assumes that ka is the larger one.
- It is 12 people and one medicine. It leaves out weight, age, health and other medicines.

## Files

```
pk_model.py, simulate.py, streamlit_app.py    the model, command line and Streamlit app
fit.py                                        fits the model, writes docs/params.json and params.js
docs/                                         the page
tests/                                        the tests
```

## Credits

- Data: [Theoph from R](https://search.r-project.org/R/refmans/datasets/html/Theoph.html), downloaded from [Rdatasets](https://github.com/vincentarelbundock/Rdatasets). The study was run by Dr Robert Upton and published by Boeckmann, Sheiner and Beal (1994). The medicine is theophylline, for asthma. The data is not copied into this repo.
- Fonts: Gabarito, Gochi Hand and Hanken Grotesk, under the Open Font License in `docs/fonts/`.
- Libraries: NumPy, SciPy, pandas and Streamlit, with pytest and Playwright for the tests. The page uses none.

## Licence

MIT for the code. See [LICENSE](LICENSE). The fonts keep their own licence.
