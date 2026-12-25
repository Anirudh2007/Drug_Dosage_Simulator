"""Opens the real page in Chromium and checks what a visitor sees."""

import os
import re
from pathlib import Path

import pytest

import pk_model as pk
from simulate import CHECK_STEPS, WARNING, biggest_error, load_params, run

if not os.environ.get("CI"):  # on GitHub a missing browser must be an error, not a skip
    pytest.importorskip("playwright")
from playwright.sync_api import Error, sync_playwright

ROOT = Path(__file__).parent.parent
PAGE = (ROOT / "docs" / "index.html").as_uri()


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        try:
            chromium = playwright.chromium.launch()
        except Error:
            if os.environ.get("CI"):
                raise
            pytest.skip("run: playwright install chromium")
        yield chromium
        chromium.close()


@pytest.fixture
def page(browser):
    tab = browser.new_page(viewport={"width": 390, "height": 844})
    errors = []
    tab.on("pageerror", lambda error: errors.append(str(error)))
    tab.goto(PAGE)
    yield tab
    tab.close()
    assert errors == []


def figures(page):
    """The three labels on the chart, and the share in the text under it."""
    labels = [page.locator(f"#note-{name}").text_content().split()[-1] for name in ("highest", "before", "steady")]
    return [*labels, re.search(r"(\d+%) of the steady level", page.inner_text("#summary")).group(1)]


def expected_figures(**settings):
    params = load_params()
    numbers = run(params["together"], params["average_dose_mg"], **settings)[2]
    steady = numbers["before_last"] / numbers["steady_share"]
    return [f"{numbers['highest']:.1f}", f"{numbers['before_last']:.1f}", f"{steady:.1f}", f"{numbers['steady_share']:.0%}"]


def skip(page, dose):
    page.click(f"#pack .cell >> nth={dose - 1}")


def set_count(page, count):
    while page.locator(".cell").count() != count:
        page.click("#more" if page.locator(".cell").count() < count else "#fewer")


def settled(page):
    """Wait until the curves have finished turning into the new ones."""
    page.wait_for_timeout(400)


def test_warning_is_the_first_thing_on_the_page(page):
    assert page.inner_text("body > :first-child") == WARNING
    assert page.locator(".warning").bounding_box()["y"] == 0


def test_opening_numbers(page):
    assert figures(page) == ["17.7", "10.9", "11.4", "96%"] == expected_figures()
    assert "from 11.6 to 26.2 mg/L across the 12 people" in page.inner_text("#summary")


def test_controls_change_the_numbers(page):
    page.fill("#size", "1.5")
    page.fill("#every", "11.5")
    skip(page, 3)
    assert figures(page) == expected_figures(size=1.5, every=11.5, missed=[3])
    skip(page, 5)
    assert figures(page) == expected_figures(size=1.5, every=11.5, missed=[3, 5])
    skip(page, 3)
    set_count(page, 4)
    assert figures(page) == expected_figures(size=1.5, every=11.5, count=4)


def test_skipping_a_dose_names_the_difference(page):
    assert page.inner_text("#note") == "Skip a dose. See what happens."
    assert "Never skip or change a real dose without a doctor." in page.inner_text(".never")
    skip(page, 5)
    new, old = expected_figures(missed=[5])[1], expected_figures()[1]
    assert page.inner_text("#note") == f"{new} instead of {old} before the last dose."
    assert page.locator("#chart .ghost").count() == 1
    assert page.locator(".cell >> nth=4").get_attribute("aria-pressed") == "true"
    assert page.inner_text(".cell >> nth=4") == "skipped"
    skip(page, 5)
    assert page.locator("#chart .ghost").count() == 0
    # Skipping the last dose changes nothing before it, so the biggest gap is named.
    skip(page, 6)
    assert re.fullmatch(r"\d+\.\d instead of 17\.\d at hour 4\d\.\d\.", page.inner_text("#note"))


def test_every_dose_can_be_skipped(page):
    set_count(page, 2)
    skip(page, 1)
    skip(page, 2)
    settled(page)
    assert "0 doses" in page.inner_text("#summary")
    assert page.inner_text("#level") == "0.0"


def test_body_shows_where_the_drug_is(page):
    # At hour 17 three doses have been taken, out of six. The biggest dose, 1.5, fills the stomach.
    amounts = [float(page.text_content(f"#{name}")) for name in ("gut", "blood", "gone")]
    assert amounts == [0.21, 1.54, 1.25]
    for name, share in [("gut", amounts[0] / 1.5), ("gone", amounts[2] / 6)]:
        scale = page.evaluate(f"document.querySelector('#{name}-fill').getBoundingClientRect().height"
                              f" / (document.querySelector('#{name}-fill').getBBox().height * flow.clientWidth / 480)")
        assert scale == pytest.approx(share, abs=0.01)


def test_vessels_get_redder_with_the_level(page):
    def redness(hour):
        page.fill("#cursor", str(hour))
        r, g, b = map(int, re.findall(r"\d+", page.evaluate("getComputedStyle(vessels).stroke")))
        return r - g
    assert redness(41.5) > redness(7.9) > redness(72) > redness(0)


def test_caption_has_no_rounding_noise(page):
    page.fill("#size", "1.1")
    settled(page)
    assert "add up to the 3.3 taken so far." in page.inner_text("#flow-text")


@pytest.mark.parametrize("hour", ["0", "17", "36.25", "72"])
@pytest.mark.parametrize("width", [360, 820, 1440])
def test_time_slider_lines_up_with_the_chart(page, width, hour):
    page.set_viewport_size({"width": width, "height": 900})
    page.fill("#cursor", hour)
    settled(page)
    slider = page.locator("#cursor").bounding_box()
    chart = page.locator("#chart").bounding_box()
    thumb = slider["x"] + 12 + (slider["width"] - 24) * float(hour) / 72  # the thumb is 24px wide
    line = page.locator("#chart .now")
    assert chart["x"] + float(line.get_attribute("x1")) == pytest.approx(thumb, abs=0.1)
    assert chart["y"] + float(line.get_attribute("y2")) == pytest.approx(slider["y"] + 22, abs=0.1)


def test_chart_labels_never_overlap(page):
    for every, count, hours in [(4, 1, 168), (4, 2, 24), (4, 12, 24), (8, 6, 72), (24, 9, 168), (24, 12, 168)]:
        page.fill("#every", str(every))
        page.fill("#hours", str(hours))
        set_count(page, count)
        # getBBox measures the letters. bounding_box would add the outline that hides the lines behind them.
        boxes = page.evaluate("""[...document.querySelectorAll('#chart .note')].map((note) => {
            const { x, y, width, height } = note.getBBox();
            return { x, y, width, height };
        })""")
        for i, a in enumerate(boxes):
            assert a["x"] >= 0 and a["x"] + a["width"] <= 358
            for b in boxes[i + 1:]:
                assert (a["x"] + a["width"] <= b["x"] or b["x"] + b["width"] <= a["x"]
                        or a["y"] + a["height"] <= b["y"] or b["y"] + b["height"] <= a["y"])


def test_skipped_dose_is_remembered(page):
    skip(page, 6)
    set_count(page, 2)
    set_count(page, 12)
    assert page.locator(".cell >> nth=5").get_attribute("aria-pressed") == "true"
    assert page.locator(".cell[aria-pressed=true]").count() == 1


def test_chart_moves_time_on_click_only(page):
    box = page.locator("#chart").bounding_box()
    page.mouse.move(box["x"] + 200, box["y"] + 100)
    assert float(page.input_value("#cursor")) == 17
    page.mouse.click(box["x"] + 40 + (box["width"] - 52) / 2, box["y"] + 100)  # the middle of the plot
    assert float(page.input_value("#cursor")) == pytest.approx(36, abs=0.5)


def test_step_table_matches_python(page):
    params = load_params()
    errors = [[biggest_error(params["together"], params["average_dose_mg"], step, method)
               for step in CHECK_STEPS] for method in (pk.rk4_step, pk.euler_step)]
    rows = page.locator("#step-rows tr").all()
    assert len(rows) == len(CHECK_STEPS)
    for i, row in enumerate(rows):
        cells = row.locator("td").all_inner_texts()
        for error, shown, smaller in [(errors[0], *cells[1:3]), (errors[1], *cells[3:5])]:
            assert float(shown) == pytest.approx(error[i], rel=0.05)
            assert smaller == ("" if i == 0 else f"{error[i - 1] / error[i]:.1f}×")


# Runs in the page: notes the time, the drawn time line, the drawn level and the words on every frame.
WATCH = """(ms) => new Promise((done) => {
    const seen = [];
    const line = () => Number(document.querySelector('#chart .now').getAttribute('x1'));
    const dot = () => Number(document.querySelector('#chart > circle').getAttribute('cy'));
    const start = performance.now();
    const look = (time) => {
        seen.push({ time, hour: Number(cursor.value), x: line(), y: dot(), words: hour.textContent });
        if (time - start < ms) requestAnimationFrame(look); else done(seen);
    };
    requestAnimationFrame(look);
})"""


@pytest.mark.parametrize("speed", [1, 3])
def test_play_is_smooth(page, speed):
    if speed == 3:
        page.click("#fast")
    page.fill("#cursor", "17")
    page.click("#play")
    seen = page.evaluate(WATCH, 4000)
    page.click("#play")
    steps = [(a, b) for a, b in zip(seen, seen[1:])]
    assert len(seen) > 40
    assert seen[-1]["hour"] > 17 + speed * 5  # it did move
    pixels_per_hour = (358 - 52) / 72
    for a, b in steps:
        moved = b["hour"] - a["hour"]
        assert 0 <= moved <= speed * 3 * 0.05 + 1e-6  # 3 hours a second, and 50 ms at most for one frame
        assert b["x"] - a["x"] == pytest.approx(moved * pixels_per_hour, abs=0.01)
        assert abs(b["y"] - a["y"]) <= 8 * speed  # after a dose the level climbs fast, but never in one leap
    # Not rounded to steps of a quarter hour, which is what made it jump.
    assert len({round(row["hour"] % 0.25, 3) for row in seen}) > 20
    # The numbers change about five times a second, so they can be read.
    changes = sum(a["words"] != b["words"] for a, b in steps)
    assert 10 <= changes <= 22


def test_pause_keeps_the_value(page):
    page.fill("#cursor", "20")
    page.click("#play")
    page.wait_for_function("Number(cursor.value) > 24")
    after = page.evaluate("""() => new Promise((done) => {
        play.click();
        const at = Number(cursor.value);
        setTimeout(() => done([at, Number(cursor.value)]), 300);
    })""")
    page.wait_for_timeout(300)
    rest = float(page.input_value("#cursor"))
    assert after[0] <= after[1] <= after[0] + 0.5  # it rolls out for less than half an hour of model time
    assert rest == after[1]
    assert page.inner_text("#hour") == f"{rest:.1f}"
    params = load_params()["together"]
    level = pk.exact(rest, params["ka"], params["ke"], load_params()["average_dose_mg"], pk.dose_times(8, 6, 72))[1]
    assert float(page.inner_text("#level")) == pytest.approx(level / params["volume"], abs=0.06)
    assert page.inner_text("#play") == "Play"


def test_capsule_flies_only_during_play(page):
    assert not page.is_visible("#flyer")
    page.fill("#cursor", "20")
    assert page.locator(".cell.empty").count() == 3
    page.click("#play")
    page.wait_for_function("getComputedStyle(flyer).visibility === 'visible'")
    assert page.locator(".cell.empty").count() == 4
    page.fill("#cursor", "23")
    assert not page.is_visible("#flyer")


def test_curve_turns_into_the_new_one_and_ends_exact(page):
    middle = page.evaluate("""() => new Promise((done) => {
        const d = () => document.querySelector('#chart .main').getAttribute('d');
        const old = d();
        size.value = 1.5;
        size.dispatchEvent(new Event('input'));
        const seen = [d()];
        const look = () => { seen.push(d()); if (seen.length < 6) requestAnimationFrame(look); else done([old, seen]); };
        requestAnimationFrame(look);
    })""")
    settled(page)
    final = page.locator("#chart .main").get_attribute("d")
    assert all(d and d != final for d in middle[1][:2])  # it is on its way, and never gone
    assert final == page.evaluate("linePath(now.visit, now.together.levels, now.scale)")


def test_fits_a_phone_and_respects_reduced_motion(page):
    assert page.evaluate("document.documentElement.scrollWidth") == 390
    page.emulate_media(reduced_motion="reduce")
    assert not page.is_visible("#play")
    page.fill("#size", "1.5")  # and a change shows at once
    assert page.locator("#chart .main").get_attribute("d") == page.evaluate("linePath(now.visit, now.together.levels, now.scale)")


@pytest.mark.parametrize("width", [390, 800, 1440])
def test_nothing_moves_while_the_page_loads(browser, width):
    where = """() => ['.pack', '.never', '.body-figure', '.chart', '.cursor-row', '.controls']
        .map((q) => Math.round(document.querySelector(q).getBoundingClientRect().top))"""
    places = []
    for blocked in (True, False):
        tab = browser.new_page(viewport={"width": width, "height": 844})
        if blocked:  # the page as it looks before the scripts arrive
            tab.route("**/motion.js", lambda route: route.abort())
        tab.goto(PAGE)
        tab.wait_for_timeout(300)
        places.append(tab.evaluate(where))
        tab.close()
    assert places[0] == places[1]


def test_a_page_that_cannot_start_says_so(browser):
    tab = browser.new_page()
    tab.route("**/sim.js", lambda route: route.abort())
    tab.goto(PAGE)
    tab.locator("#stuck").wait_for(state="visible", timeout=8000)
    tab.close()
    tab = browser.new_page()
    tab.goto(PAGE)
    assert tab.locator("#stuck").count() == 0
    tab.close()
