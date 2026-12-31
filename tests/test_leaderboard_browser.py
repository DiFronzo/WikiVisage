"""The leaderboard in real browsers: the portrait is shared out fairly and nothing needs sideways scrolling."""

import importlib
import os
import re
from datetime import UTC, datetime, timedelta
from urllib.parse import urlparse

import pytest

if os.environ.get("WIKIVISAGE_BROWSER_TESTS") == "1":
    # An explicitly enabled browser run must fail rather than silently skip.
    from playwright import sync_api as playwright
else:
    playwright = pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.browser

_PEOPLE = [
    ("Premeditated", 1182340, 941020),
    ("Kjetil r", 129800, 39110),
    ("Donaudampfschifffahrtsgesellschaftskapitän", 91200, 20440),
    ("Ein sehr langer Benutzername aus Mecklenburg-Vorpommern", 41000, 19800),
    ("Donaudampfschifffahrtselektrizitätenhauptbetriebswerk", 3211, 800),
    ("tester", 40, 2),
    ("Bo", 1, 0),
]


@pytest.fixture(autouse=True)
def no_redis(monkeypatch):
    monkeypatch.setenv("WIKIVISAGE_REDIS_URL", "memory://")


@pytest.fixture(scope="module", params=["chromium", "webkit"])
def browser(request):
    with playwright.sync_playwright() as runtime:
        instance = getattr(runtime, request.param).launch()
        yield instance
        instance.close()


@pytest.fixture
def open_board(browser, flask_app, monkeypatch):
    module = importlib.import_module("app")
    contexts = []

    def open_page(width, locale="en", people=None, height=800, touch=False):
        def query(sql, params=None, fetch=True):
            if "FROM users WHERE id = %s" in sql:
                return [
                    {
                        "id": 1,
                        "wiki_username": "tester",
                        "access_token": "token",
                        "refresh_token": "refresh",
                        "token_expires_at": datetime.now(UTC) + timedelta(hours=4),
                    }
                ]
            if "AS classifications" in sql:
                return [
                    {"wiki_username": n, "classifications": c, "sdc_tags": s}
                    for n, c, s in (_PEOPLE if people is None else people)
                ]
            return ()

        monkeypatch.setattr(module, "execute_query", query)
        client = flask_app.test_client()
        client.set_cookie("locale", locale)
        with client.session_transaction() as session:
            session["user_id"] = 1

        def serve(route):
            parsed = urlparse(route.request.url)
            if parsed.hostname != "wikivisage.test":
                route.abort()
                return
            response = client.get(parsed.path + ("?" + parsed.query if parsed.query else ""))
            route.fulfill(status=response.status_code, content_type=response.content_type, body=response.data)

        context = browser.new_context(
            viewport={"width": width, "height": height},
            service_workers="block",
            reduced_motion="reduce",
            has_touch=touch,
        )
        contexts.append(context)
        context.route("**/*", serve)
        page = context.new_page()
        if touch:  # WebKit on a desktop always reports hover, so say what a phone would
            page.add_init_script(
                "const real = window.matchMedia; window.matchMedia = q => q === '(hover: none)' ? {matches: true} : real(q)"
            )
        page.goto("http://wikivisage.test/leaderboard")
        return page

    yield open_page
    for context in contexts:
        context.close()


@pytest.mark.parametrize("locale", ["en", "nb", "es", "fr"])
@pytest.mark.parametrize("width", [320, 390, 820, 1280])
def test_nothing_sticks_out_sideways(open_board, width, locale):
    """The old table hid the total, the number people are ranked by, off the side of a phone."""
    page = open_board(width, locale)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    outside = page.evaluate(
        """() => [...document.querySelectorAll('.drawn, .drawn *')].filter(e => {
            const range = document.createRange();
            range.selectNodeContents(e);
            const r = range.getBoundingClientRect();
            return r.width && (r.left < -1 || r.right > innerWidth + 1);
        }).map(e => e.textContent.trim().slice(0, 40))"""
    )
    assert outside == []
    # No word of the heading is broken to make it fit.
    assert page.locator("h1").evaluate(
        "e => { e.style.overflowWrap = 'normal'; return e.scrollWidth <= e.clientWidth; }"
    )
    # The name and the total never run into each other.
    assert page.locator(".name").evaluate_all(
        """rows => rows.every(row => {
            const range = document.createRange();
            range.selectNodeContents(row.querySelector('.who'));
            return range.getBoundingClientRect().right <= row.querySelector('.total').getBoundingClientRect().left;
        })"""
    )


@pytest.mark.parametrize("width", [320, 390, 820, 1280])
def test_a_higher_place_is_never_set_smaller(open_board, width):
    page = open_board(
        width, people=[("Premeditated", 9, 0), ("Bo", 8, 0), ("Kjetil r", 7, 0), ("Ann", 6, 0), ("Cy", 5, 0)]
    )
    sizes = page.locator(".who").evaluate_all("els => els.map(e => parseFloat(getComputedStyle(e).fontSize))")
    assert sizes == sorted(sizes, reverse=True)
    if width > 320:  # there every name is at the smallest size
        assert sizes[0] > sizes[1] > sizes[-1]
    # No word is broken: the first name stays on one line.
    assert page.locator(".who").first.evaluate("e => e.getClientRects().length") == 1
    assert page.locator(".who").first.evaluate("e => e.offsetHeight / parseFloat(getComputedStyle(e).fontSize)") < 1.5


def test_the_portrait_is_shared_out_in_proportion(open_board, flask_app):
    page = open_board(1280)
    squares = page.evaluate("PORTRAIT_SQUARES")
    assert squares == importlib.import_module("app").PORTRAIT_SQUARES
    share = "([totals, squares]) => shareSquares(totals, squares)"
    # Few contributions: one square each, the rest of the face stays blank.
    assert page.evaluate(share, [[7, 2, 1], squares]) == [7, 2, 1]
    # Many: every square is taken, in proportion, and the smallest still gets one.
    shares = page.evaluate(share, [[3_000_000, 1_000_000, 1], squares])
    assert sum(shares) == squares and shares[-1] == 1
    assert shares[0] / shares[1] == pytest.approx(3, rel=0.01)
    assert sum(page.evaluate(share, [[1000] * 100, squares])) == squares


def _colours(page):
    """How many canvas pixels are teal (yours), white (others) and faint or blank."""
    return page.locator("#portrait").evaluate(
        """canvas => {
            const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
            const found = {teal: 0, white: 0, faint: 0};
            for (let i = 0; i < data.length; i += 4) {
                if (!data[i + 3]) continue;
                const [r, g, b, a] = data.slice(i, i + 4);
                if (a < 200 || (r < 60 && g < 80)) found.faint++;
                else if (r < 60) found.teal++;
                else found.white++;
            }
            return found;
        }"""
    )


def test_the_users_own_part_is_teal_and_a_quiet_day_leaves_blanks(open_board):
    page = open_board(1280, people=[("Ann", 1500, 0), ("tester", 1000, 0)])
    page.wait_for_function("document.getElementById('portrait').width > 300")
    page.wait_for_timeout(100)
    found = _colours(page)
    assert found["teal"] > 1000 and found["white"] > 1000 and found["faint"] > 1000
    playwright.expect(page.locator(".foot")).to_contain_text("are still blank")


def test_an_empty_board_shows_the_face_waiting(open_board):
    page = open_board(390, people=[])
    page.wait_for_timeout(100)
    found = _colours(page)
    assert found["faint"] > 1000 and found["teal"] == found["white"] == 0
    assert page.locator(".name").count() == 0


def test_pointing_at_a_name_lights_that_part_and_leaving_restores_the_note(open_board):
    page = open_board(1280)
    note = page.locator("#portraitNote")
    before = note.inner_text()
    page.locator(".name").nth(1).hover()
    playwright.expect(note).to_contain_text("Kjetil r: 6.8%")
    playwright.expect(page.locator(".name.is-lit")).to_have_count(1)
    page.wait_for_timeout(100)
    assert _colours(page)["faint"] > 1000
    page.mouse.move(5, 5)
    playwright.expect(page.locator(".is-lit, .has-lit")).to_have_count(0)
    assert note.inner_text() == before


def test_scrolling_a_phone_lights_each_part_in_turn_without_a_jump(open_board):
    people = [(f"Person {n}", 100 - n, 0) for n in range(30)]
    page = open_board(390, people=people, touch=True)
    height = page.locator(".face").bounding_box()["height"]
    seen = []
    for y in range(0, 3400, 60):
        page.evaluate("y => scrollTo(0, y)", y)
        page.wait_for_timeout(30)
        seen += page.locator(".name.is-lit .rank").all_inner_texts()
        assert page.locator(".face").bounding_box()["height"] == pytest.approx(height, abs=1)
    ranks = [int(rank) for rank in seen]
    assert ranks == sorted(ranks)
    assert ranks[0] <= 3 and ranks[-1] == 30


def test_a_username_is_text_not_markup(open_board):
    name = "<img src=x onerror=boom()>"
    page = open_board(1280, people=[(name, 5, 0)])
    page.locator(".name").first.hover()
    playwright.expect(page.locator("#portraitNote strong")).to_have_text(name)
    assert page.locator(".drawn img").count() == 0


def test_show_my_place_goes_to_the_users_row(open_board):
    page = open_board(390)
    page.locator('a[href="#me"]').click()
    row = page.locator(".name.is-me")
    playwright.expect(row).to_have_id("me")
    playwright.expect(row).to_have_text(re.compile("tester"))
    # Below the face that stays on top, and on screen.
    face = page.locator(".face").bounding_box()
    box = row.bounding_box()
    assert box["y"] >= face["y"] + face["height"] - 20 and box["y"] + box["height"] <= 800
