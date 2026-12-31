"""The dashboard in real browsers: portraits fill in with the work, and the next action is on the first screen."""

import importlib
import os
from datetime import UTC, datetime, timedelta
from urllib.parse import urlparse

import pytest

if os.environ.get("WIKIVISAGE_BROWSER_TESTS") == "1":
    # An explicitly enabled browser run must fail rather than silently skip.
    from playwright import sync_api as playwright
else:
    playwright = pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.browser

# (label, status, images, processed, (faces, classified, photos left, to send))
_PROJECTS = [
    ("Maximilian-Alexander von Württemberg-Hohenlohe", "active", 300, 300, (100, 60, 1420, 0)),
    ("Bo", "active", 300, 300, (100, 100, 0, 38)),
    ("Ada Lovelace", "active", 9000, 8999, (100, 0, 0, 0)),
    ("Donaudampfschifffahrtsgesellschaft", "active", 0, 0, None),
    ("Marie Curie", "completed", 10, 10, (10, 10, 0, 0)),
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
def open_dashboard(browser, flask_app, monkeypatch):
    module = importlib.import_module("app")
    contexts = []

    def open_page(viewport=(1280, 800), locale="en", projects=_PROJECTS, broken=()):
        rows = [
            {
                "id": n,
                "user_id": 1,
                "label": label,
                "wikidata_qid": "Q1",
                "commons_category": "C",
                "p18_thumb_url": f"https://upload.wikimedia.org/{n}/250px-{n}.svg",
                "status": status,
                "images_total": images,
                "images_processed": processed,
                "faces_confirmed": 0,
            }
            for n, (label, status, images, processed, _) in enumerate(projects, 1)
        ]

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
            if "COUNT(DISTINCT p.id)" in sql:
                return [{"cnt": len(rows)}]
            if "SELECT DISTINCT p.*" in sql:
                return [dict(row) for row in rows]
            counted = [(n, project[4]) for n, project in enumerate(projects, 1) if project[4]]
            if "AS photos_left" in sql:
                return [{"project_id": n, "faces": c[0], "classified": c[1], "photos_left": c[2]} for n, c in counted]
            if "AS to_send" in sql:
                return [{"project_id": n, "to_send": c[3]} for n, c in counted if c[3]]
            return ()

        monkeypatch.setattr(module, "execute_query", query)
        client = flask_app.test_client()
        client.set_cookie("locale", locale)
        with client.session_transaction() as session:
            session["user_id"] = 1
        thumbs = []

        def serve(route):
            parsed = urlparse(route.request.url)
            if parsed.hostname == "upload.wikimedia.org":
                width = parsed.path.rsplit("/", 1)[1].split("px-")[0]
                thumbs.append(width)
                if width in broken:
                    route.fulfill(status=404, body="")
                    return
                # A red photograph: covered squares are blue, so the two cannot be confused.
                svg = '<svg xmlns="http://www.w3.org/2000/svg" width="500" height="700"><rect width="500" height="700" fill="#d02010"/></svg>'
                route.fulfill(content_type="image/svg+xml", body=svg)
            elif parsed.hostname != "wikivisage.test":
                route.abort()
            else:
                response = client.get(parsed.path + ("?" + parsed.query if parsed.query else ""))
                route.fulfill(status=response.status_code, content_type=response.content_type, body=response.data)

        context = browser.new_context(
            viewport={"width": viewport[0], "height": viewport[1]}, service_workers="block", reduced_motion="reduce"
        )
        contexts.append(context)
        context.add_init_script("localStorage.setItem('cookie_consent', 'declined')")
        context.route("**/*", serve)
        page = context.new_page()
        page.thumbs = thumbs
        page.errors = []
        page.on("pageerror", lambda error: page.errors.append(str(error)))
        page.goto("http://wikivisage.test/dashboard")
        playwright.expect(page.locator(".portrait").first).to_have_class("portrait is-ready")
        return page

    yield open_page
    for context in contexts:
        context.close()


@pytest.mark.parametrize("locale", ["en", "nb", "es", "fr"])
@pytest.mark.parametrize("viewport", [(320, 700), (390, 844), (820, 1180), (1280, 720), (1440, 900)])
def test_the_next_action_is_on_the_first_screen(open_dashboard, viewport, locale):
    page = open_dashboard(viewport, locale)
    if viewport[0] > 320:  # the longest name needs four lines on the smallest phone
        playwright.expect(page.locator(".next .btn")).to_be_in_viewport(ratio=0.9)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    outside = page.evaluate(
        """() => [...document.querySelectorAll('.people .name, .people .label, .people .line, .people .btn')].filter(e => {
            if (e.closest('[inert]')) return false;  // the closed code drawer is clipped to nothing
            const range = document.createRange();
            range.selectNodeContents(e);
            const r = range.getBoundingClientRect(), p = e.parentElement.getBoundingClientRect();
            return r.left < p.left - 1 || r.right > p.right + 1;
        }).map(e => e.textContent)"""
    )
    assert outside == []
    assert page.errors == []


def _covered(page, index):
    """Share of a portrait under blue squares, measured on the canvas."""
    return (
        page.locator(".portrait canvas")
        .nth(index)
        .evaluate(
            """canvas => {
            const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
            let covered = 0;
            for (let i = 3; i < data.length; i += 4) if (data[i] > 250) covered++;
            return covered / (data.length / 4);
        }"""
        )
    )


def test_the_portrait_is_the_progress(open_dashboard, monkeypatch):
    # Reading the canvas back needs a same-origin picture, which the page itself never does.
    page = open_dashboard()
    page.evaluate(
        """() => document.querySelectorAll('.portrait').forEach(box => {
            const img = box.querySelector('img');
            box.replaceChild(document.createElement('canvas'), box.querySelector('canvas'));
            img.src = '/static/unknown-person.svg';
        })"""
    )
    page.wait_for_function(
        "[...document.querySelectorAll('.portrait img')].every(i => i.src.includes('unknown') && i.complete)"
    )
    page.evaluate("fillPortraits(document)")
    page.wait_for_timeout(200)
    shares = [_covered(page, n) for n in range(5)]
    assert shares[0] == pytest.approx(0.4, abs=0.01)  # up next, 60 of 100 classified
    assert shares[1] == 0  # everything classified, only sending is left
    assert shares[2] == shares[3] == 1  # nothing classified yet, no faces yet
    assert shares[4] == 0


def test_unfinished_work_always_shows(open_dashboard):
    page = open_dashboard()
    covered = "([done, squares]) => coveredSquares(done, squares)"
    assert page.evaluate(covered, [0, 500]) == 500
    assert page.evaluate(covered, [0.0001, 500]) == 499
    assert page.evaluate(covered, [0.9999, 500]) == 1
    assert page.evaluate(covered, [1, 500]) == 0


@pytest.mark.parametrize(("classified", "expected"), [(1, 499), (29_999, 1)])
def test_portrait_does_not_round_one_face_away(open_dashboard, classified, expected):
    page = open_dashboard(projects=[("Example", "active", 1, 1, (30_000, classified, 1, 0))])
    shown = page.locator(".portrait").get_attribute("data-done")
    assert float(shown) == classified / 30_000
    assert page.evaluate("done => coveredSquares(done, 500)", float(shown)) == expected


@pytest.mark.parametrize("broken", [("500",), ("500", "250")])
def test_a_missing_thumbnail_falls_back(open_dashboard, broken):
    page = open_dashboard(broken=broken)
    expected = "250px-" if broken == ("500",) else "unknown-person.svg"
    page.wait_for_function("part => document.querySelector('.next img').src.includes(part)", arg=expected)
    playwright.expect(page.locator(".next .portrait")).to_have_class("portrait is-ready")
    assert page.locator(".next img").evaluate("img => img.decode().then(() => img.naturalWidth)") > 0


@pytest.mark.parametrize("locale", ["en", "nb", "es", "fr"])
def test_the_open_code_form_fits_at_every_width(open_dashboard, locale):
    """It was cut off just above the phone layout, where it still slid out beside the button."""
    page = open_dashboard((1280, 800), locale)
    page.locator("#codeToggle").click()
    for width in (320, 390, 699, 700, 701, 760, 820, 900, 999, 1000, 1001, 1050, 1100, 1280):
        page.set_viewport_size({"width": width, "height": 800})
        page.wait_for_timeout(60)
        clip = page.locator(".code-clip").bounding_box()
        for part in (".code-drawer label", ".code", ".code-drawer .btn"):
            box = page.locator(part).bounding_box()
            assert box["x"] >= clip["x"] - 1 and box["x"] + box["width"] <= clip["x"] + clip["width"] + 1, (width, part)
            assert box["y"] + box["height"] <= clip["y"] + clip["height"] + 1, (width, part)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
        beside = page.locator(".start").bounding_box()["y"] + 40 > clip["y"]
        assert beside == (width > 1000), width


@pytest.mark.parametrize("viewport", [(1280, 800), (390, 844), (320, 700)])
def test_the_arrow_slides_out_eight_squares_that_fill_while_typing(open_dashboard, viewport):
    page = open_dashboard(viewport)
    toggle, field = page.locator("#codeToggle"), page.locator("#codeInput")
    assert page.locator(".code-drawer").evaluate("e => e.inert")
    toggle.click()
    playwright.expect(field).to_be_focused()
    page.wait_for_timeout(100)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    for part in (page.locator(".code"), page.locator(".code-drawer .btn")):
        playwright.expect(part).to_be_in_viewport(ratio=0.99)
    page.keyboard.type("aB-_9")
    assert page.locator(".code i.is-full").count() == 5
    assert page.locator(".code-drawer .btn.is-ready").count() == 0
    page.keyboard.type("xyZ!")
    assert field.input_value() == "aB-_9xyZ"  # upper and lower case matter
    assert page.locator(".code i.is-full").count() == 8
    assert page.locator(".code-drawer .btn.is-ready").count() == 1
    # Every letter lands in its square: the field did not scroll and its letters are one square apart.
    assert field.evaluate("e => e.scrollLeft") == page.locator(".code").evaluate("e => e.scrollLeft") == 0
    spacing = field.evaluate(
        """e => {
            const css = getComputedStyle(e), pen = document.createElement('canvas').getContext('2d');
            pen.font = css.font;
            return parseFloat(css.letterSpacing) + pen.measureText('0').width;
        }"""
    )
    assert spacing == pytest.approx(page.locator(".code").bounding_box()["width"] / 8, abs=0.5)


def test_a_half_typed_code_survives_a_stray_click_and_escape_closes(open_dashboard):
    page = open_dashboard()
    page.locator("#codeToggle").click()
    page.keyboard.type("abc")
    page.locator(".hello").click()
    playwright.expect(page.locator("#codeToggle")).to_have_attribute("aria-expanded", "true")
    page.locator("#codeInput").focus()
    page.keyboard.press("Escape")
    playwright.expect(page.locator("#codeToggle")).to_have_attribute("aria-expanded", "false")
    playwright.expect(page.locator("#codeToggle")).to_be_focused()
    page.locator("#codeToggle").click()
    page.locator("#codeInput").fill("")
    page.locator(".hello").click()
    playwright.expect(page.locator("#codeToggle")).to_have_attribute("aria-expanded", "false")


def test_a_pasted_code_loses_its_spaces_not_its_last_letter(open_dashboard):
    page = open_dashboard()
    page.locator("#codeToggle").click()
    page.locator("#codeInput").evaluate(
        """e => {
            const event = new Event('paste', {bubbles: true, cancelable: true});
            event.clipboardData = {getData: () => ' aB-_9xyZ\\n'};
            e.dispatchEvent(event);
        }"""
    )
    assert page.locator("#codeInput").input_value() == "aB-_9xyZ"
    assert page.locator(".code i.is-full").count() == 8


def test_a_new_user_gets_one_question_and_one_button(open_dashboard):
    page = open_dashboard((390, 844), projects=[])
    playwright.expect(page.locator("h1")).to_have_text("Who do you want to find?")
    playwright.expect(page.locator(".people a.btn")).to_have_count(1)
    playwright.expect(page.locator(".people a.btn")).to_be_in_viewport()
