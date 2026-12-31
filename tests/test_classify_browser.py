"""Exercise the classify page (reference portrait, close-ups, face frames, answers) in real browsers."""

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

_DET = (960, 640)
# (left, top, right, bottom) in detection space, one of them in the photo's corner.
_GROUP = [(5, 4, 45, 54), (200, 150, 240, 205), (500, 180, 545, 240), (800, 300, 850, 370)]
_VIEWPORTS = [
    (1440, 900),
    (1280, 680),
    (1280, 600),
    (1280, 500),
    (1024, 768),
    (932, 430),
    (768, 1024),
    (390, 844),
    (360, 740),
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
def open_classify(browser, flask_app, monkeypatch):
    """Factory: open the real classify page with mocked rows. ``page.posts`` lists the API calls."""
    module = importlib.import_module("app")
    contexts = []

    def open_page(
        boxes,
        viewport=(1440, 900),
        det=_DET,
        locale="en",
        label="Ada Lovelace",
        portrait=True,
        broken=(),
        api=None,
        touch=False,
        held=False,
    ):
        project = {
            "id": 1,
            "user_id": 1,
            "label": label,
            "wikidata_qid": "Q7259",
            "p18_thumb_url": "https://upload.wikimedia.org/portrait.svg" if portrait else None,
        }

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
            if "COUNT(DISTINCT i.id)" in sql:
                return [{"cnt": 47}]
            if "SELECT DISTINCT i.id" in sql:
                return [
                    {
                        "image_id": 9,
                        "file_title": "File:Group photo with a rather long descriptive file name, 1843.jpg",
                        "commons_page_id": 1,
                        "detection_width": det[0],
                        "detection_height": det[1],
                    }
                ]
            if sql.startswith("SELECT f.id AS face_id"):
                return [
                    {
                        "face_id": 100 + i,
                        "bbox_left": b[0],
                        "bbox_top": b[1],
                        "bbox_right": b[2],
                        "bbox_bottom": b[3],
                        "confidence": None,
                    }
                    for i, b in enumerate(boxes)
                ]
            return ()

        monkeypatch.setattr(module, "execute_query", query)
        monkeypatch.setattr(module, "get_project_for_actor", lambda *args: project)
        client = flask_app.test_client()
        client.set_cookie("locale", locale)
        with client.session_transaction() as session:
            session["user_id"] = 1
            session["last_classify"] = {"action": "skip", "project_id": 1, "image_id": 3, "face_ids": []}
        posts = []
        waiting = []  # photo requests kept unanswered until page.release()

        def serve(route):
            parsed = urlparse(route.request.url)
            if parsed.hostname == "upload.wikimedia.org":
                name = "portrait" if "portrait" in parsed.path else "photo"
                if name in broken:
                    route.fulfill(status=404, body="")
                    return
                w, h = (250, 330) if name == "portrait" else (1280, round(1280 * det[1] / det[0]))
                svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"><rect width="{w}" height="{h}" fill="#887"/></svg>'
                if held and name == "photo":
                    waiting.append((route, svg))
                    return
                route.fulfill(content_type="image/svg+xml", body=svg)
            elif parsed.hostname != "wikivisage.test":
                route.abort()
            elif route.request.method == "POST":
                fields = dict(
                    re.findall(r'name="(\w+)"\r\n\r\n(.*?)\r\n', (route.request.post_data_buffer or b"").decode())
                )
                posts.append((parsed.path, fields))
                status, body = api or (200, {"status": "ok"})
                route.fulfill(status=status, json=body)
            else:
                response = client.get(parsed.path + ("?" + parsed.query if parsed.query else ""))
                route.fulfill(status=response.status_code, content_type=response.content_type, body=response.data)

        context = browser.new_context(
            viewport={"width": viewport[0], "height": viewport[1]}, has_touch=touch, service_workers="block"
        )
        contexts.append(context)
        # The cookie banner would cover the bottom of a phone screen.
        context.add_init_script("localStorage.setItem('cookie_consent', 'declined')")
        context.route("**/*", serve)
        page = context.new_page()
        page.posts = posts
        page.errors = []
        page.on("pageerror", lambda error: page.errors.append(str(error)))

        def release():
            nonlocal held
            held = False
            for route, svg in waiting:
                route.fulfill(content_type="image/svg+xml", body=svg)

        page.release = release
        if held:
            page.goto("http://wikivisage.test/project/1/classify", wait_until="domcontentloaded")
            return page
        page.goto("http://wikivisage.test/project/1/classify")
        playwright.expect(page.locator("#imageWrapper")).to_have_class(re.compile("loaded"))
        return page

    yield open_page
    for context in contexts:
        context.close()


@pytest.mark.parametrize("viewport", _VIEWPORTS)
@pytest.mark.parametrize("boxes", [_GROUP[1:2], _GROUP], ids=["single", "group"])
def test_every_answer_is_on_screen_without_scrolling(open_classify, viewport, boxes):
    """The old page put the answers below the photo, off screen on an ordinary laptop."""
    # French has the longest labels.
    page = open_classify(boxes, viewport=viewport, locale="fr", label="Maximilian-Alexander von Hohenlohe")
    for control in page.locator(".decide button").all():
        playwright.expect(control).to_be_in_viewport(ratio=0.99)
        assert control.evaluate("e => e.scrollWidth <= e.clientWidth"), control.inner_text()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert page.errors == []


@pytest.mark.parametrize("det", [(960, 640), (640, 960), (960, 200)], ids=["landscape", "portrait", "panorama"])
def test_answers_do_not_move_with_the_shape_of_the_photo(open_classify, det):
    page = open_classify([(100, 40, 160, 120)], det=det)
    box = page.locator(".answer-yes").bounding_box()
    page_ref = open_classify([(100, 40, 160, 120)], det=(960, 960))
    assert box == page_ref.locator(".answer-yes").bounding_box()


@pytest.mark.parametrize("viewport", [(1440, 900), (390, 844)])
def test_frames_and_close_ups_show_the_detected_face(open_classify, viewport):
    page = open_classify(_GROUP, viewport=viewport)
    geometry = page.evaluate(
        """() => {
            const photo = document.getElementById('classifyImg').getBoundingClientRect();
            return [...document.querySelectorAll('.face-box')].map(box => {
                const frame = box.getBoundingClientRect();
                const crop = document.querySelector('[data-crop-for="' + box.dataset.faceId + '"]');
                const win = crop.getBoundingClientRect(), img = crop.querySelector('img').getBoundingClientRect();
                const toDet = r => [(r.left - photo.left) / photo.width, (r.top - photo.top) / photo.height,
                                    (r.right - photo.left) / photo.width, (r.bottom - photo.top) / photo.height];
                const inCrop = [(win.left - img.left) / img.width, (win.top - img.top) / img.height,
                                (win.right - img.left) / img.width, (win.bottom - img.top) / img.height];
                return {frame: toDet(frame), crop: inCrop, aspect: img.width / img.height};
            });
        }"""
    )
    for (left, top, right, bottom), found in zip(_GROUP, geometry, strict=True):
        face = (left / _DET[0], top / _DET[1], right / _DET[0], bottom / _DET[1])
        for shown in (found["frame"], found["crop"]):
            # The whole face is inside, on both the photo and the close-up.
            assert shown[0] <= face[0] and shown[1] <= face[1] and shown[2] >= face[2] and shown[3] >= face[3]
        # Centred on the face, and the close-up never runs past the photo's edge.
        assert (found["frame"][0] + found["frame"][2]) / 2 == pytest.approx((face[0] + face[2]) / 2, abs=0.003)
        assert min(found["crop"]) >= -0.01 and max(found["crop"]) <= 1.01
        # Not squeezed: the window's border makes this slightly inexact.
        assert found["aspect"] == pytest.approx(_DET[0] / _DET[1], rel=0.03)


@pytest.mark.parametrize("det, box", [((960, 200), (250, 10, 450, 190)), ((200, 960), (10, 225, 190, 525))])
def test_close_up_uses_padding_rather_than_cutting_off_a_face(open_classify, det, box):
    page = open_classify([box], det=det)
    window = page.locator(".compare .crop")
    picture = window.locator("img").bounding_box()
    crop = window.bounding_box()
    sx, sy = picture["width"] / det[0], picture["height"] / det[1]
    left, top, right, bottom = box
    assert crop["x"] <= picture["x"] + left * sx
    assert crop["y"] <= picture["y"] + top * sy
    assert crop["x"] + crop["width"] >= picture["x"] + right * sx
    assert crop["y"] + crop["height"] >= picture["y"] + bottom * sy
    dimension = "height" if det[0] > det[1] else "width"
    assert picture[dimension] < crop[dimension]  # the photo doesn't fill the window


def test_pointing_at_a_close_up_lights_the_same_face_in_the_photo(open_classify):
    page = open_classify(_GROUP)
    page.locator(".face-card").nth(2).hover()
    assert page.locator(".face-box.is-lit").evaluate_all("els => els.map(e => e.dataset.faceId)") == ["102"]
    page.locator(".face-box").nth(1).hover()
    assert page.locator(".face-card.is-lit").evaluate_all("els => els.map(e => e.dataset.faceId)") == ["101"]
    page.locator(".face-card").nth(3).focus()
    playwright.expect(page.locator(".face-box").nth(3)).to_have_class(re.compile("is-lit"))


@pytest.mark.parametrize(
    ("boxes", "act", "expected"),
    [
        (_GROUP, lambda p: p.locator(".face-card").nth(2).click(), "102"),
        (_GROUP, lambda p: p.locator(".face-box").nth(1).click(), "101"),
        (_GROUP, lambda p: p.keyboard.press("4"), "103"),
        (_GROUP, lambda p: p.keyboard.press("n"), "none"),
        (_GROUP[1:2], lambda p: p.locator(".answer-yes").click(), "100"),
        (_GROUP[1:2], lambda p: p.locator(".answer-no").click(), "none"),
        (_GROUP[1:2], lambda p: p.keyboard.press("y"), "100"),
    ],
    ids=["close-up", "photo", "digit", "none-key", "yes", "no", "yes-key"],
)
def test_each_way_of_answering_sends_that_answer(open_classify, boxes, act, expected):
    page = open_classify(boxes)
    with page.expect_navigation():
        act(page)
    assert [(path, fields["selected_face_id"]) for path, fields in page.posts] == [("/api/classify", expected)]


def test_a_failed_save_gives_the_page_back(open_classify):
    page = open_classify(_GROUP, api=(409, {"error": "taken"}))
    page.locator(".face-card").first.click()
    playwright.expect(page.locator("#inline-alert")).to_be_visible()
    playwright.expect(page.locator("#loadingOverlay")).to_be_hidden()
    assert page.locator(".is-chosen, .is-busy").count() == 0
    page.locator(".face-card").nth(1).click()
    playwright.expect(page.locator("#loadingOverlay")).to_be_hidden()
    assert len(page.posts) == 2


@pytest.mark.parametrize("det", [(960, 640), (640, 960)], ids=["bars above", "bars beside"])
def test_a_drawn_box_lands_where_it_was_drawn(open_classify, det):
    """The photo floats inside the stage, so its offset must not leak into the saved box."""
    page = open_classify(_GROUP[1:2], det=det)
    page.locator("#btnDrawFace").click()
    playwright.expect(page.locator("#drawHint")).to_be_visible()
    photo = page.locator("#classifyImg").bounding_box()
    scale = photo["width"] / det[0]
    page.mouse.move(photo["x"] + 300 * scale, photo["y"] + 320 * scale)
    page.mouse.down()
    page.mouse.move(photo["x"] + 420 * scale, photo["y"] + 470 * scale, steps=4)
    with page.expect_navigation():
        page.mouse.up()
    path, fields = page.posts[0]
    assert path == "/api/manual-face"
    drawn = [int(fields[f"bbox_{side}"]) for side in ("left", "top", "right", "bottom")]
    assert drawn == pytest.approx([300, 320, 420, 470], abs=3)


@pytest.mark.parametrize("viewport", [(1440, 900), (390, 844)])
@pytest.mark.parametrize("det", [(960, 640), (640, 960)], ids=["landscape", "portrait"])
def test_drawing_puts_nothing_on_top_of_the_photo(open_classify, viewport, det):
    """The instruction used to float over the photo and hide the part to draw on."""
    page = open_classify([(200, 150, 240, 205)], viewport=viewport, det=det, locale="fr")
    before = page.locator("#classifyImg").bounding_box()
    page.locator("#btnDrawFace").click()
    hint = page.locator("#drawHint")
    playwright.expect(hint).to_be_visible()
    photo = page.locator("#classifyImg").bounding_box()
    assert hint.bounding_box()["y"] >= photo["y"] + photo["height"]
    # The photo keeps its size, so what the user was looking at does not jump.
    assert (photo["width"], photo["height"]) == pytest.approx((before["width"], before["height"]), abs=1)


def test_escape_leaves_drawing_without_saving(open_classify):
    page = open_classify(_GROUP)
    page.locator("#btnDrawFace").click()
    page.keyboard.press("Escape")
    playwright.expect(page.locator("#drawHint")).to_be_hidden()
    assert page.locator("#btnDrawFace").get_attribute("aria-pressed") == "false"
    assert page.posts == []


def test_numbers_can_be_hidden_and_the_choice_is_remembered(open_classify):
    page = open_classify(_GROUP)
    playwright.expect(page.locator(".face-label").first).to_be_visible()
    page.keyboard.press("h")
    playwright.expect(page.locator(".face-label").first).to_be_hidden()
    playwright.expect(page.locator("#btnToggleLabels")).to_contain_text("Show numbers")
    page.reload()
    playwright.expect(page.locator(".face-label").first).to_be_hidden()


@pytest.mark.parametrize("case", ["none on record", "fails to load"])
def test_the_page_works_without_a_reference_portrait(open_classify, case):
    kwargs = {"portrait": False} if case == "none on record" else {"broken": ("portrait",)}
    page = open_classify(_GROUP[1:2], **kwargs)
    playwright.expect(page.locator(".ref")).to_have_count(0)
    playwright.expect(page.locator(".compare .crop")).to_be_visible()


def _try_every_answer(page):
    for key in ("1", "2", "n", "y", "ArrowLeft", "ArrowRight"):
        page.keyboard.press(key)
    page.evaluate("document.querySelectorAll('.answer, .face-card, .face-box').forEach(e => e.click())")
    page.wait_for_timeout(100)


@pytest.mark.parametrize("boxes", [_GROUP[1:2], _GROUP], ids=["single", "group"])
def test_no_answer_is_saved_for_a_photo_that_failed(open_classify, boxes):
    page = open_classify(boxes, broken=("photo",))
    playwright.expect(page.locator("#inline-alert")).to_be_visible()
    _try_every_answer(page)
    assert page.posts == []
    for button in page.locator(".answer, .face-card, #btnDrawFace").all():
        playwright.expect(button).to_be_disabled()
    # The way out still works.
    playwright.expect(page.locator("#undoBtn")).to_be_enabled()
    with page.expect_navigation(url="**skip_image_id=9**"):
        page.locator(".skip").click()


def test_no_answer_is_saved_before_the_photo_arrives(open_classify):
    page = open_classify(_GROUP, held=True)
    playwright.expect(page.locator(".answer-no")).to_be_disabled()
    _try_every_answer(page)
    assert page.posts == []
    page.release()
    playwright.expect(page.locator(".answer-no")).to_be_enabled()
    with page.expect_navigation():
        page.keyboard.press("2")
    assert [fields["selected_face_id"] for _, fields in page.posts] == ["101"]


def test_the_project_label_is_text_not_markup(open_classify):
    page = open_classify(_GROUP[1:2], label="<i id='x'>100%</i>")
    assert page.locator("h1 #x").count() == 0
    playwright.expect(page.locator("h1")).to_have_text("Is this <i id='x'>100%</i>?")
