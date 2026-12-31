/* Portraits that fill in as the work gets done.
 *
 * <span class="portrait" data-done="0.4"><img ...><canvas aria-hidden="true"></canvas></span>
 *
 * The photograph is an ordinary <img>. A canvas on top covers the part that is not done yet with
 * large blue squares of the same picture, and leaves the done part, counted from the top like the
 * leaderboard's portrait, uncovered. Without
 * data-done the share is not known and the photograph is left alone (the page dims it). Nothing is ever read back from the canvas, so photographs
 * from another site work without CORS. Without JavaScript the plain photograph shows.
 */
var PORTRAIT_COLUMNS = 20;

/** How many of *squares* stay covered. Unfinished work always shows, and so does work begun. */
function coveredSquares(done, squares) {
    if (!(done > 0)) return squares;
    if (done >= 1) return 0;
    return Math.min(squares - 1, Math.max(1, Math.round(squares * (1 - done))));
}

function fillPortraits(root) {
    var still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    var ground = getComputedStyle(document.documentElement).getPropertyValue('--bg');

    root.querySelectorAll('.portrait').forEach(function(box) {
        var photo = box.querySelector('img'), canvas = box.querySelector('canvas');
        var done = Math.max(0, Math.min(1, Number(box.dataset.done) || 0));
        var shown = still ? done : 0, frame = 0, last = 0;

        function paint(level) {
            if (box.dataset.done === undefined) return;
            var ratio = window.devicePixelRatio || 1;
            var width = Math.round(box.clientWidth * ratio), height = Math.round(box.clientHeight * ratio);
            if (!width || !height || !photo.naturalWidth) return;
            if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
            var pen = canvas.getContext('2d');
            pen.clearRect(0, 0, width, height);
            var columns = Number(box.dataset.columns) || PORTRAIT_COLUMNS;
            var rows = Math.max(1, Math.round(columns * height / width));
            var first = columns * rows - coveredSquares(level, columns * rows);
            if (first >= columns * rows) return;
            var w = width / columns, h = height / rows, gap = Math.max(1, w * 0.07);

            /* The same cut of the photo as object-fit: cover; object-position: 50% 15%. */
            var scale = Math.max(width / photo.naturalWidth, height / photo.naturalHeight);
            var cutW = width / scale, cutH = height / scale;
            var small = document.createElement('canvas');
            small.width = columns; small.height = rows;
            var tiny = small.getContext('2d');
            tiny.imageSmoothingQuality = 'high';
            tiny.drawImage(photo, (photo.naturalWidth - cutW) / 2, (photo.naturalHeight - cutH) * 0.15, cutW, cutH, 0, 0, columns, rows);

            pen.save();
            pen.beginPath();
            for (var i = first; i < columns * rows; i++) pen.rect((i % columns) * w, Math.floor(i / columns) * h, w + 0.5, h + 0.5);
            pen.fillStyle = ground;
            pen.fill();
            pen.beginPath();
            for (i = first; i < columns * rows; i++) {
                pen.rect((i % columns) * w + gap / 2, Math.floor(i / columns) * h + gap / 2, w - gap, h - gap);
            }
            pen.clip();
            pen.imageSmoothingEnabled = false;
            pen.drawImage(small, 0, 0, width, height);
            pen.globalCompositeOperation = 'color';
            pen.fillStyle = '#4a6596';
            pen.fillRect(0, 0, width, height);
            pen.globalCompositeOperation = 'multiply';
            pen.fillStyle = '#7188b4';
            pen.fillRect(0, 0, width, height);
            pen.restore();
        }

        function step(now) {
            shown = Math.min(done, shown + (last ? Math.min(now - last, 50) : 16) / 900);
            last = now;
            paint(shown);
            frame = shown < done ? requestAnimationFrame(step) : 0;
        }

        function start() {
            paint(shown);
            box.classList.add('is-ready');
            if (!frame && shown < done) frame = requestAnimationFrame(step);
        }

        photo.addEventListener('load', start);
        /* A thumbnail that Commons will not make at this size, then one that is missing altogether. */
        photo.addEventListener('error', function() {
            var next = photo.dataset.fallback;
            if (!next) { box.classList.add('is-ready'); return; }
            photo.dataset.fallback = next === box.dataset.unknown ? '' : box.dataset.unknown;
            photo.src = next;
        });
        if (photo.complete && photo.naturalWidth) start();
        else if (photo.complete && photo.getAttribute('src')) photo.dispatchEvent(new Event('error'));
        if (window.ResizeObserver) new ResizeObserver(function() { paint(shown); }).observe(box);
    });
}
