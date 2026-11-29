"""Screenshots of the viewer's standings and Watch pages on the desktop and phone profiles of viewer_bench.py.

    python bench/viewer_shots.py runs --run RUN --match MATCH_ID --prefix after [--code DIR] [--chromium PATH]

Writes PREFIX-{board,watch}-{desktop,phone}.png (the first screen) and PREFIX-board-phone-full.png (the whole
page) into bench/screenshots/.
"""
from __future__ import annotations

import argparse
import sys
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from viewer_bench import PROFILES, free_port, start_server, warm  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('runs')
    ap.add_argument('--run', required=True)
    ap.add_argument('--match', required=True)
    ap.add_argument('--prefix', required=True)
    ap.add_argument('--code', default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument('--python', default=None)
    ap.add_argument('--chromium', default=None)
    ap.add_argument('--out', default=str(Path(__file__).resolve().parent / 'screenshots'))
    ap.add_argument('--wait', default='', help='extra selector to wait for on the standings page')
    a = ap.parse_args(argv)
    from playwright.sync_api import sync_playwright
    code = Path(a.code).resolve()
    py = a.python or (str(code / '.venv' / 'bin' / 'python') if (code / '.venv' / 'bin' / 'python').exists() else sys.executable)
    port = free_port()
    server = start_server(code, Path(a.runs).resolve(), port, py)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        warm(port, a.run)
        base = f'http://127.0.0.1:{port}'
        enc = urllib.parse.quote(a.run, safe='')
        pages = {'board': f'{base}/#/r/{enc}', 'watch': f'{base}/#/r/{enc}/m/{urllib.parse.quote(a.match, safe="")}?deal=2'}
        with sync_playwright() as p:
            kw = {'executable_path': a.chromium, 'args': ['--no-sandbox', '--no-zygote']} if a.chromium else {}
            browser = p.chromium.launch(**kw)
            for prof, opts in PROFILES.items():
                opts = {k: v for k, v in opts.items() if k != 'cpu'}
                for kind, url in pages.items():
                    ctx = browser.new_context(**opts)
                    page = ctx.new_page()
                    page.goto(url)
                    page.wait_for_selector('.ptable' if kind == 'watch' else (a.wait or '.rs-standings, .results-stack, [data-bench="standings"]'), timeout=180000)
                    page.wait_for_timeout(1500)
                    page.screenshot(path=str(out / f'{a.prefix}-{kind}-{prof}.png'))
                    if kind == 'board' and prof == 'phone':
                        page.screenshot(path=str(out / f'{a.prefix}-{kind}-{prof}-full.png'), full_page=True)
                    ctx.close()
            browser.close()
    finally:
        server.terminate()


if __name__ == '__main__':
    main()
