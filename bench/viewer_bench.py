"""Load and render timings for the web viewer, in a real headless Chromium (Playwright).

Starts `python -m poker_arena view RUNS_DIR` from a given checkout, opens the standings and the Watch page of one
matchup on a desktop and a phone profile, and records, from inside the page (performance.now(), measured from
navigation start):

  standings   time until the standings are on screen
  result      time until the matchup's result is on screen (the first of: `[data-bench=result]`, the scoreboard)
  watch       time until the Watch page shows the table
  deal        latency of one deal switch (→ key) until the new deal is painted
  step        latency of one replay step (. key) until it is painted
  api         bytes and fetch time of each /api answer
  longtasks   main-thread tasks over 50 ms during the deal switches

Each sample is a fresh browser context against a warm server (its ratings, and where the server has them its
report and play-quality caches, filled once before timing). With --cache cold (the default) the browser cache is
off; with --cache warm each sample loads the page once, leaves it, and times a second visit with the browser's
cache on (the server still answers every /api call). The phone profile is a 390x844 touch screen with the CPU
slowed 4x.

    python bench/viewer_bench.py runs --run RUN --match MATCH_ID [--code DIR] [--samples 10] [--cache cold,warm] [--chromium PATH]

Needs `pip install playwright` and a Chromium (`playwright install chromium`, or --chromium PATH). Prints a JSON
report; --out writes it to a file.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

PROFILES = {
    'desktop': dict(viewport={'width': 1440, 'height': 900}, device_scale_factor=1, cpu=1),
    'phone': dict(viewport={'width': 390, 'height': 844}, device_scale_factor=3, is_mobile=True, has_touch=True, cpu=4,
                  user_agent='Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 '
                             '(KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1'),
}

# Records, from navigation start, when each selector first appears; and every long task.
MARKS = r"""
(() => {
  const want = {
    standings: '.rs-standings, .results-stack, [data-bench="standings"]',
    result: '[data-bench="result"], .scorebar .sb-score b',
    watch: '.ptable',
  };
  window.__marks = {};
  window.__long = [];
  const check = () => {
    for (const [k, sel] of Object.entries(want)) if (!(k in window.__marks) && document.querySelector(sel)) window.__marks[k] = performance.now();
  };
  new MutationObserver(check).observe(document, { childList: true, subtree: true });
  try { new PerformanceObserver(l => { for (const e of l.getEntries()) window.__long.push(e.duration); }).observe({ type: 'longtask', buffered: true }); } catch (e) {}
})();
"""

# One interaction: press a key, wait until `probe` reports something new, then two frames (layout + paint).
INTERACT = r"""
async ([key, probe, n, reset]) => {
  const read = () => { const el = document.querySelector(probe); return el ? el.textContent + '|' + (el.dataset.k || '') : ''; };
  const frame = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
  const out = [];
  window.__long = [];
  for (let i = 0; i < n; i++) {
    if (reset && document.querySelector(probe)?.textContent.startsWith('End')) { document.querySelector(reset)?.click(); await frame(); }
    const before = read();
    const t0 = performance.now();
    document.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true }));
    const until = t0 + 5000;
    while (read() === before && performance.now() < until) await new Promise(r => setTimeout(r, 0));
    await frame();
    out.push(performance.now() - t0);
    await new Promise(r => setTimeout(r, 30));
  }
  return { ms: out, long: window.__long.slice() };
}
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def start_server(code: Path, runs: Path, port: int, python: str) -> subprocess.Popen:
    env = dict(os.environ, PYTHONPATH=str(code))
    proc = subprocess.Popen([python, '-m', 'poker_arena', 'view', str(runs), '--port', str(port)],
                            cwd=str(code), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/api/runs', timeout=2).read()
            return proc
        except Exception:
            time.sleep(0.1)
    proc.kill()
    raise SystemExit('viewer did not start')


def warm(port: int, run: str) -> None:
    """Fill the server's caches (computed off the request path) before anything is timed: the ratings, and the
    report and play-quality answers where this checkout's server has them (an older one answers 404)."""
    for name in ('ratings', 'report', 'quality'):
        url = f'http://127.0.0.1:{port}/api/{name}?run={urllib.parse.quote(run)}'
        for _ in range(2400):
            try:
                d = json.loads(urllib.request.urlopen(url, timeout=60).read())
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    break
                raise
            if not d.get('pending') and (not d.get('cache') or d['cache'].get('fresh')):
                break
            time.sleep(0.5)


def summary(xs: list[float]) -> dict:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {}
    p95 = xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]
    return {'median': round(statistics.median(xs), 1), 'p95': round(p95, 1), 'n': len(xs)}


def measure(browser, base: str, run: str, match: str, prof: dict, samples: int, steps: int, cache: str = 'cold') -> dict:
    opts = {k: v for k, v in prof.items() if k != 'cpu'}
    res = {k: [] for k in ('standings', 'result_board', 'watch', 'result_watch', 'deal', 'step', 'longtask_ms', 'heap_mb')}
    api: dict[str, list] = {}
    for _ in range(samples):
        for page_kind in ('board', 'watch'):
            ctx = browser.new_context(**opts)
            page = ctx.new_page()
            cdp = ctx.new_cdp_session(page)
            cdp.send('Network.setCacheDisabled', {'cacheDisabled': cache == 'cold'})
            if prof['cpu'] > 1:
                cdp.send('Emulation.setCPUThrottlingRate', {'rate': prof['cpu']})
            page.add_init_script(MARKS)
            enc = urllib.parse.quote(run, safe='')
            url = f'{base}/#/r/{enc}' if page_kind == 'board' else f'{base}/#/r/{enc}/m/{urllib.parse.quote(match, safe="")}?deal=1'
            key = 'standings' if page_kind == 'board' else 'watch'
            if cache == 'warm':  # a first visit fills the browser cache; the second one is timed
                page.goto(url)
                page.wait_for_function(f'window.__marks && "{key}" in window.__marks', timeout=120000)
                page.goto('about:blank')
            page.goto(url)
            page.wait_for_function(f'window.__marks && "{key}" in window.__marks', timeout=120000)
            page.wait_for_timeout(300)
            marks = page.evaluate('window.__marks')
            if page_kind == 'board':
                res['standings'].append(marks.get('standings'))
                res['result_board'].append(marks.get('result'))
            else:
                res['watch'].append(marks.get('watch'))
                res['result_watch'].append(marks.get('result'))
                d = page.evaluate(INTERACT, ['ArrowRight', '.deal-title h2', steps, None])
                res['deal'] += d['ms']
                res['longtask_ms'].append(sum(d['long']))
                s = page.evaluate(INTERACT, ['.', '.step-text', steps, '[data-ctl="start"]'])
                res['step'] += s['ms']
                heap = page.evaluate('performance.memory ? performance.memory.usedJSHeapSize : null')
                if heap:
                    res['heap_mb'].append(heap / 1e6)
            for e in page.evaluate("performance.getEntriesByType('resource').filter(e => e.name.includes('/api/')).map(e => [e.name, e.encodedBodySize, e.duration])"):
                name = e[0].split('/api/')[1].split('?')[0]
                api.setdefault(name, []).append((e[1], e[2]))
            ctx.close()
    out = {k: summary(v) for k, v in res.items()}
    out['api'] = {k: {'kb': round(statistics.median(x[0] for x in v) / 1024, 1), 'ms': round(statistics.median(x[1] for x in v), 1), 'calls': len(v) // samples}
                  for k, v in sorted(api.items())}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('runs')
    ap.add_argument('--run', required=True)
    ap.add_argument('--match', required=True, help='matchup id as the viewer names it (RUN/A__vs__B)')
    ap.add_argument('--code', default=str(Path(__file__).resolve().parents[1]), help='checkout whose viewer to time')
    ap.add_argument('--samples', type=int, default=10)
    ap.add_argument('--steps', type=int, default=20, help='deal switches and replay steps timed per sample')
    ap.add_argument('--profiles', default='desktop,phone')
    ap.add_argument('--cache', default='cold', help='cold, warm or cold,warm')
    ap.add_argument('--chromium', default=None, help='Chromium executable (default: Playwright\'s own)')
    ap.add_argument('--python', default=None, help='interpreter that runs the viewer (default: CODE/.venv, else this one)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    from playwright.sync_api import sync_playwright
    port = free_port()
    code = Path(a.code).resolve()
    py = a.python or (str(code / '.venv' / 'bin' / 'python') if (code / '.venv' / 'bin' / 'python').exists() else sys.executable)
    server = start_server(code, Path(a.runs).resolve(), port, py)
    try:
        warm(port, a.run)
        report = {'code': str(Path(a.code).resolve()), 'run': a.run, 'match': a.match, 'samples': a.samples}
        with sync_playwright() as p:
            kw = {'executable_path': a.chromium, 'args': ['--no-sandbox', '--no-zygote']} if a.chromium else {}
            browser = p.chromium.launch(**kw)
            report['browser'] = browser.version
            for cache in a.cache.split(','):
                for name in a.profiles.split(','):
                    key = name if cache == 'cold' else f'{name}-{cache}'
                    report[key] = measure(browser, f'http://127.0.0.1:{port}', a.run, a.match, PROFILES[name], a.samples, a.steps, cache)
            browser.close()
    finally:
        server.terminate()
    text = json.dumps(report, indent=2)
    if a.out:
        Path(a.out).write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
