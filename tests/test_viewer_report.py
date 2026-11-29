"""The viewer's two-player report (/api/report) against the command line's own numbers on the same run: its totals
equal the ratings' and the AIVAT module's, its breakdowns add up to the total, the style stats the page shows are
the stats module's, and 3-bets are counted the textbook way. Also the lighter Watch-page answers: a match without
its events, one deal's events on request, and gzip and ETag on the HTTP server."""
import asyncio
import gzip
import json
import sys
import tempfile
import subprocess
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from poker_arena import server
from poker_arena.aivat import evaluate_run_aivat
from poker_arena.ratings import ratings
from poker_arena.runner import make_plan, run_plan
from poker_arena.stats import collect

FAKE = [sys.executable, str(Path(__file__).with_name('fake_model.py'))]


class TestViewerReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = Path(cls.tmp.name).resolve()
        players = cls.root / 'players.toml'
        players.write_text(f'[players.fake]\nlabel = "Fake Model 1"\nbackend = "command"\ncommand = {json.dumps(FAKE)}\n'
                           '[players.rule]\nbot = "rule"\nsims = 40\n')
        out = cls.root / 'runs' / 'duel'
        plan = make_plan(['fake', 'rule'], deals=10, out=str(out), players_file=str(players),
                         matchups=[['fake', 'rule']], design={'max_rounds': 1})
        asyncio.run(run_plan(plan, log=lambda *a: None))
        cls.runs = cls.root / 'runs'
        cls.base = out
        cls.report = server.matchup_report(out)
        cls.P = cls.report['pairings'][0]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_play_quality_solves_each_hand_once(self):
        """With a memo file a hand solved before is not solved again (a run still being played costs only its new
        hands), and the answer is the same; without one pairing exactly, nothing is solved at all. The solver is
        stood in for by a fixed reading of each hand, since solving 20 hands takes minutes."""
        from unittest import mock
        memo = self.root / 'cache' / 'quality-hands.json'
        solved = []

        def reading(job):
            hands, events, solver = job
            solved.extend(min(2, len(h['actions'])) for h in hands)
            return [[(x['seat'], x['street'], 250.0 * (i + 1), i == 0, 'solved', x['action'], 'fold', 3.0)
                     for i, x in enumerate(h['actions'][:2])] for h in hands]

        with mock.patch.object(server, '_quality_hands', side_effect=reading):
            first = server.matchup_quality(self.base, workers=1, memo=memo)
        hands = self.P['totals']['hands']
        self.assertEqual(len(solved), hands)
        self.assertEqual(len(json.loads(memo.read_text())['hands']), hands)
        players = first['pairings'][0]['players']
        self.assertEqual(set(players), {'fake', 'rule'})
        self.assertEqual(sum(q['decisions'] for q in players.values()), sum(solved))
        self.assertEqual(sum(q['loss_mbb'] for q in players.values()), sum(250.0 if n == 1 else 750.0 for n in solved))
        self.assertEqual(sum(s['blunders'] for q in players.values() for s in q['streets'].values()), hands)
        with mock.patch.object(server, '_quality_hands', side_effect=AssertionError('a solved hand was solved again')):
            self.assertEqual(server.matchup_quality(self.base, workers=1, memo=memo), first)
            two = [('a', 'b', *[None] * 7), ('a', 'c', *[None] * 7)]
            with mock.patch.object(server, '_conversations', return_value=two):
                self.assertEqual(server.matchup_quality(self.base, workers=1)['pairings'], [])

    def test_totals_equal_the_ratings(self):
        r = ratings(self.base, boot=50)
        rp = next(p for p in r['pairings'] if {p['a'], p['b']} == {self.P['a'], self.P['b']})
        sign = 1 if rp['a'] == self.P['a'] else -1
        T = self.P['totals']
        self.assertEqual(T['deals'], rp['deals'])
        self.assertEqual(T['hands'], rp['hands'])
        self.assertAlmostEqual(T['net_chips'], sign * rp['net_a_chips'])
        self.assertAlmostEqual(T['raw_bb100'], sign * rp['edge'], places=1)

    def test_luck_adjusted_totals_equal_the_aivat_module(self):
        av = evaluate_run_aivat(self.base)['pairings'][0]
        self.assertEqual((av['a'], av['b']), (self.P['a'], self.P['b']))
        T = self.P['totals']
        for mine, theirs in (('raw', 'raw'), ('ev', 'ev_adj'), ('aivat', 'aivat')):
            self.assertAlmostEqual(T[f'{mine}_bb100'], av[f'{theirs}_bb100'], places=6, msg=mine)
            self.assertAlmostEqual(T[f'{mine}_se'], av[f'{theirs}_se'], places=6, msg=mine)
            lo, hi = T[f'{mine}_boot95']
            self.assertLessEqual(lo, T[f'{mine}_bb100'])
            self.assertGreaterEqual(hi, T[f'{mine}_bb100'])

    def test_every_breakdown_adds_up_to_the_total(self):
        T = self.P['totals']
        self.assertEqual(len(self.P['deals']), T['deals'])
        self.assertAlmostEqual(sum(r[2] for r in self.P['deals']), T['net_chips'])
        for group, cells in self.P['money'].items():
            self.assertAlmostEqual(sum(c['net'] for c in cells.values()), T['net_chips'], msg=group)
            self.assertEqual(sum(c['hands'] for c in cells.values()), T['hands'], msg=group)

    def test_page_stats_are_the_stats_module(self):
        shown = ratings(self.base, boot=50)['stats']
        cli = collect(self.base)
        for p in (self.P['a'], self.P['b']):
            for k in ('vpip', 'pfr', 'af', 'wtsd', 'wsd', 'hands'):
                self.assertEqual(shown[p][k], cli[p][k], (p, k))

    def test_three_bet(self):
        act = lambda seat, a: {'seat': seat, 'street': 'preflop', 'action': a}
        self.assertEqual(server._three_bet({'actions': [act(0, 'raise'), act(1, 'raise')]}, 1), (1, 1))
        self.assertEqual(server._three_bet({'actions': [act(0, 'raise'), act(1, 'call')]}, 1), (0, 1))
        self.assertEqual(server._three_bet({'actions': [act(0, 'raise'), act(1, 'raise'), act(0, 'raise')]}, 0), (0, 0))
        self.assertEqual(server._three_bet({'actions': [act(0, 'call'), act(1, 'check')]}, 1), (0, 0))
        tb = self.P['three_bet']
        for p in tb.values():
            self.assertLessEqual(p['n'], p['of'])

    def test_lite_match_and_one_deal(self):
        mid = next(m['id'] for m in server.index(self.runs, 'duel')) + '/a-first'
        full = server.match(self.runs, mid)
        lite = server.match(self.runs, mid, lite=True)
        self.assertNotIn('events', lite)
        self.assertEqual(lite['episodes'], sorted(full['events']))
        k = lite['episodes'][0]
        one = server.deal_events(self.runs, mid, [k])
        self.assertEqual(one['deals'][str(k)]['events'], full['events'][k])

    def test_gzip_and_etag(self):
        import socket
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            port = s.getsockname()[1]
        proc = subprocess.Popen([sys.executable, '-m', 'poker_arena', 'view', str(self.runs), '--port', str(port)],
                                cwd=str(self.root), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.terminate)
        base = f'http://127.0.0.1:{port}'
        for _ in range(100):
            try:
                urllib.request.urlopen(base + '/api/runs', timeout=2).read()
                break
            except Exception:
                time.sleep(0.1)
        with urllib.request.urlopen(base + '/api/report?run=duel') as r:
            self.assertIn(r.status, (200, 202))
        req = urllib.request.Request(base + '/app.js', headers={'Accept-Encoding': 'gzip'})
        with urllib.request.urlopen(req) as r:
            self.assertEqual(r.headers['Content-Encoding'], 'gzip')
            tag = r.headers['ETag']
            self.assertIn('function', gzip.decompress(r.read()).decode()[:20000])
        req = urllib.request.Request(base + '/app.js', headers={'If-None-Match': tag})
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        self.assertEqual(e.exception.code, 304)


if __name__ == '__main__':
    unittest.main()
