"""The Watch page's end-of-deal moment and live pacing: which deal a viewer following a match is on, when the
view moves on, who won a deal over its two plays, and when a whole matchup is over (viewer/core.js, in node)."""
import json
import shutil
import subprocess
import unittest
from pathlib import Path

VIEWER = Path(__file__).resolve().parents[1] / 'poker_arena' / 'viewer'


@unittest.skipUnless(shutil.which('node'), 'node is not installed')
class TestWatchLive(unittest.TestCase):
    def run_js(self, body):
        script = (f'const Core = require({json.dumps(str(VIEWER / "core.js"))});'
                  f'const PokerTable = require({json.dumps(str(VIEWER / "table.js"))});'
                  f'const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));')
        res = subprocess.run(['node', '-e', script], capture_output=True, text=True, timeout=30)
        self.assertEqual(res.returncode, 0, res.stderr)
        return json.loads(res.stdout)

    # one deal per conversation, as on the official track: conversation k is entry k
    SEQ = ('const conv = (k, status, live) => ({id: "c" + k, conv: k, deal: 0, status, live});'
           'const live = x => !!x.live;')

    def test_following_starts_on_the_deal_being_played(self):
        r = self.run_js(self.SEQ + '''
            const done = [conv(0, "verified"), conv(1, "verified")];
            return [Core.liveStart([...done, conv(2, "playing", true)], live),
                    Core.liveStart([...done, conv(2, "provisional", true), conv(3, "playing", true)], live),   // two tables: the earlier one
                    Core.liveStart(done, live),                                  // between deals: the last one played
                    Core.liveStart([...done, conv(2, "provisional", false)], live),   // a stalled deal is not being played
                    Core.liveStart([], live)];''')
        self.assertEqual(r, [2, 2, 1, 2, -1])

    def test_the_view_moves_on_only_to_a_later_deal(self):
        r = self.run_js(self.SEQ + '''
            const s = [conv(0, "verified"), conv(1, "verified"), conv(2, "verified"), conv(3, "playing", true)];
            return [Core.liveNext(s, 2, live),            // the next deal is being played
                    Core.liveNext(s, 0, live),            // a viewer behind skips to the deal being played
                    Core.liveNext(s, 3, live),            // nothing after the deal on screen: wait
                    Core.liveNext(s.slice(0, 3), 2, live),
                    Core.liveNext(s.slice(0, 3), 0, live),   // the match ended while the viewer was behind: its last deal
                    Core.liveNext([...s.slice(0, 3), conv(3, "failed", false)], 2, live)];''')
        self.assertEqual(r, [3, 3, -1, -1, 2, 3])

    def test_a_deal_is_won_over_both_plays(self):
        r = self.run_js('''return [Core.dealResult([140, -90]), Core.dealResult([-40, 20]), Core.dealResult([30, -30]),
            Core.dealResult([140, null]), Core.dealResult([0, 0]), Core.dealResult([]), Core.dealResult([25])];''')
        self.assertEqual((r[0]['done'], r[0]['net'], r[0]['winner']), (True, 50, 'left'))
        self.assertEqual([p['winner'] for p in r[0]['plays']], ['left', 'right'])     # the table's winner is not the deal's
        self.assertEqual((r[1]['net'], r[1]['winner']), (-20, 'right'))
        self.assertEqual((r[2]['done'], r[2]['net'], r[2]['winner']), (True, 0, None))
        self.assertEqual((r[3]['done'], r[3]['net'], r[3]['winner']), (False, None, None))   # one play still going: no winner yet
        self.assertEqual((r[4]['done'], r[4]['winner'], r[4]['plays'][0]['winner']), (True, None, None))
        self.assertFalse(r[5]['done'])
        self.assertEqual((r[6]['done'], r[6]['winner']), (True, 'left'))

    def test_a_matchup_is_over_only_when_its_run_says_so(self):
        r = self.run_js('''
            const pair = (over = {}) => ({a: "x", b: "y", live: false, started: [{finished: true}, {finished: true}], ...over});
            const none = {playing: 0, provisional: 0};
            return [Core.pairingOver({finished: true}, pair(), none),
                    Core.pairingOver({finished: false, pairings: {"x|y": {status: "decided"}}}, pair(), none),
                    Core.pairingOver({finished: false, pairings: {"y|x": {status: "exhausted"}}}, pair(), none),
                    Core.pairingOver({finished: false, pairings: {"x|y": {status: "playing"}}}, pair(), none),   // between rounds
                    Core.pairingOver({finished: false, status: "stopped", pairings: {"x|y": {status: "waiting"}}}, pair(), none),
                    Core.pairingOver({finished: true}, pair({live: true}), none),
                    Core.pairingOver({finished: true}, pair(), {playing: 1, provisional: 0}),     // a result the viewer has not seen yet
                    Core.pairingOver({finished: true}, pair({started: [{finished: true}, {finished: false}]}), none),
                    Core.pairingOver({finished: true}, pair({started: []}), none),
                    Core.pairingOver(null, pair(), none)];''')
        self.assertEqual(r, [True, True, True, False, False, False, False, False, False, False])

    def test_the_result_stays_up_long_enough_to_read(self):
        r = self.run_js('''return [Core.holdFor("live"), Core.holdFor("live", 5000), Core.holdFor("live", 60000),
            Core.holdFor("replay", 0, 1), Core.holdFor("replay", 0, 0.45), Core.holdFor("replay", 0, 2), Core.HOLD_MS];''')
        self.assertEqual(r[:3], [12000, 7000, 4000])       # a result already on screen for a while still gets a few seconds
        self.assertEqual(r[3], 6000)
        self.assertGreaterEqual(r[4], 3000)                # never a flash, even at the fast speed
        self.assertLessEqual(r[5], 9000)
        self.assertGreaterEqual(r[6]['least'], 3000)

    def test_the_table_names_who_takes_the_pot(self):
        html = self.run_js('return PokerTable.html([{name: "a"}, {name: "b"}]);')
        self.assertIn('won-tag', html)
        table = (VIEWER / 'table.js').read_text()
        self.assertIn("'Wins the pot'", table)
        self.assertIn("'Splits the pot'", table)


class TestWatchPage(unittest.TestCase):
    """What the page promises in words, read from the app's source."""
    app = (VIEWER / 'app.js').read_text()
    css = (VIEWER / 'style.css').read_text()

    def test_live_view_never_jumps_without_a_countdown(self):
        for needle in ("startHold('live')", "startHold('replay')", 'Next<span class="hide-xs"> deal</span> in', 'data-res="${k}"',
                       "btn('stay', 'Stay here'", 'Back to live', 'waiting for the next deal', 'class="live-btn"'):
            self.assertIn(needle, self.app)
        self.assertNotIn('* 2400', self.app)   # the old silent hop to the next deal

    def test_escape_and_any_replay_control_keep_the_deal_on_screen(self):
        self.assertIn("if (state.replay?.hold) { if (state.view?.follow) leaveLive(); else stopPlay(); }", self.app)
        control = self.app.split('function control(c) {', 1)[1].split('\n}', 1)[0]
        self.assertIn('leaveLive();', control)

    def test_final_score_words_stay_honest(self):
        # money won over the deals played is said plainly; exploratory play only ever "finished ahead"
        self.assertIn("soft ? 'finished ahead' : 'won'", self.app)
        self.assertIn("runRec.track === 'adaptation'", self.app)
        self.assertIn('Money won over these deals, not a verdict on the stronger model.', self.app)
        self.assertIn('wins the deal', self.app)

    def test_results_are_not_given_away_before_the_replay_shows_them(self):
        self.assertIn('const suspense =', self.app)
        self.assertIn('v.ended && !v.suspense', self.app)

    def test_motion_is_optional(self):
        self.assertIn('prefers-reduced-motion', self.css)
        for rule in ('.deal-result', '.scorebar.final', '.live-btn', '.dr-ring', '.won-tag'):
            self.assertIn(rule, self.css)


if __name__ == '__main__':
    unittest.main()
