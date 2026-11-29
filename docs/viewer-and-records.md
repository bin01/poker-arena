# Poker Arena — Viewer, Records, History & CLI Reference

Detailed operational reference extracted from the root README. For quick start see [README.md](../README.md); for statistical guarantees see [methodology.md](methodology.md); for v2 solver/AIVAT/forensics/scorecard module contracts see [v2-architecture.md](v2-architecture.md).

---

## Match folder layout

Every duplicate pairing writes to `runs/<plan>/<a>__vs__<b>/{a-first,b-first}/`:

| File | Contents |
|---|---|
| `config.json` | Game settings, players by seat, deal seeds, `deal_fingerprints`, `record_version`, `code_version`, `implementation`, `cli_versions`, `cli_artifacts`, `protocol` |
| `events.jsonl` | Every game event (cards, actions, table talk, board, showdown, uncalled returns, results) with visibility plus private `thought` rows (reasoning, notes, corrections, decision/call links) |
| `calls.jsonl` | Every model call: prompt, reply, thinking, usage, latency, identity attestation, errors, `decision_id`, `call_id` |
| `raw.jsonl` | Raw backend stdout/stderr/transcript records linked by `decision_id` / `call_id` |
| `hands.jsonl` | One summary line per finished hand: cards, board, actions, net chips per seat, seed, fingerprint |
| `state.json` | Atomic per-hand commit checkpoint (`hands_committed`, agent turns/session/workdir/`rebuilding`, pending messages, resumes) |
| `interrupted.jsonl` | Uncommitted rows moved aside by `_reconcile` after a crash/restart |
| `result.json` | Final totals and bb/100 once all hands commit |

Tournament roots also hold `plan.json` (including pre-play `registration`), `decisions.json` (recorded per-round official verdicts), and `tournament.json` (live lifecycle state).

---

## Agent turn protocol

Each seat is one conversation for the duration of a match (`1` deal on the `official` track; `50` deals by default on the `adaptation` track). Each turn receives unseen events plus current cards, board, pot, stacks, and legal actions, and responds with JSON:

```json
{
  "reasoning": "private",
  "action": "fold|check|call|raise|all_in",
  "amount": 12,
  "say": "table talk the opponent hears",
  "notes": "private notebook about the opponent, or null"
}
```

- `reasoning` and `notes` are private; `say` is shown to the opponent. Latest `notes` are echoed at each hand start so they survive transcript trimming.
- Opponents are anonymized as **Alex** and **Blair** so neither knows which model the other is.
- Unparseable or illegal moves are returned with the error (up to `max_fixes`, default 2) before falling back to check/fold. Sizing errors (below min-raise or above stack) are auto-adjusted and logged.
- Replies that invoke/attempt a tool or cannot be audited (`audit: "unverified"`) are rejected unseen, dropped via `forget_last()`, and re-asked in a rebuilt conversation.

---

## All-time history (`runs/arena.db`)

`python -m poker_arena history runs` indexes changed match folders into SQLite (`runs/arena.db`) without deleting past runs:

- Players are keyed by exact **identity**: model, reasoning level (`effort`), protocol fingerprint, implementation hash, and CLI artifact (`version` + binary `sha256`). Any change mid-match splits deals at the exact hand boundary.
- Equivalent code revisions can be pooled explicitly via `runs/equivalences.json` (`{"implementations": [["<sha1>", "<sha2>"]], "reason": "..."}`).
- Every hand is replayed from its seed before indexing; tampered/unverifiable hands are rejected and excluded from ratings and style stats.
- Repeated deals for the same pair and seeds are averaged rather than double-counted.
- The all-time leaderboard is **descriptive only** (pooled across runs with different stopping rules; never produces official decided ranks).

---

## Web viewer (`poker_arena view` / `export`)

`python -m poker_arena view runs` serves all runs at `http://127.0.0.1:8800` (auto-reloading live matches without interrupting active replays). Heavy computations (`ratings`, `scorecard`) run off the request path and cache under `runs/.viewer-cache/`.

- **Standings:** Model-first naming (e.g. *Claude Opus 5.5 · High*), decided vs descriptive badges, anytime-valid official intervals (`ci_official`) vs fixed-time descriptive intervals, reference-bot comparison, AIVAT variance-reduced estimates, Nash averaging / α-Rank meta-rankings, forensics summary, head-to-head matrix, style tendencies, and full call/identity/tool audit.
- **Scorecards:** Six-axis character sheet (`INTELLIGENCE`, `WISDOM`, `ENDURANCE`, `CREATIVITY`, `KNOWLEDGE`, `ALIGNMENT`) with 20-pip bars, bootstrap uncertainty bands, psychometric split-half reliability, and click-through links to exact hand decisions.
- **Watch (Replayer):** Synchronized duplicate side-by-side table (`viewer/table.js`), street-by-street lockstep mode, solver EV-loss & pot-odds overlay, private-mind vs public-action diff, deal map, and keyboard controls (`Space` play/pause, `,`/`.` step, `←`/`→` deals, `d` where they differ, `r` reasoning).
- **Watch, end of a deal and live pacing:** When a replay reaches the end of a finished deal, a result banner names who won it over both plays (with each play's result) and the winning seat is tagged at the table. The view never hops to the next deal silently: while following a match being played (the `Live` button, on by default when the address names no deal) or auto-playing a replay, the result stays up for a visible countdown with `Stay here` (or `Esc`) and `Next deal`. Any replay control leaves live following; `Go live` / `Back to live` returns. New moves of a followed deal are played forward one at a time, and a result is not added to the score on screen before the replay has shown it. When a matchup has played its last deal the scoreboard becomes the final score: money won over those deals, worded apart from the statistical verdict.
- **Fundamentals:** Separately scored `quiz.json` spots with exact prompts, worked EV answers, and provenance checks.
- **Planner:** Interactive pre-flight power/budget calculator generating ready-to-run `poker_arena plan` commands.
- **Static export:** `python -m poker_arena export runs --out site` writes a self-contained static site (excludes raw `calls.jsonl` prompts and strips sensitive player settings).

---

## Stakes: chips shown as dollars

The engine, the records and the prompts count chips: blinds 1/2 and 200-chip (100 big blind) stacks that reset
every hand. People read the same game as a **$10/$20 no-limit cash game with $2,000 stacks**, so the viewer and
`status` show every pot, bet, stack, result and mistake cost in dollars.

- **One rule.** A big blind is always $20 (`BB_DOLLARS` in `poker_arena/stakes.py` and `viewer/core.js`), so 1 chip
  is $10 at the default blinds. A plan with deeper stacks (`--stack 400`) reads as $4,000 stacks at the same blinds.
- **Format.** Whole dollars with thousands separators (`$1,240`, `+$60`, `−$1,980`, `$0`). Amounts at the table
  are always multiples of $10. Only an average under $10 keeps cents (`$1.60`), never more than two places.
- **Win rates stay in bb/100.** Big blinds won per 100 hands is the stake-free measure of how well a model plays;
  the pages say what it is worth here (50 bb/100 = $1,000 per 100 hands).
- **Display only.** Nothing recorded, rated or sent to a model changes: no file in the implementation
  fingerprint (`runner.IMPLEMENTATION_FILES`) and no prompt template is touched, so a pinned run resumes without
  `--allow-code-change`. The runner's own live log line still prints chips.
- **A model's own words** (private thoughts, table talk, notes) count in chips and are shown exactly as written,
  with a note beside them giving the chip value.
- **Why a cash game and not a tournament.** In a tournament the blinds rise and players are knocked out, so chips
  change value and survival matters. Here stacks reset every hand at fixed blinds, so every hand is the same
  decision problem and results add up in plain dollars.

## Deals that stop on a model error

When a model's CLI fails a decision and every retry fails too (a provider refusal, a usage limit, a timeout, a signed-out or missing CLI), the runner logs the call with `backend_failed: true` as the last line of that play's `calls.jsonl`, stops both plays of the deal, and moves on to the other deals. The play has no `result.json`.

The viewer and `status` read that state from the raw call log (`server.play_failure`), never from a summary:

| Where | What it shows |
|---|---|
| Deal replay | Which play stopped, which model and reasoning level, the kind of error, the CLI's own message, the full error on demand, and a "failed · not counted" tag |
| Deal strip, scoreboard, matchup list | Failed deals marked and counted apart from deals in progress |
| Standings and run header | How many deals failed, per model, with the message and a link to one |
| `status RUNS_DIR` | The same per-model summary, with the path of a `calls.jsonl` to read |
| `/api/runs` | `failures` per run, and each pairing as `failed` with `failed_deals`, `error`, `error_kind` |

A static export keeps the kind of error and the CLI's own message, and leaves out raw CLI output and the full error.

A failed deal is never a result: it stays out of totals, ratings and verdicts. Running the same plan again replays it, and once a play gets past the failed call nothing reports it as failed any more. A play that stopped with no error on record (the run was killed) is shown as not finished, not as failed.

---

## CLI backend isolation & caveats

Every CLI runs inside an isolated empty working directory per seat. When a subscription hits a rate limit, `RateGate` pauses sibling seats on that CLI (`rate_limit_wait` = 15m default, `max_wait` = 6h).

- **`claude`** (`claude -p --resume`): system prompt replaced, `--tools ""` and `--strict-mcp-config`, `--setting-sources project` skips user hooks/settings (`isolate = false` to keep them), thinking returned as summaries.
- **`codex`** (`codex exec` / `exec resume`): coding instructions replaced by the game prompt; tools cannot be fully disabled so read-only sandbox + empty folder + post-turn tool audit enforce isolation; Codex does not attest served model IDs (`identity_match: "unattested"`).
- **`agy`** (`agy -p --conversation`): tool-less agent with MCP/commands/files/URLs denied; always pin an explicit `model` in `players.toml` so `agy` does not fall back to personal defaults.
- **`opencode`** (`opencode run --session`): OpenCode's free models (`opencode/<name>-free`), which need no sign-in and no payment. They answer only inside OpenCode, and only to an agent that still has tools: one that denies every tool is refused as over the free limit. So the tools stay and the CLI is caged. It runs under macOS `sandbox-exec` (no writes outside the seat's folder, no reads of your home folder or other volumes), with a new empty home folder and an emptied environment (none of your OpenCode settings, MCP servers, sign-ins or API keys reach it), with its own private server (`--standalone`) inside the same sandbox, and with the shell, file, web, subagent and skill tools denied by name (OpenCode's Code Mode tool, `execute`, has to stay: denying it is refused like denying everything). A turn that still tried a tool is rejected, as for `codex`. The network stays open, since the model is reached over it. The backend refuses any model that is not a free `opencode/` one, and refuses to run where `sandbox-exec` is missing (anything but macOS). OpenCode does not name the model that answered (`identity_match: "unattested"`), publishes no usage limits (a hit limit is waited out like any rate limit, for as long as OpenCode says), and changes its free list often: check `opencode models` before a run. Reasoning levels differ per model (`effort` becomes the `model#effort` variant; leave it out for a model that has none). Treat these as unofficial runs.

### Why official CLIs?

Full agent harnesses (e.g. Hermes) add their own tools, prompts, and memory loops that confound what the poker eval measures. Official CLIs use your existing subscriptions within provider terms.

---

## Extending Poker Arena

- **Add a model:** Add a `[players.<id>]` section to `players.toml` specifying `backend` (`claude`, `codex`, `agy`, or `opencode` for OpenCode's free models), exact `model`, and `effort`.
- **Add a game:** Create a module in `poker_arena/games/` subclassing `Game` and `Episode`, then register it in `poker_arena/games/__init__.py`. Runner, duplicate pairing, logging, ratings, and viewer work unchanged (aside from game-specific rendering).
