"""End-to-end tests for chess_bot_tournament.ipynb.

Extracts every code cell (skipping Colab magics), appends the assertions
below, and runs the result as a script — which mirrors how a notebook
executes cells at module scope of `__main__` (needed for the fork-based
multiprocessing pickling path).

Usage:  .venv/bin/python test_notebook.py
"""
import nbformat

# ── extract notebook code ────────────────────────────────────────────────
nb = nbformat.read("chess_bot_tournament.ipynb", as_version=4)
nbformat.validate(nb)
cells = []
for c in nb.cells:
    if c.cell_type != "code":
        continue
    if any(line.lstrip().startswith("!") for line in c.source.splitlines()):
        continue  # pip magic
    cells.append(c.source)

TESTS = r'''
# ═════════════════════ TEST SUITE (appended to notebook code) ═════════════════════
FAILS = []

# capture demo-cell outputs before later tests rebind the names
DEMO_DF = df.copy()            # standings from the demo tournament cell
DEMO_SUMMARY = summary.copy()  # leaderboard from the repeated-tournaments cell

def check(name, cond, extra=""):
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f"   -> {extra}"))
    if not cond:
        FAILS.append(name)

# ── T1: fool's mate — black mates white ⇒ must be 0-1 ─────────────────────
def make_seq(seq):
    state = {"i": 0}
    def bot(board, legal_moves, rng):
        i = state["i"]; state["i"] += 1
        return chess.Move.from_uci(seq[i])
    return bot

register("seq_w", make_seq(["f2f3", "g2g4"]))
register("seq_b", make_seq(["e7e5", "d8h4"]))
g = play_game("seq_w", "seq_b", seed=0, record=True)
check("T1 black mates -> 0-1", g.result == "0-1" and g.reason == "checkmate",
      f"{g.result}/{g.reason}")
check("T1 plies==4", g.plies == 4, g.plies)
check("T1 SAN sheet", g.moves == ["f3", "e5", "g4", "Qh4#"], g.moves)

# ── T2: scholar's mate — white mates black ⇒ must be 1-0 ──────────────────
register("seq_w2", make_seq(["e2e4", "d1h5", "f1c4", "h5f7"]))
register("seq_b2", make_seq(["e7e5", "b8c6", "g8f6"]))
g = play_game("seq_w2", "seq_b2", seed=0, record=True)
check("T2 white mates -> 1-0", g.result == "1-0" and g.reason == "checkmate",
      f"{g.result}/{g.reason}")
check("T2 plies==7", g.plies == 7, g.plies)
check("T2 SAN sheet", g.moves == ["e4", "e5", "Qh5", "Nc6", "Bc4", "Nf6", "Qxf7#"], g.moves)

# ── T3: clock with 0 seconds → immediate flag ─────────────────────────────
g = play_game("random_bot", "random_bot", time_control=TimeControl(seconds=0), seed=1)
check("T3 flag -> opponent wins", g.result == "0-1" and "flagged" in g.reason,
      f"{g.result}/{g.reason}")

# ── T4: illegal move → forfeit ────────────────────────────────────────────
def cheater(board):
    return chess.Move.from_uci("e2e5")        # not a legal move
register("cheater", cheater)
g = play_game("cheater", "random_bot", seed=0)
check("T4 illegal move forfeits", g.result == "0-1" and "illegal move" in g.reason,
      f"{g.result}/{g.reason}")

# ── T5: exception → forfeit, tournament survives ──────────────────────────
def boom(board):
    raise RuntimeError("kaput")
register("boom", boom)
g = play_game("boom", "random_bot", seed=0)
check("T5 exception forfeits", g.result == "0-1" and "RuntimeError" in g.reason,
      f"{g.result}/{g.reason}")

# ── T6: None return → forfeit ─────────────────────────────────────────────
def nothing(board):
    return None
register("nothing", nothing)
g = play_game("nothing", "random_bot", seed=0)
check("T6 None forfeits", g.result == "0-1" and "illegal move" in g.reason,
      f"{g.result}/{g.reason}")

# ── T7: UCI string moves + move cap draw ──────────────────────────────────
def first_legal(board, legal_moves):
    return str(legal_moves[0])                # UCI string return path
register("first_legal", first_legal)
g = play_game("first_legal", "first_legal", seed=0, max_plies=6)
check("T7 move cap draw", g.result == "1/2-1/2" and g.plies == 6 and "move cap" in g.reason,
      f"{g.result}/{g.reason}/{g.plies}")

# ── T8: determinism ───────────────────────────────────────────────────────
a = play_game("material_bot", "minimax_bot", seed=99, record=True)
b = play_game("material_bot", "minimax_bot", seed=99, record=True)
check("T8 same seed -> identical game", a.moves == b.moves and a.result == b.result,
      f"{a.result} vs {b.result}")

# ── T9: parallel results == sequential results ────────────────────────────
bots = ["random_bot", "material_bot", "minimax1", "hello_bot"]
df1, r1 = run_round_robin(bots, 2, seed=55, workers=1, verbose=False)
df2, r2 = run_round_robin(bots, 2, seed=55, workers="auto", verbose=False)
key = lambda rs: sorted((r.white, r.black, r.result, r.reason, r.plies) for r in rs)
check("T9 parallel == sequential games", key(r1) == key(r2),
      f"{len(r1)} vs {len(r2)}; parallel_disabled={_PARALLEL_DISABLED}")
check("T9 parallel == sequential standings", df1.equals(df2))
print(f"  info parallel_disabled={_PARALLEL_DISABLED}  (False means multiprocessing worked)")

# ── T10: signature adapter arities 1 and 2 ────────────────────────────────
def arity1(board):
    return list(board.legal_moves)[0]
def arity2(board, legal_moves):
    return legal_moves[-1]
register("arity1", arity1)
register("arity2", arity2)
g = play_game("arity1", "arity2", seed=0, max_plies=6)
check("T10 arity1/arity2 bots play", g.plies == 6 and g.result == "1/2-1/2",
      f"{g.result}/{g.reason}/{g.plies}")

# ── T11: record + replay round-trip ───────────────────────────────────────
g = play_game("material_bot", "random_bot", seed=3, record=True)
check("T11 replay == final_fen", replay(g).fen() == g.final_fen,
      f"{replay(g).fen()} != {g.final_fen}")

# ── T12: variant hooks fire (new_board / view / on_move / result) ─────────
class CountingVariant(Variant):
    name = "counting"
    def __init__(self):
        self.new_board_calls = 0; self.view_calls = 0; self.seen_moves = 0
    def new_board(self, rng):
        self.new_board_calls += 1
        return super().new_board(rng)
    def view(self, board, color):
        self.view_calls += 1
        return super().view(board, color)
    def on_move(self, board, move):
        self.seen_moves += 1

v = CountingVariant()
g = play_game("material_bot", "random_bot", seed=4, variant=v, max_plies=12, record=True)
check("T12 new_board/view/on_move counts",
      v.new_board_calls == 1 and v.view_calls == g.plies and v.seen_moves == g.plies,
      f"nb={v.new_board_calls} view={v.view_calls} moves={v.seen_moves} plies={g.plies}")

class EarlyEnd(Variant):
    def result(self, board, plies):
        if plies >= 5:
            return ("1/2-1/2", "custom hook fired")
        return None
g = play_game("random_bot", "random_bot", seed=4, variant=EarlyEnd(), record=True)
check("T12 custom result hook ends game",
      g.result == "1/2-1/2" and g.reason == "custom hook fired" and g.plies == 5,
      f"{g.result}/{g.reason}/{g.plies}")

# ── T13: bot mutating its board copy cannot corrupt the game ──────────────
def mutator(board, legal_moves, rng):
    for _ in range(3):                          # search-style push/pop abuse
        board.push(list(board.legal_moves)[0])
        board.pop()
    return legal_moves[0]
register("mutator", mutator)
g = play_game("mutator", "random_bot", seed=0, max_plies=6)
check("T13 board isolation", g.plies == 6 and g.result == "1/2-1/2",
      f"{g.result}/{g.reason}/{g.plies}")

# ── T14: run_repeated_tournaments shape ───────────────────────────────────
s = run_repeated_tournaments(2, ["random_bot", "material_bot"],
                             games_per_pairing=2, seed=0, workers=1, verbose=False)
need = {"bot", "tournaments", "games", "score%", "avg_pts/tourn",
        "W", "D", "L", "avg_rank", "firsts"}
check("T14 summary columns", need <= set(s.columns) and len(s) == 2, list(s.columns))

# ── T15: standings / Buchholz ─────────────────────────────────────────────
mk = lambda w, b: GameResult(w, b, "1-0", "t", 10, "", "")
st = standings(["x", "y", "z"], [mk("x", "y"), mk("x", "z"), mk("y", "z")])
check("T15 standings order x>y>z", list(st["bot"]) == ["x", "y", "z"], list(st["bot"]))
check("T15 scores 2/1/0", list(st["score"]) == [2.0, 1.0, 0.0], list(st["score"]))

# ── T16: registry sanity ──────────────────────────────────────────────────
check("T16 registry has all bots",
      {"minimax1", "hello_bot", "material_bot", "random_bot", "minimax_bot"}
      <= set(available_bots()), available_bots())

# ── T17: unknown bot raises a helpful error ───────────────────────────────
try:
    run_round_robin(["nope_bot", "random_bot"], 1, verbose=False)
    check("T17 unknown bot raises", False, "no exception")
except KeyError as e:
    check("T17 unknown bot raises", "nope_bot" in str(e), str(e))

# ── T18: demo outputs sane after the checkmate fix ────────────────────────
check("T18 demo standings well-formed",
      list(DEMO_DF.columns)[:4] == ["rank", "bot", "games", "score"]
      and set(DEMO_DF["bot"]) == {"random_bot", "material_bot", "minimax_bot", "hello_bot"},
      list(DEMO_DF.columns))
check("T18 repeated summary well-formed", len(DEMO_SUMMARY) == 4
      and DEMO_SUMMARY["games"].min() > 0, DEMO_SUMMARY.to_dict())
top = DEMO_SUMMARY.iloc[0]["bot"]
check("T18 a search bot wins the aggregate (not random)", top != "random_bot",
      DEMO_SUMMARY[["bot", "score%"]].to_dict("list"))

# ── T19: optional adjudication path ───────────────────────────────────────
g = play_game("random_bot", "random_bot", seed=8, max_plies=200,
              adjudicate_after=10, adjudicate_material=10**9)
check("T19 adjudicated draw at ply 10",
      g.result == "1/2-1/2" and g.plies == 10 and "adjudicated" in g.reason,
      f"{g.result}/{g.reason}/{g.plies}")

# ── T20: time control wired through the tournament path ───────────────────
df3, r3 = run_round_robin(["random_bot", "material_bot"], 2, seed=1,
                          time_control=TimeControl(seconds=0), workers=1, verbose=False)
check("T20 clock wired into tournaments",
      len(r3) == 2 and all("flagged" in r.reason for r in r3)
      and list(df3["games"]) == [2, 2],
      [(r.result, r.reason) for r in r3])

# ── T21: hello_bot (paste-zone template) actually plays ───────────────────
g = play_game("hello_bot", "random_bot", seed=11, record=True)
check("T21 template bot plays real moves",
      "bot error" not in g.reason and g.plies > 0, f"{g.result}/{g.reason}/{g.plies}")

# ── T22: re-registering a bot overwrites (notebook cell re-runs) ─────────
def redef(board):
    return list(board.legal_moves)[0]
register("redef", redef)
def redef(board):
    return list(board.legal_moves)[-1]
register("redef", redef)
check("T22 re-registration overwrites without error", "redef" in available_bots())

# ── summary ───────────────────────────────────────────────────────────────
print()
if FAILS:
    print(f"{len(FAILS)} FAILED: {FAILS}")
    raise SystemExit(1)
print("ALL TESTS PASSED")
'''

src = "\n\n".join(cells + [TESTS])
open("_test_run.py", "w").write(src)
print(f"built _test_run.py from {len(cells)} notebook code cells")

# run as a real script so `__main__` pickling matches notebook semantics
import subprocess
raise SystemExit(subprocess.call([__import__("sys").executable, "_test_run.py"]))
