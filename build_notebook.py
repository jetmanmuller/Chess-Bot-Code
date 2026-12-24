"""Build chess_bot_tournament.ipynb from source cells.

The notebook is the deliverable; this script exists so the notebook can be
generated/edited programmatically and validated (nbformat + execution tests).
Run:  python build_notebook.py
"""
import json

cells = []


def md(src: str) -> None:
    cells.append({
        "cell_type": "markdown",
        "id": f"cell-{len(cells):02d}",
        "metadata": {},
        "source": src.strip("\n").splitlines(keepends=True),
    })


def code(src: str) -> None:
    cells.append({
        "cell_type": "code",
        "id": f"cell-{len(cells):02d}",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": src.strip("\n").splitlines(keepends=True),
    })


# ════════════════════════════════════════════════════════════════════════
md(r'''
# ♟ Chess Bot Tournament — run chess games between pieces of code

A self-contained Colab notebook for pitting **LLM-generated chess algorithms** against each other:

- **Add a bot in 3 lines** — paste the generated function, register it, done.
- **Round-robin tournaments** with color balancing, standings + Buchholz tie-breaks.
- **Hundreds of tournaments, fast** — games spread across CPU cores (with a safe
  single-process fallback), hard move caps, optional adjudication.
- **Clock support** — per-side seconds + increment; running out of time = loss.
  Games are *unlimited by default* so bulk runs stay fast.
- **Variant-ready architecture** — fog of war, randomized back ranks, etc. are
  **not implemented**, but the `Variant` class documents exactly which hooks to
  override (with commented sketches) so variants are easy to add later.

## Notebook map

| # | Section | Key API |
|---|---------|---------|
| 1 | Setup | `pip install` |
| 2 | Bot framework | `@register_bot`, `register(name, fn)` |
| 3 | Example bots + **paste zone** | `random_bot`, `material_bot`, `minimax_bot` |
| 4 | Variants & clock | `Variant`, `TimeControl` |
| 5 | Game engine | `play_game(...)` → `GameResult` |
| 6 | Single game demo + rendering | `show_game(result)` |
| 7 | Tournament engine | `run_round_robin(...)` → `(standings, results)` |
| 8 | Scaling to hundreds of tournaments | `run_repeated_tournaments(...)` |
| 9 | Tuning & editing cheat sheet | — |
''')

# ── 1. Setup ────────────────────────────────────────────────────────────
code(r'''
# Setup — runs once. Colab ships pandas already; python-chess is the main dependency.
!pip install -q chess pandas
''')

code(r'''
# ── Imports ─────────────────────────────────────────────────────────────
import inspect, itertools, math, multiprocessing, os, random, time, warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional

import chess
import pandas as pd

# ── Global knobs (edit these) ───────────────────────────────────────────
MAX_PLIES = 300             # hard draw cap per game (plies) — the worst-case-length lever
DEFAULT_WORKERS = "auto"    # "auto" = use every CPU core | 1 = single process
ADJUDICATE_AFTER = None     # e.g. 80: only consider adjudication at/after this ply (None = never)
ADJUDICATE_MATERIAL = 50    # |white−black| centipawns at/below this → draw when enabled

# ── Material evaluation helper (used by example bots & adjudication) ────
PIECE_VALUE = {
    chess.PAWN: 100, chess.KNIGHT: 310, chess.BISHOP: 320,
    chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 20000,
}
_HAS_PIECES_MASK = hasattr(chess.Board, "pieces_mask")   # chess >= 2.0

def material_score(board: chess.Board, color: bool) -> int:
    """Centipawn-style material balance from `color`'s point of view."""
    total = 0
    if _HAS_PIECES_MASK:                                 # chess 2.x: int bitboards
        for pt, value in PIECE_VALUE.items():
            total += (board.pieces_mask(pt, color).bit_count()
                      - board.pieces_mask(pt, not color).bit_count()) * value
    else:                                                # chess 1.x fallback
        for pt, value in PIECE_VALUE.items():
            total += (len(board.pieces(pt, color))
                      - len(board.pieces(pt, not color))) * value
    return total
''')

# ── 2. Bot framework ────────────────────────────────────────────────────
md(r'''
## 2. Adding a bot in 3 steps

1. **Paste** the algorithm's code into the *paste zone* cell below (any `def` that takes a board).
2. **Register** it: put `@register_bot()` above the function, or call `register("name", fn)` after pasting.
3. **Use** the name in `play_game(...)` or in any tournament's bot list.

Accepted function shapes — detected automatically from the signature:

| Signature | Called with |
|---|---|
| `def bot(board)` | the position (a **private copy** — mutating it is safe) |
| `def bot(board, legal_moves)` | + list of moves it is allowed to play |
| `def bot(board, legal_moves, rng)` | + seeded `random.Random` for reproducible randomness |

Rules for generated code:

- **Return** one move from `legal_moves` — either a `chess.Move` or a UCI string such as `"e2e4"`.
- **Never raise.** An exception (or an illegal/missing move) forfeits that game; the reason is
  recorded in `GameResult.reason`, so nothing crashes a whole tournament.
- Extra optional parameters (e.g. `def bot(board, depth=2)`) must be bound with
  `functools.partial` before registering so the adapter sees a clean signature.
  (A bound method like `obj.get_move` also works — it is just a function.)
''')

code(r'''
# ═══════════════════════════════════════════════════════════════════════
#  BOT REGISTRY — how algorithms get added
# ═══════════════════════════════════════════════════════════════════════

BOTS: dict[str, Callable] = {}

def _adapt(fn: Callable) -> Callable:
    """Wrap `fn` so the engine can always call it as fn(board, legal_moves, rng).

    Wrapper chosen from the signature:
        1 positional param   -> fn(board)
        2 positional params  -> fn(board, legal_moves)
        3+ positional params -> fn(board, legal_moves, rng)
    """
    try:
        params = [p for p in inspect.signature(fn).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    except (TypeError, ValueError):
        params = [None]  # uninspectable callable -> assume the simple shape
    n = len(params)
    if n == 1:
        def wrapper(board, legal_moves, rng): return fn(board)
    elif n == 2:
        def wrapper(board, legal_moves, rng): return fn(board, legal_moves)
    elif n >= 3:
        def wrapper(board, legal_moves, rng): return fn(board, legal_moves, rng)
    else:
        raise TypeError(
            f"bot {getattr(fn, '__name__', fn)!r} must accept at least one positional "
            "parameter (the board); bind extra parameters with functools.partial"
        )
    wrapper.__name__ = getattr(fn, "__name__", "bot")
    wrapper.__doc__ = fn.__doc__
    wrapper.__wrapped__ = fn
    return wrapper

def _register(fn: Callable, name: Optional[str] = None) -> Callable:
    key = name or fn.__name__
    # overwrites silently on purpose: re-running a notebook cell must not crash
    BOTS[key] = _adapt(fn)
    return fn

def register_bot(name=None):
    """Decorator, usable as `@register_bot` or `@register_bot("custom_name")`."""
    if callable(name):          # used bare: @register_bot
        return _register(name, None)
    def decorator(fn):
        return _register(fn, name)
    return decorator

def register(name: str, fn: Callable) -> Callable:
    """Non-decorator form — handy right after pasting code: register("my_bot", my_bot)."""
    return _register(fn, name)

def available_bots() -> list:
    """Names of every registered bot."""
    return sorted(BOTS)
''')

# ── 3. Example bots + paste zone ────────────────────────────────────────
code(r'''
# ═══════════════════════════════════════════════════════════════════════
#  EXAMPLE BOTS — reference implementations of the three signature shapes
# ═══════════════════════════════════════════════════════════════════════

@register_bot()
def random_bot(board, legal_moves, rng):
    """Shape: (board, legal_moves, rng). Uniform random legal move."""
    return rng.choice(legal_moves)

@register_bot()
def material_bot(board, legal_moves, rng):
    """Shape: (board, legal_moves, rng). 1-ply greedy: win material, else pick among ties."""
    us = board.turn
    best_score, best_moves = -10**9, []
    for mv in legal_moves:
        board.push(mv)
        score = material_score(board, us)   # our material after the move
        board.pop()
        if score > best_score:
            best_score, best_moves = score, [mv]
        elif score == best_score:
            best_moves.append(mv)
    return rng.choice(best_moves)           # seeded tie-break -> varied games

INF = float("inf")

def _evaluate(board: chess.Board) -> int:
    """Leaf evaluation from the side-to-move's point of view (material only).

    Uses a single legal-move scan so bulk searches stay cheap.
    """
    if not any(board.legal_moves):                  # no moves: mate or stalemate
        if board.is_check():
            return -1_000_000 + board.ply()         # mated: resist as long as possible
        return 0                                    # stalemate
    return material_score(board, board.turn)

def _negamax(board: chess.Board, depth: int, alpha: float, beta: float) -> float:
    if depth <= 0:
        return _evaluate(board)
    best = -INF
    for mv in board.legal_moves:
        board.push(mv)
        score = -_negamax(board, depth - 1, -beta, -alpha)
        board.pop()
        if score > best:
            best = score
        if best > alpha:
            alpha = best
        if alpha >= beta:                           # alpha-beta cutoff
            break
    if best == -INF:                                # no legal moves: terminal position
        return _evaluate(board)
    return best

@register_bot()
def minimax_bot(board, legal_moves, rng, depth=2):
    """Shape: (board, legal_moves, rng) with an extra optional `depth` (plies).

    Material-only negamax + alpha-beta. depth=2 sees the opponent's reply.
    """
    order = list(legal_moves)
    rng.shuffle(order)                      # seeded ordering -> variety among equals
    best_score, best_moves = -INF, []
    for mv in order:
        board.push(mv)
        score = -_negamax(board, depth - 1, -INF, INF)
        board.pop()
        if score > best_score:
            best_score, best_moves = score, [mv]
        elif score == best_score:
            best_moves.append(mv)
    return rng.choice(best_moves)

# Shallow (1-ply) version — much faster for bulk tournaments:
register("minimax1", partial(minimax_bot, depth=1))
''')

code(r'''
# ────────────────────────────────────────────────────────────────────────
# 👉  PASTE YOUR LLM-GENERATED BOT CODE BELOW  👈
#
#   Template — any ONE of these shapes works:
#       def my_bot(board):                      # simplest
#       def my_bot(board, legal_moves):         # + precomputed move list
#       def my_bot(board, legal_moves, rng):    # + seeded randomness
#
#   Then register it:   @register_bot()        (above the def)
#                   or  register("my_bot", my_bot)   (right after pasting)
#
#   Rules: return a move from `legal_moves` (chess.Move or UCI string);
#          don't touch globals; an exception = forfeited game, not a crash.
# ────────────────────────────────────────────────────────────────────────

@register_bot("hello_bot")
def hello_bot(board, legal_moves, rng):
    """Template bot: grabs a hanging queen if it can, otherwise plays randomly."""
    for mv in legal_moves:
        target = board.piece_at(mv.to_square)
        if board.is_capture(mv) and target is not None and target.piece_type == chess.QUEEN:
            return mv
    return rng.choice(legal_moves)
''')

# ── 4. Variants & clock ─────────────────────────────────────────────────
md(r'''
## 4. Variants — architecture (only standard chess is implemented)

Everything is split into three orthogonal, easy-to-edit pieces:

| Piece | Controls | Status |
|---|---|---|
| `Variant` | board setup, what each bot **sees**, allowed-move filtering, custom end conditions | standard implemented; others = hooks |
| `TimeControl` | clock: seconds + increment per side, flag = loss | implemented |
| game parameters | `max_plies` move cap, optional material adjudication | implemented |

To create a variant, subclass `Variant` and override only the hooks you need:

| Hook | When it runs | Typical use |
|---|---|---|
| `new_board(rng)` | once per game | randomized setup (back ranks, chess960-style…) |
| `view(board, color)` | before every bot call | fog of war / partial information |
| `legal_moves(board, view, color, rng)` | before every bot call | restricting which moves a bot may choose |
| `on_move(board, move)` | after every real move | variant bookkeeping |
| `result(board, plies)` | after every real move | custom win/loss conditions → `(result, reason)` or `None` |
| `max_plies` | constant | per-variant move cap |

### Sketches (not implemented — uncomment, adjust, go)

**Fog of war** — you see only your pieces and the squares they can capture/attack:

```python
# class FogOfWar(Variant):
#     name = "fog-of-war"
#     def view(self, board, color):
#         fog = chess.Board(board.fen())          # private copy the bot receives
#         visible = {sq for sq in chess.SQUARES
#                    if board.is_attacked_by(color, sq)
#                    or (board.piece_at(sq) and board.color_at(sq) == color)}
#         for sq in chess.SQUARES:
#             piece = fog.piece_at(sq)
#             if piece and piece.color != color and sq not in visible:
#                 fog.remove_piece_at(sq)          # hide unseen enemy pieces
#         return fog
#     def legal_moves(self, board, view, color, rng):
#         # optional rule: you may only move onto squares you can see
#         visible = {sq for sq in chess.SQUARES
#                    if board.is_attacked_by(color, sq)
#                    or (board.piece_at(sq) and board.color_at(sq) == color)}
#         return [m for m in board.legal_moves if m.to_square in visible]
```

**Randomized back rank** — shuffle pieces behind the pawns (kings stay on e-file,
rooks on a/h so castling still works; shuffle anything, anywhere):

```python
# class RandomBackRank(Variant):
#     name = "random-back-rank"
#     def new_board(self, rng):
#         board = chess.Board(None)               # empty board, no pawns yet
#         for color, rank in ((chess.WHITE, 0), (chess.BLACK, 7)):
#             board.set_piece_at(chess.square(0, rank), chess.Piece(chess.ROOK, color))
#             board.set_piece_at(chess.square(7, rank), chess.Piece(chess.ROOK, color))
#             board.set_piece_at(chess.square(4, rank), chess.Piece(chess.KING, color))
#             others = [chess.KNIGHT, chess.BISHOP, chess.BISHOP, chess.QUEEN, chess.KNIGHT]
#             rng.shuffle(others)
#             for file, pt in zip((1, 2, 3, 5, 6), others):
#                 board.set_piece_at(chess.square(file, rank), chess.Piece(pt, color))
#         board.turn = chess.WHITE
#         # Board(None) starts with no castling rights; uncomment to allow castling:
#         # board.castling_rights = chess.BB_ALL
#         return board                             # add pawns the same way if you want them
```

**Clock variant** — nothing to subclass: it already works. Just pass
`time_control=TimeControl(seconds=180, increment=2)` (3+2 blitz) to `play_game`,
`run_round_robin` or `run_repeated_tournaments`. Default is `UNLIMITED`.
''')

code(r'''
# ═══════════════════════════════════════════════════════════════════════
#  VARIANT + CLOCK FRAMEWORK
# ═══════════════════════════════════════════════════════════════════════

class Variant:
    """Base variant = standard chess. Subclass and override only the hooks you need.

    Hooks (see the 'Variants' section for fog-of-war / random-back-rank sketches):
      new_board(rng)                  -> starting position for each game
      view(board, color)              -> what THIS bot sees (full info: return board)
      legal_moves(board, view, color, rng) -> moves this bot may choose
      on_move(board, move)            -> called after every move actually played
      result(board, plies)            -> (result, reason) to end the game early, else None
      max_plies                       -> class attr; None = use the global MAX_PLIES
    """
    name = "standard"
    max_plies: Optional[int] = None

    def new_board(self, rng: random.Random) -> chess.Board:
        return chess.Board()

    def view(self, board: chess.Board, color: bool) -> chess.Board:
        return board          # full information; the engine hands the bot a copy anyway

    def legal_moves(self, board: chess.Board, view: chess.Board,
                    color: bool, rng: random.Random) -> list:
        return list(board.legal_moves)

    def on_move(self, board: chess.Board, move: chess.Move) -> None:
        pass

    def result(self, board: chess.Board, plies: int) -> Optional[tuple]:
        return None           # None = let standard chess rules decide

STANDARD = Variant()

@dataclass
class TimeControl:
    """Clock. seconds=None (default) = unlimited. Hitting 0 = loss ('flagged')."""
    seconds: Optional[float] = None
    increment: float = 0.0

    def start(self) -> Optional[dict]:
        if self.seconds is None:
            return None
        return {chess.WHITE: float(self.seconds), chess.BLACK: float(self.seconds)}

UNLIMITED = TimeControl()
''')

# ── 5. Game engine ──────────────────────────────────────────────────────
md(r'''
## 5. Game engine — `play_game`

Plays one game between two **registered bot names** and returns a `GameResult`.
Fully deterministic: the same `seed` + parameters always produce the same game,
regardless of worker count.

Failure handling (never crashes a tournament):

| Bot misbehaves | Outcome |
|---|---|
| raises an exception | forfeits the game (`reason` = exception text) |
| returns an illegal / wrong move | forfeits (`reason` = illegal move) |
| returns `None` or garbage | forfeits |
| runs out of clock time | loses on time (`reason` = flagged) |
''')

code(r'''
@dataclass
class GameResult:
    white: str
    black: str
    result: str                  # "1-0" | "0-1" | "1/2-1/2"
    reason: str                  # checkmate | stalemate | flagged | bot error | ...
    plies: int
    start_fen: str
    final_fen: str
    white_time_left: Optional[float] = None
    black_time_left: Optional[float] = None
    moves: Optional[list] = None  # SAN list, only when record=True

def play_game(
    white: str,
    black: str,
    *,
    variant: Variant = STANDARD,
    time_control: TimeControl = UNLIMITED,
    seed: int = 0,
    max_plies: int = MAX_PLIES,
    record: bool = False,
    adjudicate_after: Optional[int] = ADJUDICATE_AFTER,
    adjudicate_material: int = ADJUDICATE_MATERIAL,
) -> GameResult:
    """Play one game between two registered bots. Deterministic given (seed, params)."""
    rng = random.Random(seed)
    board = variant.new_board(rng)
    start_fen = board.fen()
    cap = variant.max_plies or max_plies
    remaining = time_control.start()          # None when unlimited
    names = {chess.WHITE: white, chess.BLACK: black}
    moves = [] if record else None
    plies = 0

    def finish(result: str, reason: str) -> GameResult:
        return GameResult(
            white=white, black=black, result=result, reason=reason, plies=plies,
            start_fen=start_fen, final_fen=board.fen(),
            white_time_left=None if remaining is None else remaining[chess.WHITE],
            black_time_left=None if remaining is None else remaining[chess.BLACK],
            moves=moves,
        )

    def win_for(color: bool, reason: str) -> GameResult:
        return finish("1-0" if color == chess.WHITE else "0-1", reason)

    while True:
        color = board.turn

        # ── custom end conditions first (variants may end the game here) ──
        custom = variant.result(board, plies)
        if custom is not None:
            result, reason = custom
            return finish(result, reason)

        # ── what the bot sees + which moves it may play ──
        view = variant.view(board, color)
        if view is board:
            view = board.copy()               # private copy: bot search can push/pop safely
        allowed = list(variant.legal_moves(board, view, color, rng))
        if not allowed:
            if board.is_checkmate():
                return win_for(not color, "checkmate")
            return finish("1/2-1/2", "stalemate / no legal moves")

        if remaining is not None and remaining[color] <= 0:
            return win_for(not color, "flagged (time out)")

        # ── ask the bot ──
        t0 = time.perf_counter()
        try:
            move = BOTS[names[color]](view, list(allowed), rng)
            if isinstance(move, str):
                move = chess.Move.from_uci(move)
        except Exception as exc:
            return win_for(not color,
                           f"bot error ({names[color]}): {type(exc).__name__}: {exc}")
        elapsed = time.perf_counter() - t0

        if remaining is not None:
            remaining[color] -= elapsed
            if remaining[color] <= 0:
                return win_for(not color, "flagged (time out)")

        if not isinstance(move, chess.Move) or move not in set(allowed):
            return win_for(not color, f"illegal move from {names[color]}: {move!r}")

        # ── apply it ──
        try:
            san = board.san(move) if moves is not None else None
            board.push(move)
        except Exception as exc:
            return win_for(not color, f"unplayable move from {names[color]}: {exc}")
        if moves is not None:
            moves.append(san)
        plies += 1
        variant.on_move(board, move)

        # ── did the game end? ──
        if board.is_checkmate():
            # `color` just moved and mated the opponent -> `color` wins
            return win_for(color, "checkmate")
        if board.is_stalemate():
            return finish("1/2-1/2", "stalemate")
        if board.is_insufficient_material():
            return finish("1/2-1/2", "insufficient material")
        if board.can_claim_draw():
            return finish("1/2-1/2", "draw by claim (repetition / fifty-move)")
        if (adjudicate_after is not None and plies >= adjudicate_after
                and abs(material_score(board, chess.WHITE)) <= adjudicate_material):
            return finish("1/2-1/2",
                          f"adjudicated draw (material within {adjudicate_material})")
        if plies >= cap:
            return finish("1/2-1/2", f"move cap reached ({cap} plies)")
''')

# ── 6. Rendering + single-game demo ─────────────────────────────────────
md(r'''
## 6. Single game demo

`show_game` prints the SAN score sheet and renders the final position as an SVG board.
''')

code(r'''
def _render(board: chess.Board, size: int = 420) -> None:
    try:
        from IPython.display import display, SVG
        import chess.svg
        display(SVG(chess.svg.board(board=board, size=size)))
    except Exception:
        print(board)          # outside Jupyter (e.g. plain python) just print ASCII

def show_game(result: GameResult, size: int = 420) -> None:
    """Print the score sheet and render the final position."""
    print(f"{result.white} vs {result.black}  —  {result.result} "
          f"({result.reason}, {result.plies} plies)")
    if result.moves:
        for i in range(0, len(result.moves), 2):
            line = f"{i // 2 + 1}. {result.moves[i]}"
            if i + 1 < len(result.moves):
                line += f"  {result.moves[i + 1]}"
            print(line)
    else:
        print("(no score sheet — pass record=True to play_game)")
    if result.white_time_left is not None:
        print(f"time left — {result.white}: {result.white_time_left:.1f}s | "
              f"{result.black}: {result.black_time_left:.1f}s")
    _render(chess.Board(result.final_fen), size)

def replay(result: GameResult) -> chess.Board:
    """Rebuild the game from a recorded score sheet (requires record=True)."""
    board = chess.Board(result.start_fen)
    if result.moves:
        for san in result.moves:
            board.push_san(san)
    else:
        board.set_fen(result.final_fen)
    return board
''')

code(r'''
# Play a single game — change the names / seed to experiment.
# Clocked game: add time_control=TimeControl(seconds=180, increment=2)  (3+2 blitz)
game = play_game("material_bot", "minimax_bot", seed=42, record=True)
show_game(game)
''')

# ── 7. Tournaments ──────────────────────────────────────────────────────
md(r'''
## 7. Tournaments — round robin

`run_round_robin(bots, games_per_pairing, ...)` plays **every pair**
`games_per_pairing` times with colors alternating, then returns
`(standings_df, list_of_GameResult)`.

- Points: win = 1, draw = ½. Tie-break: **Buchholz** (sum of opponents' scores), then wins.
- Use an **even** `games_per_pairing` for perfect color balance (a warning fires if odd).
- `workers="auto"` spreads games across every CPU core using fork-based multiprocessing;
  if the environment blocks it, the notebook falls back to single-process with a warning.
- Same `seed` ⇒ identical games, whatever `workers` is set to.
''')

code(r'''
# ═══════════════════════════════════════════════════════════════════════
#  TOURNAMENT ENGINE — round robin, color-balanced, parallel
# ═══════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class GameSpec:
    white: str
    black: str
    seed: int

_PARALLEL_DISABLED = False   # flips to True if this environment rejects multiprocessing

def _resolve_workers(workers) -> int:
    if workers == "auto":
        return max(1, os.cpu_count() or 1)
    return max(1, int(workers))

def _chunks(seq: list, size: int) -> list:
    return [seq[i:i + size] for i in range(0, len(seq), size)]

def _play_specs(specs: list, cfg: dict) -> list:
    return [play_game(s.white, s.black, **cfg) for s in specs]

def _tally(bots, results):
    """Aggregate results into score / W / D / L / opponent counters."""
    score = {b: 0.0 for b in bots}
    w = {b: 0 for b in bots}
    d = {b: 0 for b in bots}
    l = {b: 0 for b in bots}
    opponents = {b: [] for b in bots}
    for r in results:
        wb, bb = r.white, r.black
        if r.result == "1-0":
            score[wb] += 1; w[wb] += 1; l[bb] += 1
        elif r.result == "0-1":
            score[bb] += 1; w[bb] += 1; l[wb] += 1
        else:
            score[wb] += 0.5; score[bb] += 0.5; d[wb] += 1; d[bb] += 1
        opponents[wb].append(bb)
        opponents[bb].append(wb)
    return score, w, d, l, opponents

def standings(bots, results) -> pd.DataFrame:
    """Score table: win=1, draw=0.5; tie-break = Buchholz (sum of opponents' scores)."""
    bots = list(bots)
    score, w, d, l, opponents = _tally(bots, results)
    rows = []
    for b in bots:
        games = w[b] + d[b] + l[b]
        rows.append({
            "bot": b, "games": games, "score": score[b],
            "score%": round(100.0 * score[b] / games, 1) if games else 0.0,
            "W": w[b], "D": d[b], "L": l[b],
            "buchholz": round(sum(score[o] for o in opponents[b]), 2),
        })
    df = (pd.DataFrame(rows)
          .sort_values(["score", "buchholz", "W", "bot"],
                       ascending=[False, False, False, True])
          .reset_index(drop=True))
    df.insert(0, "rank", range(1, len(df) + 1))
    return df

def _sequential(specs, cfg, verbose) -> list:
    results = []
    for i, spec in enumerate(specs, 1):
        results.append(play_game(spec.white, spec.black, **cfg))
        if verbose and (i % 10 == 0 or i == len(specs)):
            print(f"\r  played {i}/{len(specs)} games", end="", flush=True)
    if verbose:
        print()
    return results

def _execute(specs, cfg, *, workers, verbose, executor=None) -> list:
    """Run all game specs, in parallel when possible.

    Results never depend on the worker count — seeds alone decide each game.
    """
    global _PARALLEL_DISABLED
    if not specs:
        return []
    workers = _resolve_workers(workers)
    if _PARALLEL_DISABLED or workers == 1 or len(specs) < 4:
        return _sequential(specs, cfg, verbose)
    own_executor = executor is None
    try:
        if own_executor:
            executor = ProcessPoolExecutor(
                max_workers=min(workers, len(specs)),
                mp_context=multiprocessing.get_context("fork"),
            )
        batches = _chunks(specs, math.ceil(len(specs) / (workers * 4)))
        futures = [executor.submit(_play_specs, batch, cfg) for batch in batches]
        results = []
        for fut in as_completed(futures):
            results.extend(fut.result())
            if verbose:
                print(f"\r  played {len(results)}/{len(specs)} games", end="", flush=True)
        if verbose:
            print()
        return results
    except Exception as exc:
        _PARALLEL_DISABLED = True
        warnings.warn(
            f"parallel execution failed ({type(exc).__name__}); falling back to "
            "single-process (set workers=1 to silence)",
            RuntimeWarning, stacklevel=2,
        )
        return _sequential(specs, cfg, verbose)
    finally:
        if own_executor and executor is not None:
            try:
                executor.shutdown(wait=True)
            except Exception:
                pass

def run_round_robin(
    bots,
    games_per_pairing: int = 2,
    *,
    variant: Variant = STANDARD,
    time_control: TimeControl = UNLIMITED,
    seed: int = 0,
    max_plies: int = MAX_PLIES,
    workers=DEFAULT_WORKERS,
    record: bool = False,
    adjudicate_after: Optional[int] = ADJUDICATE_AFTER,
    adjudicate_material: int = ADJUDICATE_MATERIAL,
    verbose: bool = True,
    executor=None,          # internal: reuse a shared pool (run_repeated_tournaments)
) -> tuple:
    """Round robin: every pair plays `games_per_pairing` games, colors alternating.

    Returns (standings DataFrame, list of GameResult).
    """
    bots = list(bots)
    if len(bots) < 2:
        raise ValueError("a tournament needs at least 2 bots")
    missing = [b for b in bots if b not in BOTS]
    if missing:
        raise KeyError(f"unknown bot(s) {missing}; registered bots: {available_bots()}")
    if len(set(bots)) != len(bots):
        raise ValueError("duplicate bot names in the participant list")
    if games_per_pairing < 1:
        raise ValueError("games_per_pairing must be >= 1")
    if games_per_pairing % 2:
        warnings.warn("odd games_per_pairing gives unequal colors; prefer an even number")

    cfg = dict(variant=variant, time_control=time_control, max_plies=max_plies,
               record=record, adjudicate_after=adjudicate_after,
               adjudicate_material=adjudicate_material)

    seed_rng = random.Random(seed)
    specs = []
    for i, j in itertools.combinations(range(len(bots)), 2):
        for g in range(games_per_pairing):
            w, b = (bots[i], bots[j]) if g % 2 == 0 else (bots[j], bots[i])
            specs.append(GameSpec(w, b, seed_rng.getrandbits(63)))

    t0 = time.perf_counter()
    if verbose:
        pairs = len(bots) * (len(bots) - 1) // 2
        print(f"round robin: {len(bots)} bots, {pairs} pairs x "
              f"{games_per_pairing} games = {len(specs)} games")
    results = _execute(specs, cfg, workers=workers, verbose=verbose, executor=executor)
    elapsed = time.perf_counter() - t0
    if verbose:
        print(f"done in {elapsed:.1f}s ({len(specs) / max(elapsed, 1e-9):.1f} games/s, "
              f"workers={workers})")
    return standings(bots, results), results
''')

code(r'''
# ── Demo tournament (fast: 4 bots x 6 pairs x 4 games = 24 games) ──────
print("registered bots:", available_bots())
df, games = run_round_robin(
    ["random_bot", "material_bot", "minimax_bot", "hello_bot"],
    games_per_pairing=4,   # even => perfect color balance
    seed=1,
)
df
''')

# ── 8. Scaling up ───────────────────────────────────────────────────────
md(r'''
## 8. Scaling up — hundreds of tournaments

`run_repeated_tournaments(n_tournaments=300, ...)` runs N independent round-robins
with different seeds and aggregates them into one leaderboard:

- **score%** — points per game (0–100)
- **avg_pts/tourn** — average points per tournament
- **avg_rank / firsts** — how often each bot finishes #1
- **W / D / L** totals across every game played

Design notes for speed:

- One worker pool is **reused across all tournaments** (no per-tournament startup cost).
- Only counters are kept in memory — flat memory use no matter how many tournaments.
- Games = `n_tournaments × pairs × games_per_pairing`, pairs = `B(B−1)/2`.
  Example: 6 bots × 15 pairs × 4 games × 300 tournaments = **18,000 games**.
''')

code(r'''
def run_repeated_tournaments(
    n_tournaments: int,
    bots,
    games_per_pairing: int = 2,
    *,
    variant: Variant = STANDARD,
    time_control: TimeControl = UNLIMITED,
    seed: int = 0,
    max_plies: int = MAX_PLIES,
    workers=DEFAULT_WORKERS,
    adjudicate_after: Optional[int] = ADJUDICATE_AFTER,
    adjudicate_material: int = ADJUDICATE_MATERIAL,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run `n_tournaments` independent round-robins (different seeds) and aggregate.

    This is the "several hundred tournaments" entry point: one pool of workers is
    reused across all tournaments and only counters are kept, so memory stays flat.
    """
    global _PARALLEL_DISABLED
    bots = list(bots)
    if len(bots) < 2:
        raise ValueError("need at least 2 bots")
    missing = [b for b in bots if b not in BOTS]
    if missing:
        raise KeyError(f"unknown bot(s) {missing}; registered bots: {available_bots()}")

    executor = None
    if not _PARALLEL_DISABLED and _resolve_workers(workers) > 1:
        try:
            executor = ProcessPoolExecutor(
                max_workers=_resolve_workers(workers),
                mp_context=multiprocessing.get_context("fork"),
            )
        except Exception as exc:
            _PARALLEL_DISABLED = True
            warnings.warn(
                f"could not start worker pool ({type(exc).__name__}); running sequentially",
                RuntimeWarning, stacklevel=2,
            )

    n = len(bots)
    score_tot = {b: 0.0 for b in bots}
    games_tot = {b: 0 for b in bots}
    w_tot = {b: 0 for b in bots}
    d_tot = {b: 0 for b in bots}
    l_tot = {b: 0 for b in bots}
    rank_sum = {b: 0 for b in bots}
    firsts = {b: 0 for b in bots}

    t0 = time.perf_counter()
    total_games = 0
    try:
        for t in range(n_tournaments):
            _, results = run_round_robin(
                bots, games_per_pairing,
                variant=variant, time_control=time_control,
                seed=seed + t * 104729,       # independent, reproducible draw
                max_plies=max_plies, workers=workers, verbose=False,
                adjudicate_after=adjudicate_after,
                adjudicate_material=adjudicate_material,
                executor=executor,
            )
            df = standings(bots, results)      # ordering = ranks
            total_games += len(results)
            for bot_name, rank in zip(df["bot"], df["rank"]):
                rank_sum[bot_name] += int(rank)
                if rank == 1:
                    firsts[bot_name] += 1
            score, w, d, l, _ = _tally(bots, results)
            for b in bots:
                score_tot[b] += score[b]
                games_tot[b] += w[b] + d[b] + l[b]
                w_tot[b] += w[b]
                d_tot[b] += d[b]
                l_tot[b] += l[b]
            if verbose and ((t + 1) % max(1, n_tournaments // 10) == 0
                            or t + 1 == n_tournaments):
                rate = total_games / max(time.perf_counter() - t0, 1e-9)
                print(f"\r  tournament {t + 1}/{n_tournaments}  "
                      f"({total_games} games, {rate:.0f} games/s)",
                      end="", flush=True)
    finally:
        if executor is not None:
            try:
                executor.shutdown(wait=True)
            except Exception:
                pass
    if verbose:
        print(f"\n  finished {n_tournaments} tournaments "
              f"({total_games} games) in {time.perf_counter() - t0:.1f}s")

    rows = []
    for b in bots:
        rows.append({
            "bot": b,
            "tournaments": n_tournaments,
            "games": games_tot[b],
            "score%": round(100.0 * score_tot[b] / max(games_tot[b], 1), 1),
            "avg_pts/tourn": round(score_tot[b] / n_tournaments, 2),
            "W": w_tot[b], "D": d_tot[b], "L": l_tot[b],
            "avg_rank": round(rank_sum[b] / n_tournaments, 2),
            "firsts": firsts[b],
        })
    return (pd.DataFrame(rows)
            .sort_values(["score%", "avg_rank"], ascending=[False, True])
            .reset_index(drop=True))
''')

code(r'''
# ── Demo: repeated tournaments. Raise n_tournaments to 300 for the real run. ──
summary = run_repeated_tournaments(
    n_tournaments=10,
    bots=["random_bot", "material_bot", "minimax_bot", "hello_bot"],
    games_per_pairing=2,
    seed=123,
)
summary
''')

# ── 9. Cheat sheet ──────────────────────────────────────────────────────
md(r'''
## 9. Tuning & editing cheat sheet

**Speed**

- `max_plies` (default 300): hard draw cap — the biggest lever on worst-case game length.
- `adjudicate_after=80, adjudicate_material=50`: declare a draw once material is nearly
  equal after ply 80 — big speedup for grinding endgames. Default off (exact rules).
- Keep bulk-run bots shallow (depth 1–2 searches): one slow bot caps the whole tournament's
  throughput.
- `workers="auto"` (default) uses every core; `workers=1` forces single-process.
- After a multiprocessing failure the notebook stays sequential for safety — restart the
  runtime to re-enable it (or set `workers=1` to silence the warning).

**Reproducibility**

- `seed` fully determines every game; worker count never changes results.
- Bots get a seeded `rng` as their 3rd argument — use it instead of the global `random`.

**Clocks**

- `time_control=TimeControl(seconds=180, increment=2)` → 3+2 blitz; hitting 0 = loss
  (`reason = "flagged (time out)"`). Default is `UNLIMITED`.

**Robustness / forfeits**

- Bot raised / returned an illegal move / returned nothing → that game is forfeited and the
  reason shows up in `GameResult.reason`; the tournament keeps going.
- The bot always receives a **private board copy**, so search code that pushes/pops is safe.

**Results plumbing**

- `GameResult` fields: `white, black, result, reason, plies, start_fen, final_fen,
  white_time_left, black_time_left, moves` (SAN list when `record=True`).
- `show_game(result)` → score sheet + SVG board; `replay(result)` → `chess.Board` you can
  keep animating.
- `run_round_robin` returns `(standings_df, results)`; `run_repeated_tournaments` returns
  one aggregated leaderboard `DataFrame`.

**Adding a variant** — subclass `Variant`, override the hooks you need, then pass
`variant=MyVariant()` anywhere a `variant=` argument is accepted (see section 4 for
fog-of-war and random-back-rank sketches).
''')

# ════════════════════════════════════════════════════════════════════════
nb = {
    "cells": cells,
    "metadata": {
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = "chess_bot_tournament.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
    f.write("\n")

print(f"wrote {out}: {len(cells)} cells "
      f"({sum(1 for c in cells if c['cell_type'] == 'code')} code, "
      f"{sum(1 for c in cells if c['cell_type'] == 'markdown')} markdown)")
