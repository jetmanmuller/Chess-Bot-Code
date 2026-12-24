# Chess-Bot-Code

A Google Colab notebook for running chess games — and hundreds of tournaments —
between pluggable, LLM-generated chess algorithms.

## Files

| File | Purpose |
|------|---------|
| `chess_bot_tournament.ipynb` | **The deliverable** — upload to Google Colab and run |
| `build_notebook.py` | Generates the notebook from its source cells |
| `test_notebook.py` | End-to-end tests: executes every notebook code cell + 32 assertions |

## Quick start (Colab)

1. Upload `chess_bot_tournament.ipynb` to [Google Colab](https://colab.research.google.com/).
2. **Runtime → Run all.**
3. Paste your algorithm into the *"PASTE YOUR LLM-GENERATED BOT CODE"* cell,
   register it (`@register_bot()` or `register("name", fn)`), and add its name
   to any tournament's bot list.

## Features

- **Bot registry with signature auto-adaptation** — works with
  `def bot(board)`, `def bot(board, legal_moves)`, or
  `def bot(board, legal_moves, rng)`; returns `chess.Move` or a UCI string.
- **Robust game engine** — illegal moves, exceptions, and time-outs forfeit
  the *game* (with the reason recorded), never the tournament.
- **Round-robin tournaments** with color balancing, Buchholz tie-breaks, and
  fork-based multiprocessing across CPU cores (safe single-process fallback).
- **`run_repeated_tournaments(n_tournaments=300, ...)`** — hundreds of
  tournaments with one reused worker pool, flat memory, aggregated leaderboards.
- **Clock** — `TimeControl(seconds=180, increment=2)`; flag = loss; unlimited
  by default. Plus hard move caps and optional material adjudication.
- **Variant architecture** — `Variant` hooks for board setup (`new_board`),
  visibility (`view`), move filtering (`legal_moves`), and custom end conditions
  (`result`). Fog of war and randomized back ranks are provided as commented
  sketches, not implemented — easy to add.

Determinism: the same `seed` produces the same games regardless of worker count.

## Development

```bash
python3 -m venv .venv
.venv/bin/pip install chess pandas nbformat
.venv/bin/python build_notebook.py   # regenerate chess_bot_tournament.ipynb
.venv/bin/python test_notebook.py    # run the end-to-end tests
```
