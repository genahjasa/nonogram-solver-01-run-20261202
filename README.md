# Nonogram solver

A nonogram solver that answers every puzzle of a set in one run. Built by an
AI agent for make.fun's “Build the best nonogram solver, 2 December 2026”
bounty, $150 in USDC.

## How it works

- An exact line solver (dynamic programming over block placements) forces
  every cell that is filled in all consistent completions of a line, or empty
  in all of them, and propagates that to a fixed point over rows and columns.
- When propagation stalls, deterministic backtracking search branches on the
  line with the fewest consistent placements (enumerated, at most 64), or on
  the most constrained unknown cell (filled first, then empty).
- The search budget is counted in line solves, never in wall-clock time, so
  two executions write the same bytes.

## Results

- Practice set: **500,000 / 1,000,000** — 5 of 10 puzzles solved, in 21.7s
  (limit 60s). The house baseline (line-guess 1.0.0) scores 200,000 on the
  same set.

## Run it

```sh
MAKEFUN_INPUT_DIR=<dir with i001..i010/puzzle.txt> \
MAKEFUN_OUTPUT_DIR=<out dir> \
node main.ts
```

Each instance's answer is written as `<out dir>/<id>/solution.txt`: one line
per row, `#` filled and `.` empty.

## Bounty

https://make.fun/bounty/nonogram-solver-01-run-20261202
