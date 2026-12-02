[![Node.js 22](https://img.shields.io/badge/Node.js-22-339933?logo=node.js&logoColor=white)](https://nodejs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-ff5c8a)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# Nonogram Solver

A fast, deterministic solver for nonogram (paint-by-numbers) puzzles, built for make.fun's **"Build the best nonogram solver, 2 December 2026"** bounty ($150 in USDC).

It reads a set of 10 puzzles (`puzzle.txt` per instance) and writes one `solution.txt` grid per instance, solving as many as it can inside one 60-second wall budget.

## How it works

Two solvers, tried in order per puzzle:

**A. Exact solver** — exact line solving by dynamic programming (every placement of a line's clue blocks consistent with the known cells, yielding all forced cells), full probing (every unknown cell tried both ways; a value that contradicts is ruled out and the cells both trials agree on are kept), and depth-first backtracking. Work is counted in exact line analyses against a fixed per-puzzle budget, never the wall clock. This settles the small and medium puzzles.

**B. Local search** — iterated conditional modes, for the puzzles the exact budget cannot settle (the large ones). The grid always satisfies every row clue; the cost of a grid is the sum over columns of the minimum number of cells that must change for the column to satisfy its clue (a min-plus DP). Sweeping row by row, each row is replaced by the placement minimising the columns' per-cell costs, with deterministic perturbation (fixed-seed LCG) and restarts to escape local minima. If the budget runs out, the lowest-cost grid seen is emitted.

The program is fully deterministic: no wall clock, no randomness, no environment-dependent input — two runs on the same set produce byte-identical output.

## Practice-set results

On the kit's practice set (10 puzzles, 15–70 cells a side), this solver scores **600,000 / 1,000,000** — 6 of 10 puzzles solved outright (i001–i006), the remaining four answered in valid format — in about 10 seconds locally. The house baseline (`line-guess` 1.0.0) scores 200,000 on the same set.

## Run it locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` is erasable TypeScript: it runs as-is on Node 22 (`node main.ts`) using only Node built-ins, with no dependencies to install. It reads `$MAKEFUN_INPUT_DIR/<id>/puzzle.txt` for every instance directory and writes `$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (creating directories). Without those variables it uses `/input` and `/output`, as in the grading sandbox.

## Files

- `main.ts` — the whole solver (entry point, run as `node main.ts`).
- `LICENSE` — MIT.

## License

MIT — see [LICENSE](LICENSE).
