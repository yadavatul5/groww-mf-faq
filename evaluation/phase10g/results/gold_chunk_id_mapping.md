# Phase 10G — Gold chunk ID changes

Frozen Phase 10A baseline gold remains in `evaluation/baseline/dataset.jsonl`
(sha256 recorded in `documents/evals.md` §2.1). That file was **not**
rewritten. Corrected Path C labels for the restored document bodies live in
`evaluation/phase10g/path_c_gold.py`.

## Chunk ID mapping (production heading-only → corrected bodies)

| Old id (10A / frozen dataset) | New id(s) after 10G |
| --- | --- |
| `elss-lock-in:a-guide-to-elss-equity-linked-savings-scheme` | same id (body restored) |
| `elss-lock-in:meaning-of-elss` | same id (body restored) |
| `elss-lock-in:how-elss-works` | `elss-lock-in:how-elss-works:0`, `…:1` |
| `elss-lock-in:benefits-of-elss` | `elss-lock-in:benefits-of-elss:0`, `…:1` |
| `elss-lock-in:key-features-of-elss` | `elss-lock-in:key-features-of-elss:0`, `…:1` |
| `capital-gains-statement:calculators` | **removed** (sidebar chrome) |
| `capital-gains-statement:related-articles` | **removed** (sidebar chrome) |
| — | `capital-gains-statement:how-to-get-capital-gain-statement-for-mutual-funds:0`, `…:1` |
| — | `capital-gains-statement:mutual-fund-houses` |
| — | `capital-gains-statement:cams-portal:0`, `…:1` |
| — | `capital-gains-statement:kfintech-portal:0`, `…:1` |
| — | `capital-gains-statement:online-platforms:0`, `…:1` |
| — | `capital-gains-statement:disclaimer` |

## Path C question → corrected gold set

| ID | 10A gold (frozen dataset) | 10G gold (`path_c_gold.py`) |
| --- | --- | --- |
| GD01 | how-elss-works, key-features-of-elss | meaning-of-elss, how-elss-works:0 |
| GD02 | meaning-of-elss | meaning-of-elss |
| GD03 | how-elss-works | how-elss-works:0/:1, meaning-of-elss, guide |
| GD04 | benefits-of-elss | benefits-of-elss:0/:1 |
| GD05 | key-features-of-elss | key-features-of-elss:0/:1 |
| GD06 | a-guide-to-elss-… | a-guide-to-elss-… |
| GD07 | how-elss-works, key-features-of-elss | meaning-of-elss, how-elss-works:0 |
| GD08 | [] (empty) | CAS download section set (9 ids) |
| GD09 | [] | same CAS download set |
| GD10 | calculators | [] (chrome removed) |
| GD11 | related-articles | [] (chrome removed; Phase 10D routing) |
| GD12 | [] | CAS download set |
| GD13 | meaning-of-elss, guide | meaning-of-elss, guide |
| GD14 | [] | CAS download set |

Scheme chunk ids (70) are unchanged between 10A and 10G.
