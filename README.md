# How to Fine-Tune an Embedding Model for Search With Hard Negatives

**TL;DR:** To fine-tune an embedding model for search, train it on question and answer pairs where every other answer in the batch counts as wrong. It learns only from wrong answers that look almost right, so add those on purpose and drop any that are actually correct.

Published from [The AI Commit](https://theaicommit.com/#2026-11-27/code) — Hands-on Techniques, 2026-11-27.

## Run

```bash
python3 code_example.py
```

## Output

```
Where one query's gradient goes, batch of 64 (positive 0.80, three near misses):
  scale     1: top 3 negatives carry  7.9% of the push, the other 60 carry 92.1%
  scale    20: top 3 negatives carry 99.9% of the push, the other 60 carry  0.1%
  scale   100: top 3 negatives carry 100.0% of the push, the other 60 carry  0.0%

Three synthetic corpora, ~229 passages and 110 training pairs each
                         recall@1   both answers in top 3   mined negatives that were correct
  untrained               0.021          0.009                  -
  in-batch only           0.717          0.675                  -
  mined, no filter        0.787          0.698                  30%
  mined, < 0.95 x pos     0.792          0.752                  7%

```

## Code

See [`code_example.py`](code_example.py).
