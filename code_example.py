"""Fine-tune a tiny search embedding model with in-batch and mined hard negatives.

Pure-Python versions of what Sentence Transformers gives you as MultipleNegativesRankingLoss
(info_nce_grads), BatchSamplers.NO_DUPLICATES (no_duplicate_batches) and a hard-negative
miner with a false-negative filter (mine_hard_negatives). The model is one linear layer; the
corpus is synthetic, and half its meanings have a second, paraphrased passage that is also a
correct answer. Run: python3 code_example.py
"""
import math, random

SCALE = 20.0          # 1 / temperature. Raise it and the gradient piles onto the top negative
MAX_RATIO = 0.95      # drop a mined negative scoring above 95% of the positive: likely correct
BATCH, EPOCHS, LR = 16, 12, 0.05
D, K, DIM = 40, 10, 12  # input features, hidden meaning size, embedding size

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def embed(W, x):
    u = [dot(row, x) for row in W]
    n = math.sqrt(dot(u, u)) or 1e-9
    return u, n, [v / n for v in u]          # keep u and n: the backward pass needs them

def info_nce_grads(qs, ps, scale=SCALE):
    """Loss and gradients for query i whose positive is column i. Every other column,
    in-batch or hard negative, is treated as wrong. Returns (loss, dq, dp)."""
    B = len(qs)
    dq, dp, loss = [[0.0] * len(qs[0]) for _ in qs], [[0.0] * len(ps[0]) for _ in ps], 0.0
    for i in range(B):
        logits = [scale * dot(qs[i], p) for p in ps]
        ex = [math.exp(v - max(logits)) for v in logits]
        prob = [e / sum(ex) for e in ex]
        loss -= math.log(prob[i]) / B
        for j, pj in enumerate(prob):
            g = (pj - (1.0 if j == i else 0.0)) * scale / B   # softmax minus one-hot
            for k in range(len(qs[i])):
                dq[i][k] += g * ps[j][k]
                dp[j][k] += g * qs[i][k]
    return loss, dq, dp

def no_duplicate_batches(pairs, batch, rng):
    """Like BatchSamplers.NO_DUPLICATES: a passage never sits in a batch twice, because the
    copy would be scored as a wrong answer to its own query."""
    pool = rng.sample(range(len(pairs)), len(pairs))
    while pool:
        b, seen, rest = [], set(), []
        for t in pool:
            if len(b) < batch and pairs[t][1] not in seen:
                b.append(t)
                seen.add(pairs[t][1])
            else:
                rest.append(t)
        yield b
        pool = rest

def mine_hard_negatives(W, pairs, passages, max_ratio=None):
    """For each (query, positive) pair, the highest-scoring other passage. With max_ratio,
    skip any candidate scoring above max_ratio * positive score: that one is probably right."""
    P = [embed(W, p)[2] for p in passages]
    out = {}
    for t, (x, pos, _) in enumerate(pairs):
        q = embed(W, x)[2]
        scores = [dot(q, p) for p in P]
        for j in sorted(range(len(P)), key=lambda j: -scores[j]):
            if j != pos and (max_ratio is None or scores[j] < max_ratio * scores[pos]):
                out[t] = j
                break
    return out

def train(pairs, passages, epochs, hard=None, seed=0):
    rng = random.Random(seed)
    W = [[rng.gauss(0, 0.3) for _ in range(D)] for _ in range(DIM)]
    for _ in range(epochs):
        for b in no_duplicate_batches(pairs, BATCH, rng):
            cols = [pairs[t][1] for t in b] + ([hard[t] for t in b] if hard else [])
            qe = [embed(W, pairs[t][0]) for t in b]
            pe = [embed(W, passages[c]) for c in cols]
            _, dq, dp = info_nce_grads([e[2] for e in qe], [e[2] for e in pe])
            xs = [pairs[t][0] for t in b] + [passages[c] for c in cols]
            for (u, n, e), g, x in zip(qe + pe, dq + dp, xs):
                s = dot(e, g)
                du = [(gk - ek * s) / n for gk, ek in zip(g, e)]  # back through normalize
                for r in range(DIM):
                    for c in range(D):
                        W[r][c] -= LR * du[r] * x[c]
    return W

def make_corpus(seed, meanings=150, train_meanings=110, paraphrase_frac=0.5):
    rng = random.Random(seed)
    # Aq: how users phrase a meaning, Ap: how the docs phrase it. Different words, same meaning.
    Aq, Ap = ([[rng.gauss(0, 1) for _ in range(K)] for _ in range(D)] for _ in range(2))
    say = lambda A, m: [dot(row, m) + rng.gauss(0, 1) for row in A]
    M = [[rng.gauss(0, 1) for _ in range(K)] for _ in range(meanings)]
    passages, owner, first = [], [], {}
    for i, m in enumerate(M):
        for _ in range(2 if rng.random() < paraphrase_frac else 1):
            first.setdefault(i, len(passages))
            passages.append(say(Ap, m))
            owner.append(i)
    pairs = [(say(Aq, M[i]), first[i], i) for i in range(train_meanings)]
    test = [(say(Aq, M[i]), i) for i in list(range(train_meanings, meanings)) + list(range(40))]
    return passages, owner, pairs, test

def evaluate(W, passages, owner, test, k=3):
    """recall@1, and for meanings with two correct passages: are BOTH in the top k?
    The second number is what a false negative damages: it trains a right answer down."""
    P = [embed(W, p)[2] for p in passages]
    hits, both, n_two = 0, 0, 0
    for x, i in test:
        q = embed(W, x)[2]
        ranked = sorted(range(len(P)), key=lambda j: -dot(q, P[j]))
        hits += owner[ranked[0]] == i
        if owner.count(i) == 2:
            n_two += 1
            both += sum(owner[j] == i for j in ranked[:k]) == 2
    return hits / len(test), both / max(n_two, 1)

def main():
    rng = random.Random(7)
    sims = [0.80] + [0.70, 0.62, 0.55] + [rng.uniform(-0.1, 0.3) for _ in range(60)]
    print("Where one query's gradient goes, batch of 64 (positive 0.80, three near misses):")
    for scale in (1.0, 20.0, 100.0):
        ex = [math.exp(scale * (s - 0.80)) for s in sims]
        neg = sum(ex[1:])
        print(f"  scale {scale:5.0f}: top 3 negatives carry {sum(ex[1:4]) / neg:5.1%}"
              f" of the push, the other 60 carry {sum(ex[4:]) / neg:5.1%}")

    filt = f"mined, < {MAX_RATIO} x pos"
    runs = {"untrained": [], "in-batch only": [], "mined, no filter": [], filt: []}
    wrong = {"mined, no filter": [], filt: []}
    for seed in (3, 4, 5):                 # average three corpora: one seed is noise
        passages, owner, pairs, test = make_corpus(seed)
        runs["untrained"].append(evaluate(train(pairs, passages, 0), passages, owner, test))
        base = train(pairs, passages, 6)   # stage 1: in-batch negatives only, used to mine
        runs["in-batch only"].append(evaluate(train(pairs, passages, EPOCHS), passages, owner, test))
        for label, ratio in (("mined, no filter", None), (filt, MAX_RATIO)):
            hard = mine_hard_negatives(base, pairs, passages, ratio)
            wrong[label].append(sum(owner[hard[t]] == pairs[t][2] for t in hard) / len(hard))
            runs[label].append(evaluate(train(pairs, passages, EPOCHS, hard=hard), passages, owner, test))
    print(f"\nThree synthetic corpora, ~{len(passages)} passages and {len(pairs)} training pairs each")
    print(f"  {'':22s} recall@1   both answers in top 3   mined negatives that were correct")
    for label, rs in runs.items():
        r1, b3 = (sum(r[n] for r in rs) / len(rs) for n in (0, 1))
        fn = f"{sum(wrong[label]) / 3:.0%}" if label in wrong else "-"
        print(f"  {label:22s}  {r1:.3f}          {b3:.3f}                  {fn}")

if __name__ == "__main__":
    main()
