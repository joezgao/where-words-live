"""Evidence lines for the share card: for each centre word and its 10 nearest neighbours (cosine,
48-d, the float16 vectors the page uses), the shortest line of the cleaned corpus (same cleaning as
train/w2v.py) where both words sit within the training window (5 tokens). None = no such line;
the card then draws a dotted connector. Run from the repo root: python og/evidence.py king"""
import json, re, sys
sys.path.insert(0, 'train')
from w2v import is_speaker, is_header
import numpy as np
d = json.load(open('train/data.json'))
words = d['words']; import base64; V = np.frombuffer(base64.b64decode(d['vec']), dtype=np.float16).astype(np.float64).reshape(len(words), -1)
U = V / np.linalg.norm(V, axis=1, keepdims=True)
raw = open('input.txt').read().split('\n')
lines = [l.strip() for i, l in enumerate(raw) if not is_speaker(raw, i) and not is_header(l) and l.strip()]
tok = lambda s: [w for w in (t.strip("'") for t in re.findall(r"[a-z']+", s.lower())) if w]
TL = [tok(l) for l in lines]
out = {}
for centre in sys.argv[1:]:
    i = words.index(centre); s = U @ U[i]; s[i] = -np.inf
    nb = [words[j] for j in np.lexsort((np.arange(len(s)), -s))[:10]]
    res = []
    for w in nb:
        best = None
        for l, t in zip(lines, TL):
            pa = [k for k, x in enumerate(t) if x == centre]; pb = [k for k, x in enumerate(t) if x == w]
            if pa and pb and min(abs(a - b) for a in pa for b in pb) <= 5:
                if best is None or len(l) < len(best): best = l
        res.append({'word': w, 'cos': round(float(s[words.index(w)]), 2), 'line': best})
    out[centre] = res
json.dump(out, open('og/evidence.json', 'w'), indent=1)
for c, r in out.items():
    print('==', c)
    for x in r: print(f"  {x['word']:12} {x['cos']}  {x['line']}")
