"""Train the conditional neural language model. Requires NumPy; runtime inference does not."""
import json
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
cards = json.loads((ROOT / "data/playbooks.json").read_text(encoding="utf-8"))
tokenize = lambda text: re.findall(r"[a-z]+(?:-[a-z]+)*|[?]", text.lower())
vocab = ["<s>", "</s>"] + sorted({w for c in cards for q in c["questions"] for w in tokenize(q)})
ids = {w: i for i, w in enumerate(vocab)}
rows = []
for group, card in enumerate(cards):
    for question in card["questions"]:
        seq = [0, 0] + [ids[w] for w in tokenize(question)] + [1]
        rows.extend((group, seq[t-2], seq[t-1], seq[t]) for t in range(2, len(seq)))
group, before, last, label = np.array(rows).T
rng = np.random.default_rng(72)
n, h = len(vocab), 20
params = [rng.normal(0, .13, (width, h)) for width in [len(cards), n, n]]
params += [rng.normal(0, .13, (h, n)), np.zeros(n)]
first = [np.zeros_like(p) for p in params]
second = [np.zeros_like(p) for p in params]
for step in range(1, 401):
    a,b,c,w,bias = params
    hidden = np.tanh(a[group] + b[before] + c[last])
    score = hidden @ w + bias
    prob = np.exp(score - score.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    error = prob.copy()
    error[np.arange(len(label)), label] -= 1
    error /= len(label)
    delta = (error @ w.T) * (1 - hidden**2)
    grad = [np.zeros_like(p) for p in params[:3]]
    for target, index in zip(grad, (group, before, last)):
        np.add.at(target, index, delta)
    grad += [hidden.T @ error, error.sum(axis=0)]
    for p,g,m,v in zip(params, grad, first, second):
        m *= .9
        m += .1*g
        v *= .999
        v += .001*g*g
        p -= .025*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
model = {"vocab":vocab, "families":[c["id"] for c in cards], "parameters":sum(p.size for p in params),
         "weights":[p.round(5).tolist() for p in params]}
(ROOT / "data/model.json").write_text(json.dumps(model, separators=(",",":")),encoding="utf-8")
print(f'{len(rows)} training targets, {len(vocab)} tokens, {model["parameters"]} parameters')
