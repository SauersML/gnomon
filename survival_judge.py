"""Survival predictions against the true risks: gnomon's, and those of a proportional-hazards model with a Gompertz baseline."""
import sys, numpy as np
from scipy.optimize import minimize
root, predicted = sys.argv[1], sys.argv[2]
rows = lambda p: [l.rstrip("\n").split("\t") for l in open(p) if not l.startswith("##")]
T = rows(root + "/survival.tsv"); A = np.array(T[1:])[:, 1:].astype(float)
entry, leave, event, score, sex, pc1, pc2 = A[:, 0], A[:, 1], A[:, 2], A[:, 4], A[:, 5], A[:, 6], A[:, 7]
truth = np.array([float(l[1]) for l in rows(root + "/survival.expected")[1:]])
age = lambda t: (t - 60) / 10
def fit(X):
    def loss(w):
        b = w[1] if abs(w[1]) > 1e-9 else 1e-9
        eta = w[0] + X @ w[2:]
        H = np.exp(eta) * (np.exp(b * age(leave)) - np.exp(b * age(entry))) / b
        return H.sum() - (event * (eta + b * age(leave))).sum()
    w = minimize(loss, np.r_[-1.5, 0.01, np.zeros(X.shape[1])], method="BFGS").x
    b = w[1] if abs(w[1]) > 1e-9 else 1e-9
    return 1 - np.exp(-np.exp(w[0] + X @ w[2:]) * (np.exp(b * age(entry + 10)) - np.exp(b * age(entry))) / b)
def say(name, p):
    e = np.sqrt(((p - truth) ** 2).sum() / ((truth - truth.mean()) ** 2).sum())
    print("  %-34s typical error %.2f | mean %.4f (true %.4f) | spread %.4f (true %.4f) | correlation %.3f | worst %.3f"
          % (name, e, p.mean(), truth.mean(), p.std(), truth.std(), np.corrcoef(p, truth)[0, 1], np.abs(p - truth).max()))
print(root.split("/")[-1], "events %d, competing %d of %d" % (event.sum(), A[:, 3].sum(), len(event)))
P = rows(predicted); c = P[0].index("conditional_risk")
say("gnomon", np.array([float(l[c]) for l in P[1:]]))
say("textbook, score sex PC1 PC2", fit(np.c_[score, sex, pc1, pc2]))
say("textbook, with score x PC2 too", fit(np.c_[score, sex, pc1, pc2, score * pc2]))
