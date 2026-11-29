import numpy as np, ot
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
X, y = load_iris(return_X_y=True)
X = (X - X.mean(0)) / X.std(0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

scales = [0, 0.1, 0.25, 0.5, 1.0, 2.0]
a = np.ones(len(Xtr)) / len(Xtr)
res = []
for b in scales:
    Xn = Xtr + rng.laplace(0, b, Xtr.shape)
    M = ot.dist(Xtr, Xn)
    w2 = np.sqrt(ot.emd2(a, a, M))
    sk = float(np.squeeze(ot.sinkhorn2(a, a, M, reg=0.5)))
    acc = LogisticRegression(max_iter=1000).fit(Xn, ytr).score(Xte, yte)
    res.append((b, w2, sk, acc))
    print(f"scale={b}: W2={w2:.3f}  Sinkhorn={sk:.3f}  accuracy={acc:.3f}")

b, w2, sk, acc = zip(*res)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].plot(b, w2, "o-", label="exact W2"); ax[0].plot(b, np.sqrt(np.maximum(sk, 0)), "s--", label="Sinkhorn (sqrt)")
ax[0].set_xlabel("noise scale"); ax[0].set_ylabel("distance to original data"); ax[0].legend()
ax[1].plot(b, acc, "o-"); ax[1].set_xlabel("noise scale"); ax[1].set_ylabel("test accuracy")
plt.tight_layout(); plt.savefig("results.png", dpi=150)
