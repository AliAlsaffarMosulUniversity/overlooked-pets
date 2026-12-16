"""Builds overlooked-training.ipynb from the cells below."""
import nbformat as nbf
C=[]
def md(s): C.append(('md',s.strip('\n')))
def code(s): C.append(('code',s.strip('\n')))
md('''
# Overlooked: finding the pets that donors scroll past

**Question.** Can we tell, from the facts on a pet's profile, which animals are likely to still be waiting after 100 days, so that small online gifts can go to them first?

**What this notebook does**
1. Builds a target from `AdoptionSpeed` (4 = not adopted after 100 days).
2. Validates on **rescuers the model has never seen** (grouped cross-validation).
3. Compares a tiny additive scorecard with simple baselines and with LightGBM.
4. Checks calibration, errors by group, and whether the explanations survive resampling.
5. Tests the app's gift-splitting rule on held-out pets.
6. Exports the scorecard as a small JSON file that runs in the browser.

**What it does not do.** The data has no donations in it. Nothing here measures how much money people would give.
''')
code('''
import glob, json, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import lightgbm as lgb
warnings.filterwarnings("ignore")
SEED = 7
rng = np.random.default_rng(SEED)

def find(pattern):
    roots = ["/kaggle/input/", "/kaggle/input/*/", "/kaggle/input/*/*/", "./data/"]   # no deep search: the image folders are huge
    hits = [h for root in roots for h in sorted(glob.glob(root + pattern))]
    assert hits, f"Attach the competition data: {pattern} not found"
    return hits[0]

df = pd.read_csv(find("petfinder-adoption-prediction/train/train.csv"))
df["y"] = (df["AdoptionSpeed"] == 4).astype(int)
print("profiles", len(df), "| rescuers", df.RescuerID.nunique(), "| still waiting after 100 days:", round(df.y.mean(), 4))
print(df.AdoptionSpeed.value_counts(normalize=True).sort_index().round(3).to_dict())
''')
md('''
## Features
Only facts a shelter can type into a short form. Each one is cut into a few plain bins, so every prediction is a sum of readable points.

`RescuerID` is used only to keep rescuers apart during validation. `State` is left out on purpose: a pet should not lose support because of where it lives.
''')
code('''
DOMESTIC_CAT = {264, 265, 266}   # domestic long / medium / short hair
MIXED = 307
YN = {1: "yes", 2: "no", 3: "unsure"}

def cut(v, edges, names):
    return names[int(np.searchsorted(edges, v, side="right"))]

AGE = ([2, 4, 7, 13, 37, 73], ["0-1m", "2-3m", "4-6m", "7-12m", "1-3y", "3-6y", "6y+"])
def row_bins(r):
    sp = "dog" if r["Type"] == 1 else "cat"
    n_desc = len(r["Description"]) if isinstance(r["Description"], str) else 0
    plain = r["Breed1"] == MIXED or r["Breed1"] in DOMESTIC_CAT
    return {
        "age":    sp + ":" + cut(r["Age"], *AGE),
        "breed":  sp + ":" + ("mixed" if plain else "named"),
        "sex":    {1: "male", 2: "female", 3: "group"}[r["Gender"]],
        "size":   {1: "small", 2: "medium", 3: "large", 4: "xlarge"}.get(r["MaturitySize"], "medium"),
        "fur":    {1: "short", 2: "medium", 3: "long"}.get(r["FurLength"], "short"),
        "coat":   "black" if r["Color1"] == 1 else "other",
        "vacc":   YN[r["Vaccinated"]],
        "worm":   YN[r["Dewormed"]],
        "ster":   YN[r["Sterilized"]],
        "health": {1: "healthy", 2: "minor", 3: "serious"}.get(r["Health"], "healthy"),
        "count":  cut(r["Quantity"], [2, 4], ["1", "2-3", "4+"]),
        "fee":    cut(r["Fee"], [1, 101], ["free", "1-100", "over100"]),
        "photos": cut(r["PhotoAmt"], [1, 2, 4, 6], ["0", "1", "2-3", "4-5", "6+"]),
        "video":  "yes" if r["VideoAmt"] > 0 else "no",
        "text":   cut(n_desc, [80, 250, 600], ["short", "medium", "long", "very long"]),
    }

B = pd.DataFrame([row_bins(r) for r in df.to_dict("records")])
X = pd.get_dummies(B, prefix_sep="=").astype(float)
y = df.y.values
groups = df.RescuerID.values
print(X.shape)
pd.concat([B, df.y], axis=1).groupby("age").y.agg(["size", "mean"]).round(3)
''')
md('''
## Validation on unseen rescuers
One rescuer often posts many similar animals. A random split would put near copies on both sides and make the model look better than it is, so whole rescuers are held out.
''')
code('''
folds = list(GroupKFold(5).split(X, y, groups))
def oof(fit_predict):
    p = np.zeros(len(y))
    for tr, te in folds:
        p[te] = fit_predict(tr, te)
    return p

def scorecard(tr, te, cols=None):
    Z = X if cols is None else X[[c for c in X if c.split("=")[0] in cols]]
    return LogisticRegression(C=0.3, max_iter=2000).fit(Z.iloc[tr], y[tr]).predict_proba(Z.iloc[te])[:, 1]

P = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=60,
         subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=SEED, verbose=-1)
def gbm(F, cats):
    F = F.copy()
    for c in cats: F[c] = F[c].astype("category")
    return lambda tr, te: lgb.LGBMClassifier(**P).fit(F.iloc[tr], y[tr]).predict_proba(F.iloc[te])[:, 1]

raw = df[["Type","Age","Breed1","Breed2","Gender","Color1","Color2","Color3","MaturitySize","FurLength",
          "Vaccinated","Dewormed","Sterilized","Health","Quantity","Fee","PhotoAmt","VideoAmt"]].copy()
raw["text_len"] = df.Description.fillna("").str.len()

pred = {
    "Base rate":              oof(lambda tr, te: np.full(len(te), y[tr].mean())),
    "Photos only":            oof(lambda tr, te: scorecard(tr, te, ["photos"])),
    "Age only":               oof(lambda tr, te: scorecard(tr, te, ["age"])),
    "Scorecard (deployed)":   oof(scorecard),
    "LightGBM, same bins":    oof(gbm(B, list(B))),
    "LightGBM, raw + breeds": oof(gbm(raw, ["Breed1","Breed2","Color1","Color2","Color3"])),
}
def ece(p, k=10):
    q = pd.qcut(pd.Series(p).rank(method="first"), k, labels=False)
    g = pd.DataFrame({"q": q, "p": p, "y": y}).groupby("q").mean()
    return float((g.p - g.y).abs().mean())

# confidence intervals resample whole rescuers
codes, uniq = pd.factorize(groups)
members = [np.flatnonzero(codes == i) for i in range(len(uniq))]
boots = [np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))]) for _ in range(300)]
def ci(f): 
    v = [f(b) for b in boots]
    return [round(float(a), 3) for a in np.percentile(v, [2.5, 97.5])]

res = []
for k, p in pred.items():
    res.append(dict(model=k, AUC=round(roc_auc_score(y, p), 3), AUC_CI=ci(lambda b: roc_auc_score(y[b], p[b])),
                    PR_AUC=round(average_precision_score(y, p), 3), Brier=round(brier_score_loss(y, p), 4), ECE=round(ece(p), 3)))
res = pd.DataFrame(res); res
''')
code('''
s, g = pred["Scorecard (deployed)"], pred["LightGBM, raw + breeds"]
gap = ci(lambda b: roc_auc_score(y[b], g[b]) - roc_auc_score(y[b], s[b]))
print("AUC given up by using the scorecard instead of the best LightGBM:", round(roc_auc_score(y, g) - roc_auc_score(y, s), 3), "95% CI", gap)
rs = np.random.RandomState(SEED).permutation(len(y)); pr = np.zeros(len(y))
for part in np.array_split(rs, 5):
    tr = np.setdiff1d(rs, part); pr[part] = scorecard(tr, part)
print("For comparison, a leaky random split would have reported AUC", round(roc_auc_score(y, pr), 3))

q = pd.qcut(pd.Series(s).rank(method="first"), 10, labels=False)
cal = pd.DataFrame({"q": q, "predicted": s, "observed": y}).groupby("q").mean()
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot([0, .7], [0, .7], "--", color="grey"); ax.plot(cal.predicted, cal.observed, "o-", color="#0E6B5C")
ax.set(xlabel="Predicted chance of waiting 100+ days", ylabel="Observed share", title="Calibration on unseen rescuers"); plt.show()
cal.round(3)
''')
md('''
## Where does it go wrong?
''')
code('''
e = B.assign(y=y, p=s, species=df.Type.map({1: "dog", 2: "cat"}))
rows = []
for c in ["species", "health", "photos", "sex"]:
    for v, d in e.groupby(c):
        if len(d) >= 100 and d.y.nunique() == 2:
            rows.append(dict(group=f"{c}: {v}", n=len(d), observed=round(d.y.mean(), 3), predicted=round(d.p.mean(), 3), AUC=round(roc_auc_score(d.y, d.p), 3)))
err = pd.DataFrame(rows); err
''')
md('''
## Do the explanations hold up?
The app shows donors *why* a pet is likely to be overlooked. If those reasons change when the data changes slightly, they should not be shown. We refit the scorecard on 200 resamples of rescuers and keep a reason only if its direction agrees in at least 95% of them.

These are associations in past listings, not causes.
''')
code('''
full = LogisticRegression(C=0.3, max_iter=2000).fit(X, y)
feat = [c.split("=")[0] for c in X]
share = X.mean().values
def centred(w):
    """Points relative to the average pet, feature by feature."""
    w = w.copy()
    for f in set(feat):
        i = [j for j, n in enumerate(feat) if n == f]
        w[i] -= (w[i] * share[i]).sum()
    return w
W = centred(full.coef_[0])
intercept = float(full.intercept_[0] + (full.coef_[0] * share).sum())
bw = np.array([centred(LogisticRegression(C=0.3, max_iter=500).fit(X.values[b], y[b]).coef_[0]) for b in boots[:200]])
agree = np.maximum((bw > 0).mean(0), (bw < 0).mean(0))
card = pd.DataFrame({"bin": X.columns, "points": W.round(3), "sign_agreement": agree.round(3), "share": share.round(3)})

def top3(w): return np.argsort(-(X.values[:3000] * w), axis=1)[:, :3]
ref = top3(W)
overlap = np.mean([[len(set(a) & set(c)) / 3 for a, c in zip(ref, top3(w))] for w in bw[:50]])
print("Average overlap of a pet's top 3 reasons across resamples:", round(float(overlap), 3))
print("Bins stable enough to show:", int((agree >= .95).sum()), "of", len(agree))
card.sort_values("points", ascending=False).head(12)
''')
md('''
## Does the gift-splitting rule reach the right pets?
The app offers *Spread my gift*. It splits money by predicted need, with a cap so no single animal takes it all:

`weight = max(0, chance - 0.15)^2`, then each pet is capped at its monthly need.

We replay this on held-out pets in groups of 40 (one shelter page) with money for about a quarter of the total need. The score is the share of money that reaches animals that really did wait 100+ days. Predictions come from models that never saw that rescuer.
''')
code('''
def split(chance, need, budget):
    left = np.array(need, float); out = np.zeros(len(left)); w = np.maximum(0, np.asarray(chance) - 0.15) ** 2 + 1e-6
    for _ in range(50):
        open_ = left > 1e-9
        if budget < 1e-6 or not open_.any(): break
        give = np.minimum(left, budget * np.where(open_, w, 0) / w[open_].sum())
        out += give; left -= give; budget -= give.sum()
    return out

photos, age = df.PhotoAmt.values, df.Age.values
def run(n=2000):
    r = np.random.default_rng(SEED); rows = []
    for _ in range(n):
        i = r.choice(len(y), 40, replace=False); need = np.full(40, 60.0); budget = 600.0; k = 10
        def top(v): 
            o = np.argsort(-(v + r.random(40) * 1e-6))[:k]; return y[i][o].mean()
        rows.append({"Even split": y[i].mean(), "Most photos first": top(photos[i].astype(float)), "Youngest first": top(-age[i].astype(float)),
                     "Overlooked rule": (split(s[i], need, budget) * y[i]).sum() / budget,
                     "Top 10 by score": top(s[i]), "Perfect hindsight": min(1, y[i].sum() / k)})
    return pd.DataFrame(rows)
sim = run()
alloc = pd.DataFrame({"share_to_long_waiters": sim.mean().round(3), "p5": sim.quantile(.05).round(3), "p95": sim.quantile(.95).round(3)})
alloc["vs_even"] = (alloc.share_to_long_waiters / alloc.share_to_long_waiters["Even split"]).round(2)
alloc
''')
md('''
## Export
The whole model is one small JSON file. The test cases let the website check that its JavaScript gives the same answers as this notebook.
''')
code('''
bins = {}
for c, w, a in zip(X.columns, W, agree):
    f, v = c.split("=", 1); bins.setdefault(f, {})[v] = [round(float(w), 3), int(a >= .95)]
def score(b): 
    z = round(intercept, 4) + sum(bins[f][v][0] for f, v in b.items()); return 1 / (1 + np.exp(-z))
tests = [{"b": B.iloc[i].to_dict(), "p": round(float(score(B.iloc[i])), 4)} for i in rng.choice(len(B), 4, replace=False)]
out = {"intercept": round(intercept, 4), "base": round(float(y.mean()), 4), "n": len(y), "rescuers": int(len(uniq)),
       "bins": bins, "cuts": [round(float(v), 3) for v in np.quantile(s, [.5, .8])],
       "metrics": res.drop(columns="ECE").values.tolist(), "ece": round(ece(s), 3), "gap": gap,
       "alloc": alloc.share_to_long_waiters.to_dict(), "overlap": round(float(overlap), 3), "errors": err.values.tolist(), "tests": tests}
txt = json.dumps(out, separators=(",", ":"), default=float)
open("overlooked_model.json", "w").write(txt)
print("model file:", len(txt), "bytes")
print("MODEL_JSON_BEGIN"); print(txt); print("MODEL_JSON_END")
''')
md('''
## Limits
- The target is an old record of one website. Adoption habits may have changed.
- A long wait is a sign of need, not a measure of it. Shelters can override the order in the app.
- Serious-health profiles are rare, so predictions for them are less certain.
- The replay shows where money would go, not how much would be given.
''')
nb=nbf.v4.new_notebook()
nb.cells=[(nbf.v4.new_markdown_cell if k=='md' else nbf.v4.new_code_cell)(s) for k,s in C]
nb.metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}}
nbf.write(nb,'overlooked-training.ipynb')
open('train.py','w').write('\n\n'.join(s for k,s in C if k=='code'))
