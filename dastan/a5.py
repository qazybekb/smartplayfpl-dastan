"""Dastan's model: four gradient-boosted models, averaged.

    xPts = (TWR + STACKR + HURR + A4R) / 4, per fixture, summed over a player's fixtures

  TWR     LightGBM, Tweedie loss (power 1.3), FPL points predicted directly
  STACKR  the same, plus two out-of-fold inputs: the chance of playing and of playing 60
  HURR    the chance of playing x LightGBM Tweedie trained only on players who played
  A4R     the XGBoost recipe of release 1.2.0 (60-minute gate, four scoring bands, direct
          blend), one per position, from dastan/model.py

Every member is the mean of three seeds (42, 7, 2026), and every model is trained twice:
early stopping on held-out rows finds the tree count, then it is refit on the training and
held-out rows together with that count scaled up. A4R keeps the bucket calibration and the
direct-blend weight of its early-stopped models.

This module trains and predicts. It is the code the released weights in models/a5 were
trained with (identical, apart from where it imports from). Scoring the released weights
the way production does is dastan/serving.py; dastan/predictor.py wraps it.

Inputs: the 392 base features, 11 ownership and price features (`add_features`), and 4
position flags for the LightGBM members. models/a5/config.json fixes the lists and their
order; order matters.
"""
import json, time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from . import data
from .model import (BUCKET_EDGES, MIN_ES, POSITIONS, _pad, apply_bucket_calibration, compose,  # noqa: F401
                    fit_blend_weight, fit_bucket_calibration, params, predict_multibucket)

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "a5"
CFG = json.loads((MODEL_DIR / "config.json").read_text())
SEEDS, KEY = tuple(CFG["seeds"]), ["season", "gameweek", "fpl_code", "fixture"]
A4_FEATURES, I1 = CFG["a4_features"], CFG["i1_features"]
POS_FLAGS = ["pos_" + p for p in POSITIONS]
LGB_FEATURES = A4_FEATURES + POS_FLAGS + I1           # column order matters: 392 + 4 + 11 = 407
A4R_FEATURES = A4_FEATURES + I1                       # 403
P0, TW = CFG["lightgbm_base"], CFG["tweedie"]
WEIGHTS = CFG["weights"]
EARLY_STOP_ROUNDS, GROW = CFG["early_stopping_rounds"], CFG["refit_growth"]
SEASONS = CFG["seasons"]


# ------------------------------------------------------------------ data and features
def load(data_dir=None):
    """The public frame with A5's features added. Same rows, order and values as the
    frame the released weights were trained on (verified bit for bit)."""
    frame = data.load() if data_dir is None else data.load(data_dir=data_dir)
    return add_features(frame)


def add_features(d):
    """Position flags plus the 11 i1_* features. All inputs are known before the gameweek deadline."""
    n = len(d)
    side = (d.groupby(["season", "fixture", "is_home_num"]).us_opponent
            .agg(lambda s: s.mode().iat[0] if len(s.mode()) else None).rename("team").reset_index()
            .assign(is_home_num=lambda x: 1 - x.is_home_num))
    d = d.merge(side, on=["season", "fixture", "is_home_num"], how="left")
    one = d.drop_duplicates(["season", "gameweek", "fpl_code"])
    # managers = sum of selected / 15 players; running maximum because blank gameweeks list fewer players
    mgr = (one.groupby(["season", "gameweek"]).selected.sum() / 15).rename("mgr").groupby(level=0).cummax()
    d = d.merge(mgr.reset_index(), on=["season", "gameweek"], how="left")
    x = pd.DataFrame(index=d.index)
    x["i1_own"] = d.selected / d.mgr
    x["i1_logown"] = np.log(x.i1_own.clip(lower=1e-5))
    x["i1_tb"] = d.transfers_balance / d.mgr
    x["i1_tb_rel"] = d.transfers_balance / (d.selected + d.mgr * .002)
    gp = d.groupby(["season", "gameweek", "position"])
    x["i1_own_rk"], x["i1_tb_rk"], x["i1_val_rk"] = gp.selected.rank(pct=True), gp.transfers_balance.rank(pct=True), gp.value.rank(pct=True)
    x["i1_val_z"] = (d.value - gp.value.transform("mean")) / gp.value.transform("std")
    gt = d.groupby(["season", "gameweek", "fixture", "team"])
    x["i1_own_team"] = d.selected / gt.selected.transform("sum")
    x["i1_val_team_rk"] = gt.value.rank(pct=True)
    x["i1_val_chg"] = d.value - d.sort_values("gameweek").groupby(["season", "fpl_code"]).value.transform("first")
    x = x.astype("float32")[I1]
    d = pd.concat([d.reset_index(drop=True), x.reset_index(drop=True)], axis=1)
    for p in POSITIONS:
        d["pos_" + p] = d.position.eq(p).astype(float)
    assert len(d) == n
    return d


def split_season_ahead(d, season):
    """Train on earlier seasons; early-stop on the previous season's GW31-38; test the whole season."""
    prev = SEASONS[SEASONS.index(season) - 1]
    past, test = d[d.season < season], d[d.season.eq(season)]
    es = past.season.eq(prev) & past.gameweek.ge(31)
    return past[~es], past[es], test


def split_release(d, season="2026-27", es=(4, 11)):
    """Production-style split: train to the gameweek before `es`, early-stop on `es`, then refit on everything."""
    pool = d[(d.season < season) | (d.season.eq(season) & d.gameweek.le(es[1]))]
    v = pool.season.eq(season) & pool.gameweek.between(*es)
    return pool[~v], pool[v]


M = lambda d, f: d[f].astype(float).to_numpy()
pts = lambda d: d.target_points.clip(lower=0).to_numpy(float)
grow = lambda it, Xt, Xv: max(int(round(it * (1 + GROW * len(Xv) / max(len(Xt), 1)))), 40)


# ------------------------------------------------------------------ LightGBM members
def fit_lgb(kind, Xt, yt, Xv, yv, n_jobs, es=EARLY_STOP_ROUNDS, seeds=SEEDS, **kw):
    """Early-stopped model per seed, then refit on train + early-stopping rows with a scaled tree count."""
    cls = lgb.LGBMClassifier if kind == "binary" else lgb.LGBMRegressor
    p = {**P0, "n_jobs": n_jobs, "objective": kind, **kw}
    if kind == "tweedie":
        p.setdefault("tweedie_variance_power", TW["tweedie_variance_power"])
    stopped, refit = [], []
    for s in seeds:
        m = cls(**{**p, "random_state": s}).fit(Xt, yt, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(es, verbose=False)])
        stopped.append(m)
        refit.append(cls(**{**p, "random_state": s, "n_estimators": grow(m.best_iteration_, Xt, Xv)})
                     .fit(np.vstack([Xt, Xv]), np.r_[yt, yv]))
    return stopped, refit


def avg(models, X):
    f = (lambda m: m.predict_proba(X)[:, 1]) if isinstance(models[0], lgb.LGBMClassifier) else (lambda m: m.predict(X))
    return np.mean([f(m) for m in models], 0)


def playing_time(tr, va, n_jobs):
    """P(plays) and P(60+): out-of-fold by season on train, early-stopped models on va, refit models for scoring."""
    mt, mv = tr.minutes.fillna(0).to_numpy(), va.minutes.fillna(0).to_numpy()
    ss = tr.season.to_numpy()
    groups = ss if len(set(ss)) > 1 else (tr.gameweek.to_numpy() // 6).astype(str)
    Xt, Xv = M(tr, LGB_FEATURES), M(va, LGB_FEATURES)
    oof, pv, models = np.zeros((len(tr), 2)), np.zeros((len(va), 2)), []
    for j, thr in enumerate((1, 60)):
        bt, bv = (mt >= thr).astype(int), (mv >= thr).astype(int)
        for u in sorted(set(groups)):
            h = groups == u
            m = lgb.LGBMClassifier(**{**P0, "n_jobs": n_jobs, "learning_rate": .04}, objective="binary", random_state=42)
            oof[h, j] = m.fit(Xt[~h], bt[~h], eval_set=[(Xv, bv)], callbacks=[lgb.early_stopping(EARLY_STOP_ROUNDS, verbose=False)]).predict_proba(Xt[h])[:, 1]
        stopped, refit = fit_lgb("binary", Xt, bt, Xv, bv, n_jobs, learning_rate=.03)
        pv[:, j] = avg(stopped, Xv)
        models.append(refit)
    return oof, pv, models


# ------------------------------------------------------------------ A4R: the A4 XGBoost recipe, refit
def fit_a4r_position(t, v, pos, seed, n_jobs):
    Xt, Xv = M(t, A4R_FEATURES), M(v, A4R_FEATURES)
    yt, yv = t.target_points.to_numpy(float), v.target_points.to_numpy(float)
    clf, reg, ces, res = params(n_jobs, seed)
    bt, bv = np.digitize(yt, BUCKET_EDGES), np.digitize(yv, BUCKET_EDGES)
    st, vs = t.minutes.fillna(0).ge(60).to_numpy(), v.minutes.fillna(0).ge(60).to_numpy()

    def C(Xa, ya, ev, **k):
        m = xgb.XGBClassifier(**clf, early_stopping_rounds=ces, **k); m.fit(Xa, ya, eval_set=[ev], verbose=False); return m

    def G(Xa, ya, ev, **k):
        m = xgb.XGBRegressor(**reg, early_stopping_rounds=res, eval_metric="rmse", **k); m.fit(Xa, ya, eval_set=[ev], verbose=False); return m

    def RF(m, kind, Xa, ya, na, nv, **k):
        b = {**(clf if kind == "c" else reg)}
        b["n_estimators"] = max(int(round((m.best_iteration + 1) * (1 + nv / max(na, 1) / 2))), 20)
        r = (xgb.XGBClassifier if kind == "c" else xgb.XGBRegressor)(**b, **k); r.fit(Xa, ya, verbose=False); return r

    XA, yA, sA, bA = np.vstack([Xt, Xv]), np.r_[yt, yv], np.r_[st, vs], np.r_[bt, bv]
    p60 = C(Xt, st.astype(int), (Xv, vs.astype(int)), eval_metric="logloss")
    n60 = G(Xt[~st], yt[~st], (Xv[~vs], yv[~vs]) if (~vs).sum() >= MIN_ES else (Xv, yv))
    bk = C(Xt[st], bt[st], (Xv[vs], bv[vs]) if vs.sum() >= MIN_ES else (Xv, bv), num_class=4, objective="multi:softprob", eval_metric="mlogloss")
    cal = fit_bucket_calibration(_pad(bk.predict_proba(Xv[vs]), bk.classes_), bv[vs], pos) if vs.sum() >= MIN_ES else None
    br, br2 = [], []
    for k in range(4):
        ik = st & (bt == k)
        fx, fy = (Xt[ik], yt[ik]) if ik.sum() > 10 else (Xt[st], yt[st])
        vk = vs & (bv == k)
        m = G(fx, fy, (Xv[vk], yv[vk]) if vk.sum() >= MIN_ES else (Xv[vs], yv[vs])); br.append(m)
        iA = sA & (bA == k); iA = iA if iA.sum() > 10 else sA
        br2.append(RF(m, "r", XA[iA], yA[iA], len(fx), iA.sum() - len(fx)))
    dr = G(Xt, yt, (Xv, yv), objective="reg:squarederror")
    es_models = dict(p60=p60, non60=n60, bucket=bk, bucketreg=br, direct=dr)
    w = round(float(fit_blend_weight(predict_multibucket(es_models, cal, Xv), np.clip(dr.predict(Xv), 0, None), v, yv)), 3)
    nt, nv = len(Xt), len(Xv)
    models = dict(p60=RF(p60, "c", XA, sA.astype(int), nt, nv), non60=RF(n60, "r", XA[~sA], yA[~sA], (~st).sum(), (~vs).sum()),
                  bucket=RF(bk, "c", XA[sA], bA[sA], st.sum(), vs.sum(), num_class=4, objective="multi:softprob"),
                  bucketreg=br2, direct=RF(dr, "r", XA, yA, nt, nv, objective="reg:squarederror"))
    return dict(models=models, cal=cal, w=w)


def a4r_predict(fit, X):
    m = fit["models"]
    return np.clip((1 - fit["w"]) * predict_multibucket(m, fit["cal"], X) + fit["w"] * np.clip(m["direct"].predict(X), 0, None), 0, None)


# ------------------------------------------------------------------ the whole model
def train(tr, va, n_jobs, log=print):
    t0, Xt, Xv, yt, yv = time.time(), M(tr, LGB_FEATURES), M(va, LGB_FEATURES), pts(tr), pts(va)
    out = {"TWR": fit_lgb("tweedie", Xt, yt, Xv, yv, n_jobs)[1]}; log(f"TWR {time.time()-t0:.0f}s")
    oof, pv, out["PLAY"] = playing_time(tr, va, n_jobs); log(f"PLAY {time.time()-t0:.0f}s")
    out["STACKR"] = fit_lgb("tweedie", np.c_[Xt, oof], yt, np.c_[Xv, pv], yv, n_jobs)[1]; log(f"STACKR {time.time()-t0:.0f}s")
    a, v = tr.minutes.fillna(0).gt(0).to_numpy(), va.minutes.fillna(0).gt(0).to_numpy()
    out["HURR"] = fit_lgb("tweedie", Xt[a], yt[a], Xv[v], yv[v], n_jobs)[1]; log(f"HURR {time.time()-t0:.0f}s")
    out["A4R"] = {s: {p: fit_a4r_position(tr[tr.position.eq(p)], va[va.position.eq(p)], p, s, n_jobs) for p in POSITIONS} for s in SEEDS}
    log(f"A4R {time.time()-t0:.0f}s")
    return out


def predict(model, d):
    """Per-fixture xPts of every member and of A5. Sum over fixtures for a player's gameweek."""
    X = M(d, LGB_FEATURES)
    pe = np.column_stack([avg(m, X) for m in model["PLAY"]])
    r = {"TWR": avg(model["TWR"], X), "STACKR": avg(model["STACKR"], np.c_[X, pe]), "HURR": pe[:, 0] * avg(model["HURR"], X)}
    a = np.zeros(len(d))
    for s in SEEDS:
        for p in POSITIONS:
            z = d.position.eq(p).to_numpy()
            if z.any():
                a[z] += a4r_predict(model["A4R"][s][p], M(d[z], A4R_FEATURES)) / len(SEEDS)
    r["A4R"] = a
    r = {k: np.clip(v, 0, None) for k, v in r.items()}
    r["A5"] = sum(WEIGHTS[k] * r[k] for k in WEIGHTS)
    r["p_play"], r["p_60"] = pe[:, 0], pe[:, 1]
    return pd.DataFrame(r, index=d.index)


# ------------------------------------------------------------------ save and load
def save(model, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for k in ("TWR", "STACKR", "HURR"):
        for s, m in zip(SEEDS, model[k]):
            m.booster_.save_model(out / f"{k}_{s}.txt")
    for j, ms in enumerate(model["PLAY"]):
        for s, m in zip(SEEDS, ms):
            m.booster_.save_model(out / f"PLAY{(1, 60)[j]}_{s}.txt")
    meta = {}
    for s in SEEDS:
        for p in POSITIONS:
            f = model["A4R"][s][p]; meta[f"{p}_{s}"] = dict(cal=f["cal"], w=f["w"], classes=[int(c) for c in f["models"]["bucket"].classes_])
            for n, m in f["models"].items():
                for i, mm in enumerate(m if n == "bucketreg" else [m]):
                    mm.save_model(out / f"A4R_{p}_{s}_{n}{i if n == 'bucketreg' else ''}.json")
    (out / "a4r_meta.json").write_text(json.dumps(meta, indent=1))


class _Booster:
    """LightGBM booster with the sklearn-style calls used above."""
    def __init__(self, path, binary): self.b, self.binary = lgb.Booster(model_file=str(path)), binary
    def predict(self, X): return self.b.predict(X)
    def predict_proba(self, X): q = self.b.predict(X); return np.column_stack([1 - q, q])


def load_model(art):
    art = Path(art); meta = json.loads((art / "a4r_meta.json").read_text())
    out = {k: [_Booster(art / f"{k}_{s}.txt", False) for s in SEEDS] for k in ("TWR", "STACKR", "HURR")}
    out["PLAY"] = [[_Booster(art / f"PLAY{t}_{s}.txt", True) for s in SEEDS] for t in (1, 60)]
    out["A4R"] = {}
    for s in SEEDS:
        out["A4R"][s] = {}
        for p in POSITIONS:
            def get(n, cls):
                m = cls(); m.load_model(art / f"A4R_{p}_{s}_{n}.json"); return m
            mm = meta[f"{p}_{s}"]
            models = dict(p60=get("p60", xgb.XGBClassifier), non60=get("non60", xgb.XGBRegressor), bucket=get("bucket", xgb.XGBClassifier),
                          bucketreg=[get(f"bucketreg{i}", xgb.XGBRegressor) for i in range(4)], direct=get("direct", xgb.XGBRegressor))
            out["A4R"][s][p] = dict(models=models, cal=mm["cal"], w=mm["w"])
    return out


_avg_sklearn = avg
def avg(models, X):  # noqa: F811  (also accepts loaded boosters)
    if isinstance(models[0], _Booster):
        return np.mean([(m.predict_proba(X)[:, 1] if m.binary else m.predict(X)) for m in models], 0)
    return _avg_sklearn(models, X)
