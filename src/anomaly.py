"""Zero-day detectors, trained ONLY on benign traffic.

AutoEncoderDetector (used by the system): learns to reconstruct normal flows. Anything it
reconstructs badly does not look like normal traffic, so it is flagged even if no attack like it
was ever seen in training. Per-feature reconstruction error also tells us *which* features
looked abnormal, which becomes the explanation.

IsolationForestDetector (baseline for comparison): isolates points with random splits; points
that are isolated quickly are unusual. No per-feature explanation.

Both set their alarm threshold from benign flows held out of training, so the false-alarm rate
is chosen, not guessed: the q-th percentile of normal scores gives about (1 - q) false alarms.
"""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

DEFAULT_Q = 0.99


def signed_log(X):
    X = np.asarray(X, dtype=float)
    return np.sign(X) * np.log1p(np.abs(X))


class _ThresholdMixin:
    def _set_threshold(self, val_scores):
        self.val_scores = np.sort(np.asarray(val_scores, dtype="float32"))
        self.threshold = self.threshold_at(self.quantile)

    def threshold_at(self, q):
        """Alarm threshold giving about (1 - q) false alarms on normal traffic."""
        return float(np.quantile(self.val_scores, q))


class AutoEncoderDetector(_ThresholdMixin):
    """agg='mean' averages the error over all features; agg='top3' averages only the 3 worst.
    With many features, 'mean' lets a few very abnormal ones be averaged away by the rest."""

    def __init__(self, quantile=DEFAULT_Q, random_state=42, agg="mean"):
        self.quantile = quantile
        self.random_state = random_state
        self.agg = agg

    def _prep(self, X):
        return np.clip(self.scaler.transform(signed_log(X)), -10, 10)

    def fit(self, X_benign):
        Xtr, Xval = train_test_split(np.asarray(X_benign, float), test_size=0.15,
                                     random_state=self.random_state)
        return self.fit_split(Xtr, Xval)

    def fit_split(self, Xtr, Xval):
        self.scaler = StandardScaler().fit(signed_log(Xtr))
        n = Xtr.shape[1]
        wide, narrow = max(16, n // 2), max(6, n // 6)
        self.model = MLPRegressor(hidden_layer_sizes=(wide, narrow, wide), activation="relu",
                                  max_iter=150, early_stopping=True,
                                  random_state=self.random_state)
        Z = self._prep(Xtr)
        self.model.fit(Z, Z)
        self._set_threshold(self.score(Xval))
        return self

    def feature_errors(self, X):
        Z = self._prep(X)
        return (Z - self.model.predict(Z)) ** 2

    def score(self, X):
        fe = self.feature_errors(X)
        if getattr(self, "agg", "mean") == "top3":
            return np.sort(fe, axis=1)[:, -3:].mean(axis=1)
        return fe.mean(axis=1)


class MultiViewAnomaly(_ThresholdMixin):
    """Three detectors, all trained on normal traffic only, looking at a flow from three angles:

      flow view      - autoencoder on what this one connection looks like (per-flow features)
      behaviour view - autoencoder on the connection + what its source did that minute, scored
                       by its 3 worst features so a few very abnormal ones aren't averaged away
      rate view      - Isolation Forest on the per-minute counts alone (connections, ports, hosts)

    Attacks show in different views: a slow DoS has an odd connection shape; a flood is extreme
    in the behaviour view; a port scan is ordinary per connection but touches ~1,000 ports a
    minute. On real CIC-IDS2017 data no single view caught all of these (see README).

    Combining the views: each view's raw score is turned into an empirical p-value, the share of
    held-out normal flows that scored at least as high. Raw scores live on different scales
    (Isolation Forest scores are squeezed into a narrow band, so an extreme port scan scores only
    slightly above normal); p-values put every view on the same scale. The flow's score is its
    smallest p-value across views, so it is anomalous if ANY view finds it rare enough, and every
    alert can be traced to the one view that raised it. (Fisher's method, which adds up evidence
    across views, is available as combine="fisher"; on CIC-IDS2017 it caught more slow DoS but was
    less stable on port scans across random seeds; see README.)

    The alarm level is calibrated, not assumed: held-out normal traffic is split in two; half gives
    the p-values, and on the other half the threshold is set so exactly (1 - q) of normal flows
    are flagged, e.g. 1%. (A Bonferroni cut of (1 - q) / n_views is simpler but conservative: it
    flagged only 0.76% of normal traffic and missed attacks sitting just above its cut.)
    """

    def __init__(self, quantile=DEFAULT_Q, random_state=42, combine="min", tail=False):
        self.quantile = quantile
        self.random_state = random_state
        self.combine = combine
        self.tail = tail

    def fit(self, benign_df, flow_feats, all_feats):
        # held-out normal traffic: one half for the p-values, the other half to set the threshold
        tr, val = train_test_split(benign_df, test_size=0.3, random_state=self.random_state)
        val, calib = train_test_split(val, test_size=0.5, random_state=self.random_state)
        rs = self.random_state
        window = [f for f in all_feats if f not in flow_feats]
        specs = {"flow": (list(flow_feats), AutoEncoderDetector(random_state=rs))}
        if window:
            specs["behaviour"] = (list(all_feats), AutoEncoderDetector(random_state=rs, agg="top3"))
            specs["rate"] = (window, IsolationForestDetector(random_state=rs))
        self.views, self.models, self.null = {}, {}, {}
        for name, (cols, model) in specs.items():
            model.fit_split(tr[cols].values, val[cols].values)
            self.views[name], self.models[name] = cols, model
            self.null[name] = np.sort(model.score(val[cols].values))   # normal-traffic scores
        self._set_threshold(self.score(calib))   # threshold_at(q) = q-quantile on unseen normal flows
        return self

    def p_values(self, df):
        """{view: share of normal flows scoring at least this high}; small = abnormal.

        tail=True (live mode, small baselines): with only a few hundred normal flows, the
        smallest possible p-value is 1/(n+1), so a port scan far beyond anything normal would
        tie with the most unusual normal flow. Beyond the largest normal score the p-value then
        keeps shrinking exponentially, at the rate set by the top 10% of normal scores."""
        out = {}
        for n, cols in self.views.items():
            null = self.null[n]
            s = self.models[n].score(df[cols].values)
            above = len(null) - np.searchsorted(null, s, side="left")
            p = (above + 1) / (len(null) + 1)
            if getattr(self, "tail", False):
                top = null[-1]
                scale = max(top - null[int(0.9 * (len(null) - 1))], 1e-9)
                beyond = s > top
                p = np.where(beyond, np.exp(-np.minimum((s - top) / scale, 700)) / (len(null) + 1), p)
            out[n] = p
        return out

    def view_scores(self, df):
        """{view: 0.01 / p-value}; > 1 = abnormal for that view on its own at the 99% level."""
        return {n: (1 - DEFAULT_Q) / p for n, p in self.p_values(df).items()}

    def score(self, df):
        """Combined evidence across views (higher = more anomalous).
        fisher: -2 * sum(log p), Fisher's method: adds up evidence from all views.
        min:    1 / smallest p, i.e. judged by the single most alarmed view."""
        P = np.vstack(list(self.p_values(df).values()))
        if getattr(self, "combine", "min") == "fisher":
            return -2.0 * np.log(P).sum(axis=0)
        return 1.0 / P.min(axis=0)

    def explain_errors(self, row_df, features):
        """Per-feature error share from the view that found this flow most abnormal."""
        vs = self.view_scores(row_df)
        view = max(vs, key=lambda n: vs[n][0])
        cols = self.views[view]
        fe = self.models[view].feature_errors(row_df[cols].values)[0]
        share = dict(zip(cols, fe / max(fe.sum(), 1e-12)))
        return np.array([share.get(f, 0.0) for f in features]), view


class IsolationForestDetector(_ThresholdMixin):
    def __init__(self, quantile=DEFAULT_Q, random_state=42):
        self.quantile = quantile
        self.random_state = random_state

    def fit(self, X_benign):
        Xtr, Xval = train_test_split(np.asarray(X_benign, float), test_size=0.15,
                                     random_state=self.random_state)
        return self.fit_split(Xtr, Xval)

    def fit_split(self, Xtr, Xval):
        Z = signed_log(Xtr)
        self.model = IsolationForest(n_estimators=200, random_state=self.random_state,
                                     n_jobs=-1).fit(Z)
        self.median = np.median(Z, axis=0)
        self._set_threshold(self.score(Xval))
        return self

    def score(self, X):
        return -self.model.score_samples(signed_log(X))   # higher = more anomalous

    def feature_errors(self, X):
        """For explanations: how far above normal (log scale) each feature is."""
        return np.maximum(signed_log(X) - self.median, 0) ** 2
