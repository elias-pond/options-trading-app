"""Optional CPU-friendly supervised challengers and forecast blending.

The caller supplies vintage-correct numeric features. Labels must be complete at
label_available; fit excludes later labels. Optional dependencies are imported
only when used. These prototypes do not establish model performance.
"""
from dataclasses import dataclass
from datetime import date
import math


@dataclass(frozen=True)
class TrainingRow:
    origin: date
    feature_available: date
    label_available: date
    features: tuple
    target: float


def training_matrix(rows, cutoff):
    if not isinstance(cutoff, date):
        raise ValueError("cutoff must be a date")
    x, y = [], []
    width = None
    for row in rows:
        if not all(isinstance(t, date) for t in (row.origin, row.feature_available, row.label_available)):
            raise ValueError("dates required")
        if row.feature_available > row.origin or row.label_available <= row.origin:
            raise ValueError("features must be available by origin; label must mature later")
        if not row.features or not all(math.isfinite(v) for v in row.features) or not math.isfinite(row.target):
            raise ValueError("finite numeric features and target required")
        if width is None:
            width = len(row.features)
        if len(row.features) != width:
            raise ValueError("inconsistent feature width")
        if row.origin <= cutoff and row.label_available <= cutoff:
            x.append(list(row.features))
            y.append(row.target)
    if not x:
        raise ValueError("no matured training rows")
    return x, y


def pinball_loss(actual, prediction, quantile):
    if not 0 < quantile < 1 or not math.isfinite(actual) or not math.isfinite(prediction):
        raise ValueError("invalid quantile or value")
    error = actual - prediction
    return max(quantile * error, (quantile - 1) * error)


def equal_weight_blend(first, second):
    if not all(math.isfinite(v) and v > 0 for v in (first, second)):
        raise ValueError("variance forecasts must be finite and positive")
    return (first + second) / 2


class GradientBoostedQuantile:
    def __init__(self, quantile=.5, seed=0, **kwargs):
        if not 0 < quantile < 1:
            raise ValueError("quantile must lie between zero and one")
        from sklearn.ensemble import GradientBoostingRegressor
        self.model = GradientBoostingRegressor(loss="quantile", alpha=quantile, random_state=seed, **kwargs)
        self.cutoff = None

    def fit(self, rows, cutoff):
        x, y = training_matrix(rows, cutoff)
        self.model.fit(x, y)
        self.cutoff = cutoff
        return self

    def predict(self, features, origin):
        if self.cutoff is None or origin < self.cutoff:
            raise ValueError("model unavailable at origin")
        return float(self.model.predict([features])[0])


class NeuralQuantile:
    def __init__(self, quantile=.5, hidden=16, epochs=100, seed=0, device="cpu"):
        if not 0 < quantile < 1 or hidden < 1 or epochs < 1:
            raise ValueError("invalid model settings")
        self.quantile, self.hidden, self.epochs, self.seed, self.device = quantile, hidden, epochs, seed, device
        self.model = self.cutoff = self.mean = self.scale = None

    def fit(self, rows, cutoff):
        import torch
        x, y = training_matrix(rows, cutoff)
        torch.manual_seed(self.seed)
        xx = torch.tensor(x, dtype=torch.float32, device=self.device)
        yy = torch.tensor(y, dtype=torch.float32, device=self.device).reshape(-1, 1)
        self.mean = xx.mean(dim=0)
        self.scale = xx.std(dim=0, unbiased=False).clamp_min(1e-6)
        xx = (xx - self.mean) / self.scale
        self.model = torch.nn.Sequential(torch.nn.Linear(xx.shape[1], self.hidden), torch.nn.ReLU(),
                                         torch.nn.Linear(self.hidden, 1)).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=.01)
        for _ in range(self.epochs):
            optimizer.zero_grad()
            error = yy - self.model(xx)
            loss = torch.maximum(self.quantile * error, (self.quantile - 1) * error).mean()
            loss.backward()
            optimizer.step()
        self.cutoff = cutoff
        return self

    def predict(self, features, origin):
        import torch
        if self.cutoff is None or origin < self.cutoff:
            raise ValueError("model unavailable at origin")
        with torch.no_grad():
            x = torch.tensor([features], dtype=torch.float32, device=self.device)
            return float(self.model((x - self.mean) / self.scale).item())
