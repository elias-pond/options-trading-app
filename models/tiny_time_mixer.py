"""Research-only Tiny Time Mixer forecast using an installed local checkpoint."""
from datetime import date
from pathlib import Path
import math

from models.challengers import equal_weight_blend
from models.log_har import _validate


def available_variances(observations, origin, length):
    if not isinstance(origin, date) or type(length) is not int or length < 1:
        raise ValueError("A valid observation date and positive context length are required.")
    known = [row.variance for row in _validate(observations)
             if row.day <= origin and row.available <= origin]
    if len(known) < length:
        raise ValueError("Insufficient point-in-time variance history for this checkpoint.")
    return tuple(known[-length:])


class TinyTimeMixerVariance:
    def __init__(self, checkpoint):
        location = Path(checkpoint)
        if not location.is_dir():
            raise ValueError("A local Tiny Time Mixer checkpoint directory is required.")
        from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction

        self.model = TinyTimeMixerForPrediction.from_pretrained(
            location, local_files_only=True, use_safetensors=True,
        ).eval()
        if getattr(self.model.config, "resolution_prefix_tuning", False):
            raise ValueError("Use a checkpoint without a frequency prefix requirement.")

    def predict(self, observations, origin, horizon):
        import torch

        if type(horizon) is not int or not 1 <= horizon <= self.model.config.prediction_length:
            raise ValueError("Forecast horizon exceeds this checkpoint's output length.")
        history = available_variances(observations, origin, self.model.config.context_length)
        levels = torch.tensor(history, dtype=torch.float32).reshape(1, -1, 1)
        with torch.inference_mode():
            prediction = self.model(past_values=levels, return_loss=False).prediction_outputs
        output = prediction[0, :horizon, 0].tolist()
        if not all(math.isfinite(value) for value in output):
            raise ValueError("Tiny Time Mixer predicted a nonfinite variance.")
        return math.fsum(max(value, 1e-12) for value in output) / horizon

    def blend(self, log_har, observations, origin):
        rows = tuple(observations)
        return equal_weight_blend(log_har.predict(rows, origin), self.predict(rows, origin, log_har.horizon))
