"""Optional local FinBERT warning for previously published text."""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class PublishedText:
    text: str
    source: str
    available_at: datetime


def available_text(items, asof):
    if asof.utcoffset() is None:
        raise ValueError("The evaluation time must include a UTC offset.")
    return tuple(item for item in items if item.source and item.text
                 and item.available_at is not None and item.available_at.utcoffset() is not None
                 and item.available_at <= asof)


class FinBERTWarnings:
    """Use local safetensors weights. The caller supplies each source and publication time."""

    def __init__(self, checkpoint):
        path = Path(checkpoint)
        if not path.is_dir():
            raise ValueError("A local FinBERT model directory is required.")
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        ).eval()

    def warnings(self, items, asof):
        import torch

        warnings = []
        for item in available_text(items, asof):
            prompt = self.tokenizer(item.text, truncation=True, max_length=384, return_tensors="pt")
            with torch.inference_mode():
                probabilities = self.model(**prompt).logits[0].softmax(dim=-1)
            index = int(probabilities.argmax())
            label = self.model.config.id2label[index].lower()
            if label == "negative" and float(probabilities[index]) >= 0.8:
                warnings.append(f"Negative text sentiment ({item.source}, {item.available_at.isoformat()}).")
        return tuple(warnings)
