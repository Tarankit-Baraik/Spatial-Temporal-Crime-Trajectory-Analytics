"""Chronological windows. Training always ends the day before validation starts."""
from dataclasses import dataclass

import pandas as pd

from src.config import CFG


@dataclass(frozen=True)
class Window:
    name: str
    val_start: pd.Timestamp
    val_end: pd.Timestamp

    @property
    def train_end(self) -> pd.Timestamp:
        return self.val_start - pd.Timedelta(days=1)

    def split(self, x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        train, val = x[x["date"] <= self.train_end], x[x["date"].between(self.val_start, self.val_end)]
        if train.empty or val.empty:
            raise ValueError(f"Window {self.name}: {len(train)} training rows, {len(val)} validation rows.")
        if train["date"].max() >= val["date"].min():
            raise ValueError(f"Window {self.name}: training and validation dates overlap.")
        return train, val


def _window(w: dict) -> Window:
    return Window(w["name"], pd.Timestamp(w["val_start"]), pd.Timestamp(w["val_end"]))


def folds() -> list[Window]:
    return [_window(w) for w in CFG["splits"]["folds"]]


def test_window() -> Window:
    return _window(CFG["splits"]["test"])


test_window.__test__ = False    # the name starts with test_, but pytest must not collect it
