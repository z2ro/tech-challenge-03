from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"condition_label", "medical_abstract"}


def load_medical_abstracts(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        frame = pd.read_csv(path)
        missing = REQUIRED_COLUMNS - set(frame.columns)
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        frames.append(frame[list(REQUIRED_COLUMNS)])
    data = pd.concat(frames, ignore_index=True)
    if len(data) < 2_000:
        raise ValueError(f"At least 2,000 samples required; found {len(data)}")
    return data
