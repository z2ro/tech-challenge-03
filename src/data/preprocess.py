import re

import pandas as pd

# Academic proxy only: source disease categories do not encode clinical urgency.
URGENCY_MAPPING = {
    1: "urgente",  # neoplasms
    2: "atencao",  # digestive system diseases
    3: "atencao",  # nervous system diseases
    4: "urgente",  # cardiovascular diseases
    5: "normal",  # general pathological conditions
}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    result = data.dropna(subset=["medical_abstract", "condition_label"]).copy()
    result["text"] = result["medical_abstract"].map(normalize_text)
    result["target"] = result["condition_label"].astype(int).map(URGENCY_MAPPING)
    result = result[(result["text"].str.len() > 0) & result["target"].notna()]
    if result.empty:
        raise ValueError("No valid samples after preprocessing")
    return result[["text", "target"]].drop_duplicates().reset_index(drop=True)
