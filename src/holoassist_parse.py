"""Parse HoloAssist (Wang et al. 2023) annotations into fine-grained actions and conversation events.
Source: data/external/holoassist/data-annotation-trainval-v1_1.json (CDLAv2)."""
import ast, json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from config import DATA

SRC = DATA / "external" / "holoassist" / "data-annotation-trainval-v1_1.json"


def _events(x):
    ev = x["events"]
    return ast.literal_eval(ev) if isinstance(ev, str) else ev


def load():
    raw = json.loads(SRC.read_text(encoding="utf-8"))
    acts, conv = [], []
    for s in raw:
        vid, task = s["video_name"], s["taskType"]
        for e in _events(s):
            a = e.get("attributes", {}) or {}
            if e.get("label") == "Fine grained action":
                acts.append(dict(video=vid, task=task, start=e["start"], end=e.get("end", e["start"]),
                                 correctness=a.get("Action Correctness"), corrected_by=a.get("Incorrect Action Corrected by"),
                                 verb=a.get("Verb"), noun=a.get("Noun"), why=a.get("Incorrect Action Explanation")))
            elif e.get("label") in ("Conversation", "Narration") and "Conversation Purpose" in a:
                conv.append(dict(video=vid, task=task, start=e["start"], end=e.get("end", e["start"]),
                                 purpose=a.get("Conversation Purpose"), text=a.get("Transcription")))
    return pd.DataFrame(acts), pd.DataFrame(conv)


if __name__ == "__main__":
    a, c = load()
    print(a.shape, c.shape)
    print(a.correctness.value_counts(dropna=False))
    print(a.corrected_by.value_counts(dropna=False).head(8))
    print(c.purpose.value_counts().head(15))
    a.to_parquet(DATA / "processed" / "holo_actions.parquet"); c.to_parquet(DATA / "processed" / "holo_conv.parquet")
