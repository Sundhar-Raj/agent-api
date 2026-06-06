import json

def flatten(d: dict, prefix="") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten(v, key))
        elif isinstance(v, list):
            out[key] = tuple(sorted(str(x) for x in v))
        else:
            out[key] = v
    return out

def field_accuracy(ground_truth: dict, predicted: dict) -> dict:
    gt   = flatten(ground_truth)
    pred = flatten(predicted)
    correct = 0
    for k, gv in gt.items():
        pv = pred.get(k)
        match = (str(gv).lower().strip() == str(pv).lower().strip()
                 if (gv is not None and pv is not None) else gv == pv)
        if match:
            correct += 1
    score = round(correct / len(gt), 4) if gt else 0.0
    return {"score": score, "correct": correct, "total": len(gt)}

def exact_match(ground_truth: dict, predicted: dict) -> int:
    return int(flatten(ground_truth) == flatten(predicted))
