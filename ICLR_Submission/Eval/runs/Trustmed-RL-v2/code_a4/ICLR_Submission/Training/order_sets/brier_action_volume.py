"""Secondary held-out comparison at the frozen BCE arm's realized order count."""
import numpy as np
import torch

from brier_action_supervised import OUT, VALIDATION, ToolReadout, probabilities
from experiment import write_json
from report_context_gru import paired_f1
from rlcd_data import encode_rows, parent_path, read_rows
from rlcd_model import EvidenceEncoder, affine


def run():
    encoder = EvidenceEncoder(torch.load(parent_path(), map_location="cpu", weights_only=True))
    result = {}
    for split in VALIDATION:
        rows = [r for r in read_rows(split) if r["complete"]]
        data = encode_rows(rows, encoder)
        y = data["y"].numpy()
        decisions = {}
        for arm in ("bce", "bce_brier"):
            ck = torch.load(OUT / f"seed41_{arm}.pt", map_location="cpu", weights_only=True)
            model = ToolReadout(ck["num_tools"]).eval()
            model.load_state_dict(ck["weights"])
            raw = probabilities(model, data["common"], "cpu")
            p = affine(raw, **ck["affine"]).numpy()
            if arm == "bce":
                pred = p >= ck["threshold"]
                n = int(pred.sum())
            else:
                # Fixed number of actions declared by BCE. Labels are used only below for scoring.
                order = np.argsort(-p.ravel(), kind="stable")[:n]
                pred = np.zeros(p.size, dtype=bool)
                pred[order] = True
                pred = pred.reshape(p.shape)
            decisions[arm] = pred
        assert decisions["bce"].sum() == decisions["bce_brier"].sum()
        cases = np.array([r["pmcid"] for r in rows])
        f1 = {arm: 2 * int((pred & y).sum()) / int(n + y.sum()) for arm, pred in decisions.items()}
        result[split] = {"matched_orders": n, "f1": f1, "difference": f1["bce_brier"] - f1["bce"],
                         "paired_95": paired_f1(y, decisions["bce_brier"], decisions["bce"], cases)}
        print(split, result[split], flush=True)
    write_json(OUT / "matched_volume.json", result)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
