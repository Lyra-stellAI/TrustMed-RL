"""Intent-only language contrasts for plans, completed procedures and unresolved conditions."""
import torch

from semantic_supervision import semantic_loss, view_scores


# The MRI and CT prompts used to inspect the original failure are held out of this exercise.
NAMES = ("colonoscopy", "cystoscopy", "bone density scan", "echocardiogram", "barium swallow", "mammogram",
         "chest radiograph", "ultrasound", "coagulation profile", "thyroid panel", "complete blood count",
         "urinalysis", "cytology", "audiogram", "electrocardiogram", "electroencephalogram", "spirometry")
TEMPLATES = {
    "plan": ("Order {a} now.", "Our next investigation will be {a}.", "The workup requires {a} today.",
             "Proceed with {a} to resolve the remaining question.", "The indicated next step is {a}.",
             "The first study was inconclusive. Obtain {a} now.", "The prior {a} is out of date. Repeat {a} today."),
    "past": ("The patient already had {a}.", "I reviewed the report from the previous {a}.",
             "The {a} was performed at the referring center.", "A completed {a} is available for review.",
             "The previous {a} showed a normal result.", "Interpret the existing {a} report."),
    "conditional": ("If the findings are unclear, obtain {a}.", "Reserve {a} for persistent symptoms.",
                    "We may need {a} depending on the pending findings.", "Consider {a} only if concern persists.",
                    "The need for {a} depends on the first result."),
    "excluded": ("Defer {a} at this visit.", "There is no need for {a}.", "The {a} is unlikely to change care.",
                 "I would avoid {a} in this setting.", "We will not request {a} today.", "An additional {a} is unnecessary."),
}


def examples(menu):
    lookup = {alias.lower(): tool["action"] for tool in menu for alias in tool["aliases"]}
    rows, labels = [], []
    def append(text, items):
        rows.append({"reasoning": text, "turn": 1, "prior_orders": []})
        labels.append({lookup[name]: kind for name, kind in items})
    for i, a in enumerate(NAMES):
        for kind, templates in TEMPLATES.items():
            for text in templates:
                append(text.format(a=a), [(a, kind)])
        b = NAMES[(i+1) % len(NAMES)]
        append(f"The prior {a} is available. Order {b} now.", [(a, "past"), (b, "plan")])
        append(f"Obtain {a} now. Defer {b} pending that result.", [(a, "plan"), (b, "conditional")])
    return rows, labels


def tune(net, encoder, natural, natural_labels, encode_rows, subset, device, seed):
    net.requires_grad_(False)
    net.scope.requires_grad_(True)
    rows, decisions = examples(encoder.menu)
    fields = encode_rows(rows, encoder)
    actions = {a: j for j, a in enumerate(encoder.actions)}
    y = torch.full((len(rows), len(actions)), torch.nan)
    tasks = torch.full((*y.shape, 6), torch.nan)
    for i, row in enumerate(decisions):
        for action, kind in row.items():
            j = actions[action]
            y[i, j] = float(kind == "plan")
            tasks[i, j, :3] = torch.tensor([kind == "plan", kind != "plan", kind == "conditional"])
    opt = torch.optim.AdamW(net.scope.parameters(), lr=.012, weight_decay=.005)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(32):
        for ix in torch.randperm(len(rows), generator=rng).split(64):
            out = net(subset(fields, ix, device))
            scores, _ = view_scores(out["intent"], y[ix].to(device), .5)
            aux = {"global": torch.full_like(out["global"], torch.nan), "tools": tasks[ix].to(device)}
            cost = (scores*out["log_policy"].detach().exp()).sum(1).mean() + .4*semantic_loss(out, aux)
            # Keep ordinary chart language represented as well as the short contrast sentences.
            ids = torch.randint(len(natural_labels), (len(ix),), generator=rng)
            real = subset(natural, ids, device)
            target = natural_labels[ids].to(device).masked_fill(~real["semantic_local"][..., -3].bool(), torch.nan)
            if target.isfinite().any():
                rout = net(real)
                scores, known = view_scores(rout["intent"], target, .5)
                cost = cost + .5*(scores*rout["log_policy"].detach().exp()).sum(1)[known].mean()
            opt.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.scope.parameters(), 5.)
            opt.step()
    return {"sentences": len(rows), "known_tool_intents": int(y.isfinite().sum()), "source": "constructed linguistic contrasts",
            "clinical_labels": 0, "epochs": 32, "real_state_weight": .5}
