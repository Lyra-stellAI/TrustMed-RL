"""Reconstruct the category ledger in the original 42-test / 21-examination vocabulary."""
import re

from tool_catalog import PE


REJECTED = re.compile(r"already (?:ordered|examined|performed)|invalid|unrecognized|unknown category|not a valid", re.I)


def acknowledged_lines(turn):
    verb = turn.get("verb")
    if verb not in ("order_tests", "physical_examination") or turn.get("error") or turn.get("noop"):
        return
    payload = {a.strip().casefold() for a in turn.get("payload") or () if isinstance(a, str)}
    for line in (turn.get("observation") or "").splitlines():
        family, delim, info = line.partition(" — ")
        if not delim:
            family, delim, info = line.partition(": ")
        low = family.strip().casefold()
        if delim and low in payload and not REJECTED.search(info):
            yield low, delim, info


class NativeLedger:
    def __init__(self, actions, aliases):
        self.lookup = {a.casefold(): a for a in actions}
        self.lookup.update({name.casefold(): cols[0] for name, cols in aliases.items() if len(cols) == 1})

    def accepted(self, turn):
        accepted = set()
        for name, _, _ in acknowledged_lines(turn):
            if turn["verb"] == "physical_examination":
                name = PE.casefold() + name.rsplit("/", 1)[-1]
            if name in self.lookup:
                accepted.add(self.lookup[name])
        return accepted

    def ledger(self, turns, wanted):
        prior, seen, snapshots = [], set(), {}
        last = max(wanted)
        for turn in sorted(turns, key=lambda t: t["turn"]):
            n = turn["turn"]
            if n in wanted:
                snapshots[n] = (prior.copy(), seen.copy(), set())
            if n >= last:
                break
            new = self.accepted(turn) - seen
            if new:
                prior.append({"turn": n, "actions": sorted(new)})
                seen.update(new)
        return snapshots
