"""Regression tests for the turn boundary, legacy-action isolation and sequence representation."""
import copy
import unittest

import numpy as np
import torch

from context_gru import BlockTable, ContextGRU, encode_row
from context_inputs import ClinicalText, snapshots, state_events


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.actions = ["Laboratory/Hematology", "Physical examination/eyes"]
        self.clinical = ClinicalText(self.actions, ["Imaging/Computed Radiography"])
        self.result = ("Results for patient PT-125 (51-year-old female):\n"
                       "eyes — Left retina (post-treatment — day 4): Normal appearance.\n"
                       "[at most 4 per action: skin not taken]\n"
                       "[eyes: already examined, skipped]")
        self.episode = {"opening": {"answer": "I had eye pain."}, "turns": [
            {"turn": 1, "verb": "ask", "payload": "Which side?", "patient": {"answer": "On the left."}},
            {"turn": 2, "verb": "physical_examination", "payload": "eyes", "observation": self.result},
            {"turn": 3, "verb": "order_tests", "payload": "Laboratory/Hematology",
             "think": "Obtain a blood count.", "observation": "current secret"},
            {"turn": 4, "verb": "consult_specialist", "observation": "future secret"}]}

    def snapshot(self, episode):
        [(_, reasoning, history, workup)] = snapshots(episode, {3}, self.clinical)
        return dict(turn=3, reasoning=reasoning, prior_history=history, prior_workup=workup)

    def test_prior_only(self):
        expected = self.snapshot(self.episode)
        changed = copy.deepcopy(self.episode)
        changed["turns"][1]["payload"] = "different old order"
        changed["turns"][2].update(verb="physical_examination", payload="anything", observation="altered")
        changed["turns"][3]["observation"] = "different future result"
        self.assertEqual(expected, self.snapshot(changed))
        r = expected["prior_workup"][0]["result"]
        self.assertEqual(r, "51-year-old female\nLeft retina (post-treatment — day 4): Normal appearance.")
        self.assertEqual(r, self.clinical.result(r))
        self.assertEqual(expected["prior_history"][1]["answer"], "On the left.")

    def test_only_whitelisted_events_reach_the_gru(self):
        state = self.snapshot(self.episode)
        expected = state_events(state, self.clinical)
        altered = copy.deepcopy(state)
        altered.update(target=["anything"], tool_calls=["anything"], actual_action="secret", diagnosis="secret")
        altered["prior_workup"][0]["orders"] = ["Imaging/Computed Radiography"]
        altered["prior_history"].append({"turn": 4, "answer": "future"})
        altered["prior_workup"].append({"turn": 3, "result": "current"})
        self.assertEqual(expected, state_events(altered, self.clinical))
        altered["prior_workup"][0]["result"] += " Earlier eye exam was abnormal."
        self.assertNotEqual(expected, state_events(altered, self.clinical))
        altered = copy.deepcopy(state)
        altered["prior_history"][1]["answer"] = "On the right."
        self.assertNotEqual(expected, state_events(altered, self.clinical))

    def test_chronology_multiblock_and_padding(self):
        torch.manual_seed(41)
        model = ContextGRU(256, 16).eval()
        table = BlockTable(256)
        state = self.snapshot(self.episode)
        full, _ = encode_row(state, table, self.clinical)
        longer = copy.deepcopy(state)
        longer["reasoning"] = "one two three " * 150 + state["reasoning"]
        large, _ = encode_row(longer, table, self.clinical)
        self.assertGreater(len(large), len(full))
        swapped = full.copy()
        swapped[0], swapped[1] = full[1], full[0]
        tools = np.array([table.add(["blood", "count"]), table.add(["eyes"])])
        def run(seqs):
            with torch.inference_mode():
                return model(seqs, table.finish(), tools, torch.zeros(len(seqs), 2, 3))
        torch.testing.assert_close(run([full])[0], run([large, full])[1], rtol=1e-5, atol=1e-5)
        self.assertFalse(torch.allclose(run([full]), run([swapped])))
        for kind in (0, 1):
            self.assertFalse(torch.allclose(run([full]), run([full[full % 3 != kind]])))


if __name__ == "__main__":
    unittest.main()
