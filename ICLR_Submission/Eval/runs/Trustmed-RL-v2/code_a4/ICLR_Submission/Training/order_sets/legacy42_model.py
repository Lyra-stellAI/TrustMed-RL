"""Serve the medium decision model with the native menu v2 call limits."""
from rlcd_refinement import RefinedOrderAgent


class LegacyMediumOrderAgent(RefinedOrderAgent):
    def choose(self, row, max_items=None):
        caps = self.cfg["call_caps"] if max_items is None else max_items
        return super().choose(row, caps)
