"""Named vLLM worker extension. No Python functions over the engine wire."""
from decode_bridge import PageAudit as Base


class PageAudit(Base):
    def research_experts(self,what,arm):
        if what=="set_budget":
            from ffn_budget import select
            assert not self._bw1000_active and self._ffn_pair.check()["slot"]==1
            return select(arm)
        if what=="schedule":
            from ffn_grid_compare import choose
            assert not self._bw1000_active and self._ffn_pair.check()["slot"]==1
            return choose(arm)
        if what in ("event_begin","event_cancel","event_end"):
            from ffn_replay_clock import control as clock_control
            assert not self._bw1000_active
            return clock_control(self._ffn_pair,what,arm)
        if what in ("set_policy","check_policy"):
            pair=self._ffn_pair
            assert not self._bw1000_active and pair.choice is not None and pair.check()["slot"]==1
            if what=="set_policy":
                return pair.choice.set(arm)
            assert arm==pair.choice.policy
            return pair.choice.checked(48*127)
        if what in ("observe_begin","observe_compare"):
            audit=self._ffn_pair.observer
            assert not self._bw1000_active and audit is not None
            return audit.begin() if what=="observe_begin" else audit.compare()
        if what=="graphs":
            self._ffn_pair.check()
            return self._ffn_pair.proof
        if what=="graph":
            return self._ffn_pair.select(arm)
        if what=="release_row_control":
            from ffn_recipe import DW
            pair=self._ffn_pair
            assert pair.standalone and pair.packed and pair.check()["slot"]==1
            assert pair.graphs[0] is pair.tables[0] is None and not self._bw1000_active
            assert DW[arm.removesuffix("+cross")]==pair.bank.mode
            return pair.bank.release_control()
        from ffn_live import control
        return control(self,what,arm)

    def finish_native_request(self):
        rec=super().finish_native_request()
        if "_ffn_pair" in vars(self):
            rec["ffn_graph"]=self._ffn_pair.check()
        return rec
