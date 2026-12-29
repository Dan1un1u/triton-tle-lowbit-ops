"""Named vLLM worker extension. No Python functions over the engine wire."""
from decode_bridge import PageAudit as Base


class PageAudit(Base):
    def research_experts(self,what,arm):
        if what=="graphs":
            self._ffn_pair.check()
            return self._ffn_pair.proof
        if what=="graph":
            return self._ffn_pair.select(arm)
        from ffn_live import control
        return control(self,what,arm)

    def finish_native_request(self):
        rec=super().finish_native_request()
        if "_ffn_pair" in vars(self):
            rec["ffn_graph"]=self._ffn_pair.check()
        return rec
