"""Named vLLM worker extension. No Python functions over the engine wire."""
from decode_bridge import PageAudit as Base


class PageAudit(Base):
    def research_experts(self,what,arm):
        from ffn_live import control
        return control(self,what,arm)
