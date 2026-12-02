"""Select the already-verified prefill length set between requests."""
from single_route_worker import SingleRouteWorker


class MidPrefixWorker(SingleRouteWorker):
    def flagos_mid_select(self, contexts, quant_contexts):
        contexts = tuple(contexts)
        assert contexts and len(set(contexts)) == len(contexts) and 32768 in contexts
        assert set(contexts) <= {16384, 24576, 32768}
        self._flagos_hybrid.selected_contexts = contexts
        quant_contexts = tuple(quant_contexts)
        assert set(quant_contexts) <= ({16384,24576} & set(contexts))
        self._flagos_hybrid.q_cast_contexts = quant_contexts
        return self.rank
