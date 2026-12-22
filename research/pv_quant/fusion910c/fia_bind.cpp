// Narrow binding to torch_npu 2.10's ordinary FIA.out operator. Reuse dispatch
// metadata. Refresh page tables and both length vectors on every decode step.
// CANN's task group and external event protocol are unchanged.
#include <torch/csrc/utils/pybind.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <array>
#include <optional>
#include <vector>

namespace {
using Tensor = at::Tensor;
using Opt = std::optional<Tensor>;

Opt optional_tensor(const py::handle &o) {
    if (o.is_none()) return {};
    return py::cast<Tensor>(o);
}

at::OptionalSymIntArrayRef length(const py::handle &o, c10::SymInt &v) {
    if (o.is_none()) return {};
    auto numbers = py::reinterpret_borrow<py::sequence>(o);
    TORCH_CHECK(numbers.size()==1,"expected one sequence");
    v=c10::SymInt(py::cast<int64_t>(numbers[0]));
    return c10::SymIntArrayRef(&v,1);
}

struct Layer {
    Tensor q, k, v;
    Opt mask, ks, kz, vs, vz, ws;
    Tensor out, lse;
    int64_t heads, groups, pre, next;
    double scale;

    explicit Layer(const py::dict &d)
        : q(d["query"].cast<Tensor>()), k(d["key"].cast<Tensor>()), v(d["value"].cast<Tensor>()),
          mask(optional_tensor(d["atten_mask"])), ks(optional_tensor(d["key_antiquant_scale"])),
          kz(optional_tensor(d["key_antiquant_offset"])), vs(optional_tensor(d["value_antiquant_scale"])),
          vz(optional_tensor(d["value_antiquant_offset"])), ws(optional_tensor(d["workspace"])),
          out(d["out"].cast<py::list>()[0].cast<Tensor>()), lse(d["out"].cast<py::list>()[1].cast<Tensor>()),
          heads(d["num_heads"].cast<int64_t>()), groups(d["num_key_value_heads"].cast<int64_t>()),
          pre(d["pre_tokens"].cast<int64_t>()), next(d["next_tokens"].cast<int64_t>()),
          scale(d["scale"].cast<double>()) {
        TORCH_CHECK(k.scalar_type()==at::kChar && v.scalar_type()==at::kChar && ks && vs);
        TORCH_CHECK(d["input_layout"].cast<std::string>()=="BNSD" &&
                    d["block_size"].cast<int64_t>()==512 && d["sparse_mode"].cast<int64_t>()==0 &&
                    d["key_antiquant_mode"].cast<int64_t>()==0 && d["value_antiquant_mode"].cast<int64_t>()==0);
    }

    void run(const py::dict &d, const Tensor &logical) {
        // The 2.10 image generated a C++ wrapper with two Tensor& out
        // parameters. Its dispatcher registration actually takes Tensor[].
        // Go through the registered schema and check the output aliases.
        using T = const Tensor&;
        using O = const Opt&;
        using S = at::OptionalSymIntArrayRef;
        using I = int64_t;
        using Op = std::tuple<Tensor,Tensor>(
            T,T,T,O,O,S,S,
            O,O,O,O,O,O,O, O,O,O,O,O,O,O,O,O, S,O,O,O,
            I,double,I,I,std::string_view,I,I,I,I,I,I,I,bool,O,at::TensorList);
        static auto fia = c10::Dispatcher::singleton()
            .findSchemaOrThrow("npu::npu_fused_infer_attention_score","out").typed<Op>();
        c10::SymInt qn, kn;
        auto sq=length(d["actual_seq_lengths"],qn);
        auto sk=length(d["actual_seq_lengths_kv"],kn);
        // c8_vllm_overlay.nz_fia_calls also sets inner_precise=1.
        // This logical table is the live Tensor held by that exact overlay.
        TORCH_CHECK(sk.has_value());
        std::array<Tensor,2> buffers{out,lse};
        auto result = fia.call(
            q,k,v,{},mask,sq,sk,
            {},{},{},{},{},{},{},
            ks,kz,vs,vz,logical,{},{},{},{},{},{},{},{},
            heads,scale,pre,next,"BNSD",groups,0,1,512,0,0,0,false,ws,buffers);
        TORCH_CHECK(std::get<0>(result).is_same(out) && std::get<1>(result).is_same(lse));
    }
};

struct Plan {
    std::vector<Layer> layers;
    Tensor logical;
    Plan(const py::list &args,const Tensor &table) : logical(table) {
        TORCH_CHECK(table.scalar_type()==at::kInt && table.dim()==2 && table.size(0)==1 && table.size(1)==65);
        TORCH_CHECK(args.size()==48);
        layers.reserve(48);
        for (auto kw : args) layers.emplace_back(py::cast<py::dict>(kw));
    }

    void update(const py::list &args, const py::object &stream,
                const py::sequence &handles, const py::sequence &events,
                const py::object &begin, const py::object &end) {
        TORCH_CHECK(args.size()==48 && handles.size()==48 && events.size()==48);
        for (size_t i=0;i<48;++i) {
            auto d=args[i].cast<py::dict>();
            begin(stream, handles[i]);
            layers[i].run(d,logical);
            end(stream);
            events[i].attr("record")(stream);
        }
    }
};
}

PYBIND11_MODULE(pv_fia, module) {
    py::class_<Plan>(module,"Plan")
        .def(py::init<const py::list &, const Tensor &>())
        .def("update",&Plan::update);
}
