#include "common.h"

#include <numsim_tenscas/parser/parser.h>

#include <string>
#include <string_view>

namespace tenscas = numsim::tenscas;
namespace parser = numsim::tenscas::parser;

namespace {

// Calls `Parse` with the caller's table, or a fresh one when none is given.
template <auto Parse>
auto parse_with(std::string_view text, parser::symbol_table *symbols) {
    parser::symbol_table local;
    return Parse(text, symbols ? *symbols : local);
}

} // namespace

void bind_parser(py::module_ &m) {
    py::class_<parser::symbol_table>(
        m, "symbol_table",
        "Names declared by parse calls; share one to reuse tensor declarations")
        .def(py::init<>())
        .def("get_or_declare_scalar",
             &parser::symbol_table::get_or_declare_scalar, py::arg("name"))
        .def("get_or_declare_tensor",
             [](parser::symbol_table &self, std::string_view name,
                std::size_t dim, std::size_t rank) {
                 return self.get_or_declare_tensor(name, rank, dim);
             },
             py::arg("name"), py::arg("dim"), py::arg("rank"))
        .def("__contains__", &parser::symbol_table::has, py::arg("name"))
        .def("__len__", &parser::symbol_table::size);

    auto const def = [&m](char const *name, auto function, char const *doc) {
        m.def(name, function, py::arg("text"), py::arg("symbols") = py::none(),
              doc);
    };
    def("parse", &parse_with<&parser::parse>,
        "Parse text into a ScalarExpr, TensorExpr or T2SExpr. A tensor is "
        "declared as A{rank=2, dim=3}; any other name is a scalar.");
    def("parse_scalar", &parse_with<&parser::parse_scalar>,
        "Parse text that must be a scalar expression");
    def("parse_tensor", &parse_with<&parser::parse_tensor>,
        "Parse text that must be a tensor expression");
    def("parse_t2s", &parse_with<&parser::parse_t2s>,
        "Parse text that must be a tensor-to-scalar (or scalar) expression");
}
