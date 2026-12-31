#include "common.h"

#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/core/expression_depth.h>

#include <string>
#include <string_view>

namespace tenscas = numsim::tenscas;

void bind_errors(py::module_ &m) {
    // One Python class per TensCAS error, generated from the list in
    // tenscas_error.h, which names every base before the classes derived from
    // it. pybind11 tries the newest translator first, so a throw gets its most
    // derived class.
    auto const base_of = [&m](std::string_view base) -> py::object {
        if (base == "std::runtime_error")
            return py::reinterpret_borrow<py::object>(PyExc_RuntimeError);
        return m.attr(base.data());
    };
#define BIND_ERROR(name, base)                                                 \
    py::register_exception<tenscas::name>(m, #name, base_of(#base));
    NUMSIM_TENSCAS_ERROR_LIST(BIND_ERROR)
#undef BIND_ERROR

    // Private: throws the named C++ error, so the tests also reach the classes
    // that no bound function raises.
    m.def("_raise", [](std::string const &error) {
#define RAISE_ERROR(name, base)                                                \
    if (error == #name)                                                        \
        throw tenscas::name(error);
        NUMSIM_TENSCAS_ERROR_LIST(RAISE_ERROR)
#undef RAISE_ERROR
        throw py::value_error("unknown error class: " + error);
    }, py::arg("error"));

    // The limit named in the depth_limit_error message.
    m.attr("default_max_expression_depth") =
        tenscas::default_max_expression_depth;
    m.def("max_expression_depth", &tenscas::max_expression_depth,
          "How deeply an expression may nest");
    // TensCAS reports a depth out of range as invalid_expression_error; to
    // Python it is a bad argument, so it stays a ValueError.
    m.def("set_max_expression_depth", [](std::size_t depth) {
        try {
            tenscas::set_max_expression_depth(depth);
        } catch (tenscas::invalid_expression_error const &error) {
            throw py::value_error(error.what());
        }
    }, py::arg("depth"),
       "Set the nesting limit for the whole process, all threads. A deeper "
       "expression needs more thread stack.");
}
