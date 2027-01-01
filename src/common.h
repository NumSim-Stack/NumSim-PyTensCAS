#ifndef NUMSIM_TENSCAS_PYTHON_COMMON_H
#define NUMSIM_TENSCAS_PYTHON_COMMON_H

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <numsim_tenscas/numsim_tenscas.h>

namespace py = pybind11;

using ScalarExpr = numsim::tenscas::expression_holder<numsim::tenscas::scalar_expression>;
using TensorExpr = numsim::tenscas::expression_holder<numsim::tenscas::tensor_expression>;
using T2SExpr    = numsim::tenscas::expression_holder<numsim::tenscas::tensor_to_scalar_expression>;

void bind_errors(py::module_ &m);
void bind_parser(py::module_ &m);
void bind_scalar(py::module_ &m, py::class_<ScalarExpr> &cls);
void bind_tensor(py::module_ &m, py::class_<TensorExpr> &cls);
void bind_tensor_to_scalar(py::module_ &m, py::class_<T2SExpr> &cls);
void bind_cross_domain(py::module_ &m,
                       py::class_<ScalarExpr> &scalar_cls,
                       py::class_<TensorExpr> &tensor_cls,
                       py::class_<T2SExpr> &t2s_cls);

#endif // NUMSIM_TENSCAS_PYTHON_COMMON_H
