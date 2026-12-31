import pytest

import numsim_tenscas as tenscas
from numsim_tenscas._core import _raise

# class name -> base, as NUMSIM_TENSCAS_ERROR_LIST in tenscas_error.h
ERRORS = {
    "tenscas_error": RuntimeError,
    "evaluation_error": "tenscas_error",
    "not_implemented_error": "tenscas_error",
    "invalid_expression_error": "tenscas_error",
    "invalid_assumption_error": "tenscas_error",
    "internal_error": "tenscas_error",
    "depth_limit_error": "tenscas_error",
    # NUMSIM_TENSCAS_PARSER_ERROR_LIST in parse_error.h
    "parse_error": "tenscas_error",
    "lexical_error": "parse_error",
    "syntax_error": "parse_error",
    "unknown_symbol_error": "parse_error",
    "unknown_function_error": "parse_error",
    "arity_error": "parse_error",
    "type_mismatch_error": "parse_error",
    "redeclaration_error": "parse_error",
    "type_collision_error": "parse_error",
}


def test_exposed_classes():
    exposed = {name for name in dir(tenscas) if name.endswith("_error")}
    assert exposed == set(ERRORS)


@pytest.mark.parametrize("name", ERRORS)
def test_class_and_translator(name):
    error = getattr(tenscas, name)
    base = ERRORS[name]
    assert error.__bases__ == (getattr(tenscas, base) if base != RuntimeError else base,)
    with pytest.raises(RuntimeError) as caught:
        _raise(name)
    assert type(caught.value) is error


def test_evaluation_error():
    x = tenscas.variable("x")
    with pytest.raises(tenscas.evaluation_error, match="symbol not found"):
        tenscas.evaluate(x, {})


def test_not_implemented_error():
    A = tenscas.tensor_variable("A", dim=3, rank=2)
    n = tenscas.variable("n")
    with pytest.raises(tenscas.not_implemented_error, match="non-constant exponent"):
        tenscas.diff(A ** n, A)


def test_invalid_expression_error():
    T = tenscas.tensor_variable("T", dim=3, rank=2)
    with pytest.raises(tenscas.invalid_expression_error, match="must be a symbol"):
        tenscas.diff(T, T * T)


def test_invalid_assumption_error():
    A = tenscas.tensor_variable("A", dim=3, rank=2)
    B = tenscas.tensor_variable("B", dim=3, rank=2)
    with pytest.raises(tenscas.invalid_assumption_error):
        tenscas.assume_symmetric(A + B)


def test_depth_limit_error():
    expr = tenscas.variable("x")
    with pytest.raises(tenscas.depth_limit_error, match="set_max_expression_depth"):
        for _ in range(tenscas.default_max_expression_depth + 1):
            expr = tenscas.sin(expr)


def test_set_max_expression_depth():
    default = tenscas.max_expression_depth()
    assert default == tenscas.default_max_expression_depth
    try:
        tenscas.set_max_expression_depth(default + 100)
        expr = tenscas.variable("x")
        for _ in range(default + 50):
            expr = tenscas.sin(expr)
        assert tenscas.max_expression_depth() == default + 100
        with pytest.raises(ValueError):
            tenscas.set_max_expression_depth(0)
    finally:
        tenscas.set_max_expression_depth(default)
