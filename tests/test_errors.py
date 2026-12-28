import pytest

import numsim_cas as cas
from numsim_cas._core import _raise

# class name -> base, as NUMSIM_CAS_ERROR_LIST in cas_error.h
ERRORS = {
    "cas_error": RuntimeError,
    "evaluation_error": "cas_error",
    "not_implemented_error": "cas_error",
    "invalid_expression_error": "cas_error",
    "invalid_assumption_error": "cas_error",
    "internal_error": "cas_error",
    "depth_limit_error": "cas_error",
}

# NUMSIM_CAS_PARSER_ERROR_LIST in parse_error.h; raised in test_parser.py
PARSER_ERRORS = {
    "parse_error": "cas_error",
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
    exposed = {name for name in dir(cas) if name.endswith("_error")}
    assert exposed == set(ERRORS) | set(PARSER_ERRORS)


@pytest.mark.parametrize("name", PARSER_ERRORS)
def test_parser_class_base(name):
    error = getattr(cas, name)
    assert error.__bases__ == (getattr(cas, PARSER_ERRORS[name]),)


@pytest.mark.parametrize("name", ERRORS)
def test_class_and_translator(name):
    error = getattr(cas, name)
    base = ERRORS[name]
    assert error.__bases__ == (getattr(cas, base) if base != RuntimeError else base,)
    with pytest.raises(RuntimeError) as caught:
        _raise(name)
    assert type(caught.value) is error


def test_evaluation_error():
    x = cas.variable("x")
    with pytest.raises(cas.evaluation_error, match="symbol not found"):
        cas.evaluate(x, {})


def test_not_implemented_error():
    A = cas.tensor_variable("A", dim=3, rank=2)
    n = cas.variable("n")
    with pytest.raises(cas.not_implemented_error, match="non-constant exponent"):
        cas.diff(A ** n, A)


def test_invalid_expression_error():
    T = cas.tensor_variable("T", dim=3, rank=2)
    with pytest.raises(cas.invalid_expression_error, match="must be a symbol"):
        cas.diff(T, T * T)


def test_invalid_assumption_error():
    A = cas.tensor_variable("A", dim=3, rank=2)
    B = cas.tensor_variable("B", dim=3, rank=2)
    with pytest.raises(cas.invalid_assumption_error):
        cas.assume_symmetric(A + B)


def test_depth_limit_error():
    expr = cas.variable("x")
    with pytest.raises(cas.depth_limit_error, match="set_max_expression_depth"):
        for _ in range(cas.default_max_expression_depth + 1):
            expr = cas.sin(expr)


def test_set_max_expression_depth():
    default = cas.max_expression_depth()
    assert default == cas.default_max_expression_depth
    try:
        cas.set_max_expression_depth(default + 100)
        expr = cas.variable("x")
        for _ in range(default + 50):
            expr = cas.sin(expr)
        assert cas.max_expression_depth() == default + 100
        with pytest.raises(ValueError):
            cas.set_max_expression_depth(0)
    finally:
        cas.set_max_expression_depth(default)
