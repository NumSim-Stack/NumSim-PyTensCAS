import pytest

import numsim_cas as cas

A = "A{rank=2, dim=3}"


def test_scalar(x, y):
    for parse in (cas.parse, cas.parse_scalar):
        expr = parse("sin(x) + 2*y")
        assert isinstance(expr, cas.ScalarExpr)
        assert expr == cas.sin(x) + 2 * y
    assert cas.evaluate(cas.parse("x^2 + 1"), {x: 3.0}) == 10.0


def test_tensor():
    B = cas.tensor_variable("A", dim=3, rank=2)
    for parse in (cas.parse, cas.parse_tensor):
        expr = parse(f"2*trans({A})")
        assert isinstance(expr, cas.TensorExpr)
        assert expr == 2 * cas.trans(B)


def test_tensor_to_scalar():
    B = cas.tensor_variable("A", dim=3, rank=2)
    for parse in (cas.parse, cas.parse_t2s):
        expr = parse(f"trace({A}) * det(A)")
        assert isinstance(expr, cas.T2SExpr)
        assert expr == cas.trace(B) * cas.det(B)
    # a scalar text is a tensor-to-scalar expression too
    assert isinstance(cas.parse_t2s("2"), cas.T2SExpr)


def test_print_round_trip(x):
    expr = cas.exp(x) * x + 3
    assert cas.parse_scalar(str(expr)) == expr


def test_symbol_table():
    symbols = cas.symbol_table()
    tensor = cas.parse_tensor(A, symbols)
    assert cas.parse_t2s("trace(A)", symbols) == cas.trace(tensor)
    assert "A" in symbols and "x" not in symbols
    assert len(symbols) == 1
    assert symbols.get_or_declare_tensor("A", dim=3, rank=2) == tensor
    symbols.get_or_declare_scalar("x")
    assert "x" in symbols
    with pytest.raises(cas.redeclaration_error, match="already declared"):
        symbols.get_or_declare_tensor("A", dim=3, rank=4)
    with pytest.raises(cas.type_collision_error, match="already declared"):
        symbols.get_or_declare_scalar("A")


def test_failed_parse_declares_nothing():
    symbols = cas.symbol_table()
    with pytest.raises(cas.syntax_error):
        cas.parse("x + (y", symbols)
    with pytest.raises(cas.type_mismatch_error):
        cas.parse_tensor("x + y", symbols)
    assert len(symbols) == 0


@pytest.mark.parametrize("error, text", [
    (cas.lexical_error, f"permute_indices({A}, [0, 1])"),
    (cas.syntax_error, "sin(x"),
    (cas.syntax_error, ""),
    (cas.unknown_function_error, "nope(x)"),
    (cas.arity_error, "sin(x, y)"),
    (cas.type_mismatch_error, f"sin({A})"),
    (cas.redeclaration_error, f"{A} + A{{rank=4, dim=3}}"),
    (cas.type_collision_error, f"x + x{{rank=2, dim=3}}"),
])
def test_errors(error, text):
    with pytest.raises(cas.parse_error, match="parse error") as caught:
        cas.parse(text)
    assert type(caught.value) is error


@pytest.mark.parametrize("parse, text", [
    (cas.parse_scalar, f"det({A})"),
    (cas.parse_tensor, "x"),
    (cas.parse_t2s, A),
])
def test_wrong_domain(parse, text):
    with pytest.raises(cas.type_mismatch_error):
        parse(text)


def test_error_position():
    with pytest.raises(cas.syntax_error, match=r"parse error at 1:6:"):
        cas.parse("sin(x")


def test_too_deep():
    depth = cas.max_expression_depth() + 1
    with pytest.raises(cas.syntax_error, match="set_max_expression_depth"):
        cas.parse("(" * depth + "x" + ")" * depth)
