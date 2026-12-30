import pytest

import numsim_tenscas as tenscas

A = "A{rank=2, dim=3}"


def test_scalar(x, y):
    for parse in (tenscas.parse, tenscas.parse_scalar):
        expr = parse("sin(x) + 2*y")
        assert isinstance(expr, tenscas.ScalarExpr)
        assert expr == tenscas.sin(x) + 2 * y
    assert tenscas.evaluate(tenscas.parse("x^2 + 1"), {x: 3.0}) == 10.0


def test_tensor():
    B = tenscas.tensor_variable("A", dim=3, rank=2)
    for parse in (tenscas.parse, tenscas.parse_tensor):
        expr = parse(f"2*trans({A})")
        assert isinstance(expr, tenscas.TensorExpr)
        assert expr == 2 * tenscas.trans(B)


def test_tensor_to_scalar():
    B = tenscas.tensor_variable("A", dim=3, rank=2)
    for parse in (tenscas.parse, tenscas.parse_t2s):
        expr = parse(f"trace({A}) * det(A)")
        assert isinstance(expr, tenscas.T2SExpr)
        assert expr == tenscas.trace(B) * tenscas.det(B)
    # a scalar text is a tensor-to-scalar expression too
    assert isinstance(tenscas.parse_t2s("2"), tenscas.T2SExpr)


def test_print_round_trip(x):
    expr = tenscas.exp(x) * x + 3
    assert tenscas.parse_scalar(str(expr)) == expr


def test_symbol_table():
    symbols = tenscas.symbol_table()
    tensor = tenscas.parse_tensor(A, symbols)
    assert tenscas.parse_t2s("trace(A)", symbols) == tenscas.trace(tensor)
    assert "A" in symbols and "x" not in symbols
    assert len(symbols) == 1
    assert symbols.get_or_declare_tensor("A", dim=3, rank=2) == tensor
    symbols.get_or_declare_scalar("x")
    assert "x" in symbols
    with pytest.raises(tenscas.redeclaration_error, match="already declared"):
        symbols.get_or_declare_tensor("A", dim=3, rank=4)
    with pytest.raises(tenscas.type_collision_error, match="already declared"):
        symbols.get_or_declare_scalar("A")


def test_failed_parse_declares_nothing():
    symbols = tenscas.symbol_table()
    with pytest.raises(tenscas.syntax_error):
        tenscas.parse("x + (y", symbols)
    with pytest.raises(tenscas.type_mismatch_error):
        tenscas.parse_tensor("x + y", symbols)
    assert len(symbols) == 0


@pytest.mark.parametrize("error, text", [
    (tenscas.lexical_error, f"permute_indices({A}, [0, 1])"),
    (tenscas.syntax_error, "sin(x"),
    (tenscas.syntax_error, ""),
    (tenscas.unknown_function_error, "nope(x)"),
    (tenscas.arity_error, "sin(x, y)"),
    (tenscas.type_mismatch_error, f"sin({A})"),
    (tenscas.redeclaration_error, f"{A} + A{{rank=4, dim=3}}"),
    (tenscas.type_collision_error, f"x + x{{rank=2, dim=3}}"),
])
def test_errors(error, text):
    with pytest.raises(tenscas.parse_error, match="parse error") as caught:
        tenscas.parse(text)
    assert type(caught.value) is error


@pytest.mark.parametrize("parse, text", [
    (tenscas.parse_scalar, f"det({A})"),
    (tenscas.parse_tensor, "x"),
    (tenscas.parse_t2s, A),
])
def test_wrong_domain(parse, text):
    with pytest.raises(tenscas.type_mismatch_error):
        parse(text)


def test_error_position():
    with pytest.raises(tenscas.syntax_error, match=r"parse error at 1:6:"):
        tenscas.parse("sin(x")


def test_too_deep():
    depth = tenscas.max_expression_depth() + 1
    with pytest.raises(tenscas.syntax_error, match="set_max_expression_depth"):
        tenscas.parse("(" * depth + "x" + ")" * depth)
