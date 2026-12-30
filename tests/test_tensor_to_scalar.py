import pytest
import numsim_tenscas as tenscas


class TestT2SConstruction:
    def test_trace(self, T):
        result = tenscas.trace(T)
        assert "tr" in str(result)

    def test_det(self, T):
        result = tenscas.det(T)
        assert "det" in str(result)

    def test_norm(self, T):
        result = tenscas.norm(T)
        s = str(result)
        assert "norm" in s or "||" in s

    def test_dot(self, T):
        result = tenscas.dot(T)
        assert isinstance(result, tenscas.T2SExpr)


class TestT2SOperators:
    def test_add(self, T, S):
        a = tenscas.trace(T)
        b = tenscas.trace(S)
        result = a + b
        s = str(result)
        assert "tr" in s

    def test_sub(self, T, S):
        a = tenscas.trace(T)
        b = tenscas.trace(S)
        result = a - b
        assert isinstance(result, tenscas.T2SExpr)

    def test_mul(self, T, S):
        a = tenscas.trace(T)
        b = tenscas.trace(S)
        result = a * b
        assert isinstance(result, tenscas.T2SExpr)

    def test_div(self, T, S):
        a = tenscas.trace(T)
        b = tenscas.trace(S)
        result = a / b
        assert isinstance(result, tenscas.T2SExpr)

    def test_neg(self, T):
        a = tenscas.trace(T)
        result = -a
        assert isinstance(result, tenscas.T2SExpr)

    def test_pow_int(self, T):
        a = tenscas.trace(T)
        result = a ** 2
        assert isinstance(result, tenscas.T2SExpr)


class TestT2SWithNumeric:
    def test_add_int(self, T):
        a = tenscas.trace(T)
        result = a + 1
        assert isinstance(result, tenscas.T2SExpr)

    def test_radd_int(self, T):
        a = tenscas.trace(T)
        result = 1 + a
        assert isinstance(result, tenscas.T2SExpr)

    def test_mul_int(self, T):
        a = tenscas.trace(T)
        result = a * 2
        assert isinstance(result, tenscas.T2SExpr)

    def test_rmul_int(self, T):
        a = tenscas.trace(T)
        result = 2 * a
        assert isinstance(result, tenscas.T2SExpr)


class TestT2SFunctions:
    def test_log(self, T):
        a = tenscas.trace(T)
        result = tenscas.log(a)
        assert isinstance(result, tenscas.T2SExpr)

    def test_pow_function(self, T):
        a = tenscas.trace(T)
        result = tenscas.pow(a, 2)
        assert isinstance(result, tenscas.T2SExpr)


class TestT2SComparison:
    def test_equality(self):
        T = tenscas.tensor_variable("T", dim=3, rank=2)
        a = tenscas.trace(T)
        b = tenscas.trace(T)
        assert a == b

    def test_hash(self, T):
        a = tenscas.trace(T)
        h = hash(a)
        assert isinstance(h, int)
