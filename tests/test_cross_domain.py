import pytest
import numsim_tenscas as tenscas


class TestScalarTensor:
    def test_scalar_times_tensor(self):
        x = tenscas.variable("x")
        T = tenscas.tensor_variable("T", dim=3, rank=2)
        result = x * T
        assert isinstance(result, tenscas.TensorExpr)
        s = str(result)
        assert "x" in s and "T" in s

    def test_tensor_times_scalar(self):
        x = tenscas.variable("x")
        T = tenscas.tensor_variable("T", dim=3, rank=2)
        result = T * x
        assert isinstance(result, tenscas.TensorExpr)

    def test_tensor_div_scalar(self):
        x = tenscas.variable("x")
        T = tenscas.tensor_variable("T", dim=3, rank=2)
        result = T / x
        assert isinstance(result, tenscas.TensorExpr)

    def test_constant_times_tensor(self):
        T = tenscas.tensor_variable("T", dim=3, rank=2)
        c = tenscas.constant(2)
        result = c * T
        assert isinstance(result, tenscas.TensorExpr)

    def test_int_times_tensor(self):
        T = tenscas.tensor_variable("T", dim=3, rank=2)
        result = 3 * T
        assert isinstance(result, tenscas.TensorExpr)


class TestScalarT2S:
    def test_scalar_plus_t2s(self):
        x = tenscas.variable("x")
        T = tenscas.tensor_variable("T", dim=3, rank=2)
        tr = tenscas.trace(T)
        result = x + tr
        assert isinstance(result, tenscas.T2SExpr)

    def test_t2s_plus_scalar(self):
        x = tenscas.variable("x")
        T = tenscas.tensor_variable("T", dim=3, rank=2)
        tr = tenscas.trace(T)
        result = tr + x
        assert isinstance(result, tenscas.T2SExpr)

    def test_scalar_times_t2s(self):
        x = tenscas.variable("x")
        T = tenscas.tensor_variable("T", dim=3, rank=2)
        tr = tenscas.trace(T)
        result = x * tr
        assert isinstance(result, tenscas.T2SExpr)

    def test_t2s_times_scalar(self):
        x = tenscas.variable("x")
        T = tenscas.tensor_variable("T", dim=3, rank=2)
        tr = tenscas.trace(T)
        result = tr * x
        assert isinstance(result, tenscas.T2SExpr)

    def test_t2s_div_scalar(self):
        x = tenscas.variable("x")
        T = tenscas.tensor_variable("T", dim=3, rank=2)
        tr = tenscas.trace(T)
        result = tr / x
        assert isinstance(result, tenscas.T2SExpr)


class TestT2SDifferentiation:
    """Differentiate tensor-to-scalar expressions w.r.t. tensors."""

    def test_diff_trace(self):
        """d(tr(C))/dC = I."""
        C = tenscas.tensor_variable("C", dim=3, rank=2)
        result = tenscas.diff(tenscas.trace(C), C)
        assert isinstance(result, tenscas.TensorExpr)
        assert str(result) == "I"

    def test_diff_dot(self):
        """d(C:C)/dC = 2*C."""
        C = tenscas.tensor_variable("C", dim=3, rank=2)
        result = tenscas.diff(tenscas.dot(C), C)
        assert isinstance(result, tenscas.TensorExpr)
        assert "2" in str(result) and "C" in str(result)

    def test_diff_scalar_times_trace(self):
        """d(mu*tr(C))/dC = mu*I."""
        C = tenscas.tensor_variable("C", dim=3, rank=2)
        mu = tenscas.variable("mu")
        result = tenscas.diff(mu * tenscas.trace(C), C)
        assert isinstance(result, tenscas.TensorExpr)
        s = str(result)
        assert "mu" in s and "I" in s

    def test_diff_returns_tensor(self):
        """diff(t2s, tensor) must return TensorExpr, not T2SExpr."""
        C = tenscas.tensor_variable("C", dim=3, rank=2)
        result = tenscas.diff(tenscas.trace(C), C)
        assert isinstance(result, tenscas.TensorExpr)
        assert not isinstance(result, tenscas.T2SExpr)


class TestMixedExpressions:
    def test_trace_addition(self):
        T = tenscas.tensor_variable("T", dim=3, rank=2)
        S = tenscas.tensor_variable("S", dim=3, rank=2)
        result = tenscas.trace(T) + tenscas.trace(S)
        s = str(result)
        assert "tr" in s

    def test_constant_times_tensor_string(self):
        T = tenscas.tensor_variable("T", dim=3, rank=2)
        result = 2 * T
        s = str(result)
        assert "2" in s and "T" in s

    def test_compound_expression(self):
        x = tenscas.variable("x")
        T = tenscas.tensor_variable("T", dim=3, rank=2)
        # x * T should give a TensorExpr
        result = x * T
        assert isinstance(result, tenscas.TensorExpr)
        # trace of that should give a T2SExpr
        tr = tenscas.trace(result)
        assert isinstance(tr, tenscas.T2SExpr)
