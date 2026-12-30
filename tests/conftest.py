import pytest
import numsim_tenscas as tenscas


@pytest.fixture
def x():
    return tenscas.variable("x")


@pytest.fixture
def y():
    return tenscas.variable("y")


@pytest.fixture
def z():
    return tenscas.variable("z")


@pytest.fixture
def T():
    """Rank-2, dim-3 tensor variable."""
    return tenscas.tensor_variable("T", dim=3, rank=2)


@pytest.fixture
def S():
    """Rank-2, dim-3 tensor variable."""
    return tenscas.tensor_variable("S", dim=3, rank=2)
