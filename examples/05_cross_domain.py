"""Cross-domain operations: mixing scalar, tensor, and tensor-to-scalar expressions."""

import numsim_tenscas as tenscas

# --- Setup ---
x = tenscas.variable("x")
lam = tenscas.variable("lambda")
mu = tenscas.variable("mu")

dim = 3
C = tenscas.tensor_variable("C", dim=dim, rank=2)
E = tenscas.tensor_variable("E", dim=dim, rank=2)
I = tenscas.kronecker_delta(dim=dim)

# --- Scalar * Tensor ---
print("=== Scalar x Tensor ===")
print("lambda * C  =", lam * C)
print("C * mu      =", C * mu)
print("C / x       =", C / x)
print()

# --- Scalar + Tensor-to-scalar ---
print("=== Scalar + Tensor-to-scalar ===")
trC = tenscas.trace(C)
print("x + tr(C)   =", x + trC)
print("tr(C) + x   =", trC + x)
print("x * tr(C)   =", x * trC)
print("tr(C) / x   =", trC / x)
print()

# --- Building a strain energy function ---
# Neo-Hookean: W = mu/2 * (tr(C) - 3) + lambda/2 * (log(det(C)))^2
print("=== Neo-Hookean strain energy (symbolic) ===")
trC = tenscas.trace(C)
detC = tenscas.det(C)
logJ = tenscas.log(detC)

term1 = mu * trC
term2 = lam * logJ**2
W = term1 + term2
print("mu*tr(C)                =", term1)
print("lambda*log(det(C))^2    =", term2)
print("W = mu*tr(C) + lam*(...) =", W)
print()

# --- Combining trace expressions ---
print("=== Tensor invariant combinations ===")
trE = tenscas.trace(E)
detE = tenscas.det(E)
print("tr(C) + tr(E)           =", trC + trE)
print("tr(C) * det(E)          =", trC * detE)
print("det(C) / det(E)         =", detC / detE)
