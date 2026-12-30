"""Tensor-to-scalar expressions: trace, determinant, norm, and algebra."""

import numsim_tenscas as tenscas

dim = 3
X = tenscas.tensor_variable("X", dim=dim, rank=2)
Y = tenscas.tensor_variable("Y", dim=dim, rank=2)

# --- Construction from tensors ---
print("trace(X)    =", tenscas.trace(X))
print("det(X)      =", tenscas.det(X))
print("norm(X)     =", tenscas.norm(X))
print("dot(X)      =", tenscas.dot(X))
print()

# --- Algebra on tensor-to-scalar expressions ---
trX = tenscas.trace(X)
trY = tenscas.trace(Y)
detX = tenscas.det(X)

print("tr(X) + tr(Y)  =", trX + trY)
print("tr(X) - tr(Y)  =", trX - trY)
print("tr(X) * tr(Y)  =", trX * trY)
print("tr(X) / tr(Y)  =", trX / trY)
print("-tr(X)          =", -trX)
print("tr(X) ** 2      =", trX ** 2)
print()

# --- Mixed with numerics ---
print("tr(X) + 1       =", trX + 1)
print("2 * tr(X)       =", 2 * trX)
print("tr(X) / 3       =", trX / 3)
print()

# --- Functions on t2s expressions ---
print("log(det(X))     =", tenscas.log(detX))
print("pow(tr(X), 3)   =", tenscas.pow(trX, 3))
print()

# --- Compound expressions ---
# A common invariant: I1 = tr(X), I2 = 0.5*(tr(X)^2 - tr(X*X)), I3 = det(X)
I1 = tenscas.trace(X)
I3 = tenscas.det(X)

print("I1 = tr(X)      =", I1)
print("I3 = det(X)     =", I3)
print("I1^2 + I3       =", I1**2 + I3)
