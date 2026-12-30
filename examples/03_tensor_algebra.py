"""Tensor symbolic expressions: construction, algebra, and projectors."""

import numsim_tenscas as tenscas

dim = 3
rank = 2

# --- Tensor variables ---
X = tenscas.tensor_variable("X", dim=dim, rank=rank)
Y = tenscas.tensor_variable("Y", dim=dim, rank=rank)

print("X           =", X)
print("Y           =", Y)
print(f"X.dim={X.dim}, X.rank={X.rank}")
print()

# --- Special tensors ---
Z = tenscas.tensor_zero(dim=dim, rank=rank)
I = tenscas.kronecker_delta(dim=dim)
I4 = tenscas.identity_tensor(dim=dim, rank=4)

print("Zero tensor =", Z)
print("delta_ij    =", I)
print("I (rank-4)  =", I4)
print()

# --- Arithmetic ---
print("X + Y       =", X + Y)
print("X - Y       =", X - Y)   # note: tensor sub simplification is WIP upstream
print("-X          =", -X)
print("X + X       =", X + X)      # 2*X
print("X + Zero    =", X + Z)      # X
print()

# --- Tensor products ---
print("X * Y       =", X * Y)      # inner product (contraction)
print("X otimes Y  =", tenscas.otimes(X, Y))
print("X otimesu Y =", tenscas.otimesu(X, Y))
print("X otimesl Y =", tenscas.otimesl(X, Y))
print()

# --- Tensor functions ---
print("dev(X)      =", tenscas.dev(X))
print("inv(X)      =", tenscas.inv(X))
print("trans(X)    =", tenscas.trans(X))
print("pow(X, 2)   =", tenscas.pow(X, 2))
print()

# --- Scalar * Tensor ---
a = tenscas.variable("a")
print("a * X       =", a * X)
print("X / a       =", X / a)
print("2 * X       =", 2 * X)
print("X / 3       =", X / 3)
print()

# --- Projectors (rank-4 tensors) ---
print("P_sym(3)    =", tenscas.P_sym(dim))
print("P_skew(3)   =", tenscas.P_skew(dim))
print("P_vol(3)    =", tenscas.P_vol(dim))
print("P_devi(3)   =", tenscas.P_devi(dim))
