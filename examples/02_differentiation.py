"""Symbolic differentiation and numeric evaluation of scalar expressions."""

import numsim_tenscas as tenscas

x, y = tenscas.variables("x", "y")

# --- Differentiation ---
f = x**2 + 2*x*y + y**2
print("f           =", f)
print("df/dx       =", tenscas.diff(f, x))
print("df/dy       =", tenscas.diff(f, y))
print()

# Chain rule through trig functions
g = tenscas.sin(x**2)
print("g           =", g)
print("dg/dx       =", tenscas.diff(g, x))
print()

# Product rule
h = x * tenscas.exp(x)
print("h           =", h)
print("dh/dx       =", tenscas.diff(h, x))
print()

# Higher-order derivatives
print("d2f/dx2     =", tenscas.diff(tenscas.diff(f, x), x))
print()

# --- Evaluation ---
expr = x**2 + 3*y
print("expr        =", expr)
print("expr(1, 2)  =", tenscas.evaluate(expr, {x: 1.0, y: 2.0}))  # 1 + 6 = 7
print("expr(3, -1) =", tenscas.evaluate(expr, {x: 3.0, y: -1.0})) # 9 - 3 = 6
print()

# Evaluate a derivative
df = tenscas.diff(expr, x)  # 2*x
print("df/dx       =", df)
print("df/dx(5, 0) =", tenscas.evaluate(df, {x: 5.0, y: 0.0}))  # 10

# Evaluate trig expression
import math
val = tenscas.evaluate(tenscas.sin(x), {x: math.pi / 2})
print(f"sin(pi/2)   = {val}")
