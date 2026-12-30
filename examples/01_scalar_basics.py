"""Scalar symbolic expressions: variables, constants, and algebraic simplification."""

import numsim_tenscas as tenscas

# --- Variables and constants ---
x = tenscas.variable("x")
y = tenscas.variable("y")
c = tenscas.constant(3)

print("x       =", x)
print("y       =", y)
print("c       =", c)
print("ZERO    =", tenscas.ZERO)
print("ONE     =", tenscas.ONE)
print()

# --- Arithmetic operators ---
print("x + y   =", x + y)
print("x - y   =", x - y)
print("x * y   =", x * y)
print("x / y   =", x / y)
print("-x      =", -x)
print("x ** 3  =", x ** 3)
print()

# --- Automatic simplification ---
print("x + x       =", x + x)          # 2*x
print("x * x       =", x * x)          # pow(x,2)
print("x + 0       =", x + tenscas.ZERO)   # x
print("x * 1       =", x * tenscas.ONE)    # x
print("x * 0       =", x * tenscas.ZERO)   # 0
print("x - x       =", x - x)          # 0
print("3 * x + 2   =", 3 * x + 2)
print()

# --- Math functions ---
print("sin(x)  =", tenscas.sin(x))
print("cos(x)  =", tenscas.cos(x))
print("exp(x)  =", tenscas.exp(x))
print("log(x)  =", tenscas.log(x))
print("sqrt(x) =", tenscas.sqrt(x))
print("abs(x)  =", tenscas.abs(x))
print()

# --- Building compound expressions ---
f = x**2 + 2*x*y + y**2
print("f = x^2 + 2xy + y^2 =", f)
