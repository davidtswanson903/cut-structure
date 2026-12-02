"""The standard numerical methods the computations share, each in a function of its own with its source: Richardson's
extrapolation, the five-point difference, the trapezoidal and Simpson's rules, Gauss–Legendre quadrature and the
classical Runge–Kutta step. A computation calls them and does only the joining, so each method can be read apart from
what uses it; none is shared between a result's check and its own second route."""
from __future__ import annotations

import numpy as np


def richardson_extrapolation(coarse, fine, order: int):
    """The value at step zero from values at a step and at half that step, an error of the given order in the step
    removed: (2^p fine - coarse)/(2^p - 1), the deferred approach to the limit (Richardson and Gaunt 1927)."""
    return (2 ** order * fine - coarse) / (2 ** order - 1)


def five_point_second_derivative(f, x, h):
    """f''(x) by the five-point difference, (-f(x + 2h) + 16 f(x + h) - 30 f(x) + 16 f(x - h) - f(x - 2h))/(12 h^2),
    its error of order h^4 (the Lagrange five-point formula, DLMF §3.4(i))."""
    return (-f(x + 2 * h) + 16 * f(x + h) - 30 * f(x) + 16 * f(x - h) - f(x - 2 * h)) / (12 * h * h)


def trapezoid_step(h, f0, f1):
    """The integral over one interval of width h by the trapezoidal rule, h (f0 + f1)/2 (DLMF §3.5(i))."""
    return h / 2 * (f0 + f1)


def simpson_pair(h, f0, f1, f2):
    """The integral over two intervals of width h by Simpson's rule, h (f0 + 4 f1 + f2)/3 (DLMF §3.5(ii))."""
    return h / 3 * (f0 + 4 * f1 + f2)


def gauss_legendre(nodes: int):
    """The nodes and weights of Gauss–Legendre quadrature on [-1, 1] with the given count of nodes, exact for
    polynomials of degree below twice the count (DLMF §3.5(v))."""
    return np.polynomial.legendre.leggauss(nodes)


def runge_kutta_step(rhs, y, dt):
    """One step of the classical fourth-order Runge–Kutta method for dy/dt = rhs(y) (DLMF §3.7(v))."""
    a = rhs(y)
    b = rhs(y + 0.5 * dt * a)
    c = rhs(y + 0.5 * dt * b)
    d = rhs(y + dt * c)
    return y + dt / 6 * (a + 2 * b + 2 * c + d)
