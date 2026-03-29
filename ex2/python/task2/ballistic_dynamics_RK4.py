import casadi as ca

from ode import ode
from rk4step import rk4step


def ballistic_dynamics_RK4( v_start ):

    T = 0.5
    M = 100
    DT = T/M

    X0 = ca.vertcat(0, 0, v_start[0], v_start[1], 10, 0, v_start[2], v_start[3])
    Xk = X0
    for j in range(M):
        # TODO
        # insert your code here to do one RK4 step per iteration of j (replace the "pass")

        X_next = rk4step(ode, DT, Xk)
        Xk = X_next

    P_t = ca.vertcat(Xk[0], Xk[1], Xk[4], Xk[5])
    return P_t
