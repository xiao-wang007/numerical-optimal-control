import casadi as ca

from ode import ode


def ballistic_dynamics_RK4( v_start ):

    T = 0.5
    M = 100
    DT = T/M

    X0 = ca.vertcat(0, 0, v_start[0], v_start[1], 10, 0, v_start[2], v_start[3])
    for j in range(M):
        # TODO
        # insert your code here to do one RK4 step per iteration of j (replace the "pass")
        pass

    P_t = ca.vertcat(Xf[0], Xf[1], Xf[4], Xf[5])
    return P_t
