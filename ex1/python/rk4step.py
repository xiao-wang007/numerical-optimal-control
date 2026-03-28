def rk4step(ode, h, x):
    """ one step of explicit Runge-Kutta scheme of order four (RK4)

    parameters:
    ode -- odinary differential equations (your system dynamics)
    h -- step of integration
    x -- states
    """
    # TODO:
    # replace the "pass" with your implementation
    k1 = ode(x)
    k2 = ode(x + h/2 * k1)
    k3 = ode(x + h/2 * k2)
    k4 = ode(x + h * k3)
    return x + h/6 * (k1 + 2*k2 + 2*k3 + k4)
