import casadi as ca
from matplotlib import pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from rk4step import rk4step


# for people who cannot see an interactive plot, uncomment the following lines
# import matplotlib
# if matplotlib.get_backend() == 'agg':
#     matplotlib.use('WebAgg')
# print(f'backend: {matplotlib.get_backend()}')


def dynamics(x):
    return ca.vertcat(x[1], -.2*x[1] - x[0])

Ts = .5
N = 19
x0 = np.array([1, 0])
t_grid = np.linspace(0, Ts*N, N+1)
t_span = [0, Ts*N]


# 2a)
# for task 2a, you need the following dynamics function because 
# solve_ivp requires a function with time as an argument, even 
# though in our case, the dynamics is not time dependant.
def dynamics_scipy(t, x):
    # with full(), casadi will convert into a 2D NumPy array (i.e., an n-by-1-matrix), even
    # though the result is a vector. So we use NumPy flatten() to 
    # convert it into 1D array. Note squeeze() is also an option,
    # for more info, refer to NumPy documentation.
    return dynamics(x).full().flatten()

# TODO:
# integrate with solve_ivp
sol = solve_ivp(dynamics_scipy, t_span, x0, t_eval=t_grid)
X_ode45 = sol.y

# plot
fig, ax = plt.subplots()
ax.set_xlabel('time t')
ax.set_ylabel('state x')

ax.plot(t_grid, X_ode45[0,:], 'kx-', label='x1 ode45')
ax.plot(t_grid, X_ode45[1,:], 'ko-', label='x2 ode45')


# 2b) euler
h = .125
N_sim = int(Ts*N/h)
t_eu = np.linspace(0, Ts*N, N_sim+1)
X_eu = np.zeros((x0.size, N_sim+1))
X_eu[:,0] = x0
# TODO:
# integrate with one step euler
for i in range(1, N_sim+1):
    X_eu[:, i] = X_eu[:, i-1] + h * dynamics_scipy(t_eu[i-1], X_eu[:, i-1])
...

ax.plot(t_eu, X_eu[0,:], 'rx-', label='x1 euler')
ax.plot(t_eu, X_eu[1,:], 'ro-', label='x2 euler')

# 2b) rk4
X_rk4 = np.zeros((x0.size, N+1))
X_rk4[:,0] = x0
# TODO:
# integrate with one step RK4, which is the `rk4step` function you have implemented in `rk4step.py` file.
t_rk4 = np.linspace(0, Ts*N, N+1)
for i in range(1, N+1):
    k1 = dynamics_scipy(t_rk4[i-1], X_rk4[:, i-1])
    k2 = dynamics_scipy(t_rk4[i-1], X_rk4[:, i-1] + Ts/2 * k1)
    k3 = dynamics_scipy(t_rk4[i-1], X_rk4[:, i-1] + Ts/2 * k2)
    k4 = dynamics_scipy(t_rk4[i-1], X_rk4[:, i-1] + Ts * k3)
    X_rk4[:, i] = X_rk4[:, i-1] + Ts/6 * (k1 + 2*k2 + 2*k3 + k4)
...

ax.plot(t_grid, X_rk4[0,:], 'bs', fillstyle='none', label='x1 rk4')
ax.plot(t_grid, X_rk4[1,:], 'bo', fillstyle='none', label='x2 rk4')

# 2c) casadi
X_ca = np.zeros((x0.size, N+1))
X_ca[:,0] = x0
# TODO:
# integrate with one step RK4, but this time use a casadi function
x = ca.MX.sym('x', 2, 1)
f = ca.Function('f', [x], [dynamics(x)])
for i in range(1, N+1):
    X_ca[:, i] = rk4step(f, Ts, X_ca[:, i-1]).full().flatten()
...

print(f'max |X_rk4 - X_ca| = {np.max(np.abs(X_rk4 - X_ca)):.3e}')
print(f'max |X_ode45 - X_rk4| = {np.max(np.abs(X_ode45 - X_rk4)):.3e}')

ax.plot(t_grid, X_ca[0,:], 'g-', linewidth=2, label='x1 casadi')
ax.plot(t_grid, X_ca[1,:], 'g--', linewidth=2, label='x2 casadi')

# show the plot
ax.legend()
plt.show()
