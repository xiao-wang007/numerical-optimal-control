import casadi as ca
from matplotlib import pyplot as plt
import numpy as np

from rk4step import rk4step


# for people who cannot see an interactive plot, uncomment the following lines
# import matplotlib
# if matplotlib.get_backend() == 'agg':
#     matplotlib.use('WebAgg')
# print(f'backend: {matplotlib.get_backend()}')


rho = 28
sigma = 10
beta = 8/3


def ode(x):
    # TODO:
    # replace ... with the correct expression
    return ca.vertcat(
        sigma * (x[1] - x[0]),
        x[0] * (rho - x[2]) - x[1],
        x[0] * x[1] - beta * x[2]
    )


# TODO:
# write a variable X to save the trajectory
# set the initial value
# integrate with the rk4step and ode
X = np.zeros((3, 501))
h = 0.01

X[:, 0] = np.array([1, 0, 0])
for i in range(1, X.shape[1]):
    X[:, i] = rk4step(ode, h, X[:, i-1]).full().flatten()
# plot the 3d graph
fig, ax = plt.subplots(subplot_kw={'projection': '3d'})
ax.plot(X[0,:], X[1,:], X[2,:])
plt.show()
