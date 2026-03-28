clc; clear; close all;

rho = 28;
sigma = 10;
beta = 8/3;

% TODO
% replace NaN with the expression
ode = @(x) [
    NaN; 
    NaN;
    NaN
];


% TODO:
% write a variable X to save the trajectory
% set the initial value
% integrate with the rk4step and ode
...

% plot the 3d graph
figure(1); clf; hold on;
plot3( X(1,:), X(2,:), X(3,:) )
