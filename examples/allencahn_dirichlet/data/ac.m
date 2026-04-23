clear; close all; clc;

% Parameters
xmin = -1; xmax=1;
L = 1;                      % Half-length of domain
T = 1;                      % Final time
Nx = 1042;                   % Number of spatial points
Nt = 601;                  % Number of time steps
dx = 2*L / (Nx - 1);        % Spatial step
dt = T / Nt;                % Time step
x = linspace(-L, L, Nx)';   % Spatial grid
tspan = linspace(0,1,Nt);

% Coefficients
epsilon = 0.001;            % Diffusion coefficient
r = epsilon * dt / dx^2;

% Initial condition: small perturbation around u = 0
%u = 0.1 * randn(Nx, 1);
%u = -2 * sin(2*pi * x);
%u = 2 * sin(1*pi * x).*sin(2*pi*x);
%u = -2 * sin(2*pi * x).*cos(1*pi*x);
%u = -2*sin(2*pi*x).* (5*exp(-20*(x - 0.3).^2 ) - 4*exp(-5*(x + 0.5).^2 ));
%u = -2 .* sin(4 * pi * x) .* ( 1 * exp(-3 * (x - 0.3).^2) );
%u = -2 .* sin(4 * pi * x) .* ( 1 * exp(-3 * (x - 0.3).^2) ).* ( 1 * exp(-1 * (x + 0.75).^2) ) ;
%u = -2 .* sin(2 * pi * x) .* ( 1 * exp(-3 * (x - 0.3).^2) );
u = -2 .* sin(2 * pi * x) .* (( 2*exp(-8*(x - 0.5).^2) ) - ( 1*exp(-5*(x + 0.5).^2)) ) ;

% Boundary conditions (Dirichlet)
u(1) = 0.0;
u(end) = 0.0;

% Precompute matrix for diffusion (implicit part)
e = ones(Nx,1);
A = spdiags([e -2*e e], -1:1, Nx, Nx);
A = A * r;
I = speye(Nx);
L_mat = I - A;

% Fix boundaries in matrix
L_mat(1,:) = 0; L_mat(1,1) = 1;
L_mat(end,:) = 0; L_mat(end,end) = 1;

% Allocate memory
ic     = zeros(1, Nx);
output = zeros(1, Nt, Nx);

% Store initial condition
%u0eval  = u0(x);
ic(1,:) = u;

% Time stepping (semi-implicit)
for n = 1:Nt
    % Save outputs over time
    output(1,n,:) = u;

    % Nonlinear reaction term (explicit)
    f = -5*u.^3 + 5*u;
    
    % Explicit reaction + implicit diffusion
    rhs = u + dt * f;
    
    % Apply Dirichlet BCs
    rhs(1) = 0;
    rhs(end) = 0;
    
    % Solve linear system
    u = L_mat \ rhs;
    
    
end 

% Save to file
save('allencahn_chebfun_0.mat', 'ic', 'output', 'tspan', 'x', 'xmin', 'xmax', 'epsilon')
