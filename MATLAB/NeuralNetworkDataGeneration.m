clc; clear all; close all;

%% Data Generation Parameters
rng(42); %Makes sure that random number generation seed is the same for each run. Ensures consistency between runs.

N_train = 1000;
N_val = 200;
N_test = 500;

N = N_train + N_val + N_test;

%% Robot Parameters
% Nominal Robot
a1_nom = 500;
a2_nom = 400;

% Reference Robot
a1_ref = 505;
a2_ref = 396;
d1 = deg2rad(1);
d2 = deg2rad(-1.5);

% Configuration Dependent Error Amplitude
A = deg2rad(2);

%% Generating Random Joint Configs
t1 = deg2rad(-180 + 360*rand(N,1));
t2 = deg2rad(30 + 120*rand(N,1));

Q = [t1, t2];

%% Nominal End Effector Values
x_nom = a1_nom*cos(t1) + a2_nom*cos(t1+t2);
y_nom = a1_nom*sin(t1) + a2_nom*sin(t1+t2);

P_nom = [x_nom, y_nom];

%% Reference End Effector Values - Case 1
t1_ref = t1 + d1;
t2_ref = t2 + d2;

xr1 = a1_ref*cos(t1_ref) + a2_ref*cos(t1_ref+t2_ref);
yr1 = a1_ref*sin(t1_ref) + a2_ref*sin(t1_ref+t2_ref);

P_ref1 = [xr1, yr1];

% Positioning Error
E1 = P_ref1 - P_nom;

%% Reference End Effector Values - Case 2
t2_ref = t2_ref + A*sin(2*t1+t2);

xr2 = a1_ref*cos(t1_ref) + a2_ref*cos(t1_ref+t2_ref);
yr2 = a1_ref*sin(t1_ref) + a2_ref*sin(t1_ref+t2_ref);

P_ref2 = [xr2, yr2];

% Positioning Error
E2 = P_ref2 - P_nom;

%% Splitting Data Sets
idx_train = 1:N_train;
idx_val = (N_train + 1):(N_train + N_val);
idx_test = (N_train + N_val + 1):N;

% Joint Configurations
Q_train = Q(idx_train,:);
Q_val = Q(idx_val,:);
Q_test = Q(idx_test,:);

% Case 1 Position Errors
E1_train = E1(idx_train,:);
E1_val = E1(idx_val,:);
E1_test = E1(idx_test,:);

% Case 2 Position Errors
E2_train = E2(idx_train,:);
E2_val = E2(idx_val,:);
E2_test = E2(idx_test,:);

%% Data Visualization
% Distribution of Joint Configurations
figure;
scatter(rad2deg(Q_train(:,1)), rad2deg(Q_train(:,2)), 40, 'filled');
hold on;
scatter(rad2deg(Q_val(:,1)), rad2deg(Q_val(:,2)), 40, 'filled');
scatter(rad2deg(Q_test(:,1)), rad2deg(Q_test(:,2)), 40, 'filled');
xlabel('Joint 1 Angle (deg)');
ylabel('Joint 2 Angle (deg)');
title('Distribution of Joint Configurations');
legend('Training','Validation','Testing');
axis equal;
xlim([-180 180]);
ylim([0 180]);
grid on;

% Positioning Error Magnitude
E1_mag = sqrt(E1(:,1).^2 + E1(:,2).^2);
E2_mag = sqrt(E2(:,1).^2 + E2(:,2).^2);

figure;
scatter(rad2deg(t1), rad2deg(t2), 100, E1_mag, 'filled');
colorbar;
colormap turbo
clim([0, 30]);
xlabel('Joint 1 Angle (deg)');
ylabel('Joint 2 Angle (deg)');
title('Case 1 - Positioning Error (mm)');
axis equal;
grid on;

figure;
scatter(rad2deg(t1), rad2deg(t2), 100, E2_mag, 'filled');
colorbar;
colormap turbo
clim([0, 30]);
xlabel('Joint 1 Angle (deg)');
ylabel('Joint 2 Angle (deg)');
title('Case 2 - Positioning Error (mm)');
axis equal;
grid on;

%% Save Data
save('Robot_Error_Data.mat')