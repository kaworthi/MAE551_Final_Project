clc; clear all; close all;

%% Load Data
load("Robot_Error_Data.mat",'Q_train','E1_train','E2_train');
N = size(Q_train, 1);

t1 = Q_train(:,1);
t2 = Q_train(:,2);

%% Nominal Robot Parameters
a1 = 500;   % Length of link 1, mm
a2 = 400;   % Length of link 2, mm
d1 = 0;     % Joint 1 offset, rad
d2 = 0;     % Joint 2 offset, rad

beta_nom = [a1; a2; d1; d2];

%% Parameterized FK Model
FK = @(beta, t1, t2) [beta(1)*cos(t1 + beta(3)) + beta(2)*cos(t1 + beta(3) + t2 + beta(4)), beta(1)*sin(t1 + beta(3)) + beta(2)*sin(t1 + beta(3) + t2 + beta(4))];

%% Reference End Effector Positions
P_nom = FK(beta_nom, t1, t2);

P_ref1 = P_nom + E1_train;
P_ref2 = P_nom + E2_train;

%% Residual Functions
residual1 = @(beta) reshape(P_ref1 - FK(beta, t1, t2), [], 1);
residual2 = @(beta) reshape(P_ref2 - FK(beta, t1, t2), [], 1);

%% Optimization Settings
beta0 = beta_nom;

% Parameter Bounds
lb = [0; 0; -pi; -pi];
ub = [inf; inf; pi; pi];

options = optimoptions('lsqnonlin', 'Display', 'off', 'FunctionTolerance', 1e-12, 'StepTolerance', 1e-12);

%% Geometric Calibration
% Case 1: Just Geometric Errors
[beta_cal1, resnorm1, ~, exitflag1] = lsqnonlin(residual1, beta0, lb, ub, options);

% Case 2: Geometric Errors + Configuration-Dependent Error
[beta_cal2, resnorm2, ~, exitflag2] = lsqnonlin(residual2, beta0, lb, ub, options);

%% Calibrated Parameters
beta_display = [beta_nom, beta_cal1, beta_cal2];
beta_display(3:4,:) = rad2deg(beta_display(3:4,:));
Results = array2table(beta_display, 'VariableNames', {'Nominal', 'Case1', 'Case2'}, 'RowNames', {'a1_mm', 'a2_mm', 'd1_deg', 'd2_deg'});
disp('Calibrated Geometric Parameters:')
disp(Results)

%% Evaluating Training Residuals
P_cal1 = FK(beta_cal1, t1, t2);
P_cal2 = FK(beta_cal2, t1, t2);

% Euclidean positioning errors
error_nom1 = vecnorm(P_ref1 - P_nom, 2, 2);
error_nom2 = vecnorm(P_ref2 - P_nom, 2, 2);

error_cal1 = vecnorm(P_ref1 - P_cal1, 2, 2);
error_cal2 = vecnorm(P_ref2 - P_cal2, 2, 2);

% Root mean squared positioning error
RMSE_nom1 = sqrt(mean(error_nom1.^2));
RMSE_nom2 = sqrt(mean(error_nom2.^2));

RMSE_cal1 = sqrt(mean(error_cal1.^2));
RMSE_cal2 = sqrt(mean(error_cal2.^2));

RMSE_improv_cal1 = ((1-(RMSE_cal1/RMSE_nom1))*100);
RMSE_improv_cal2 = ((1-(RMSE_cal2/RMSE_nom2))*100);

fprintf('\nCase 1 Training Results:\n');
fprintf('Nominal RMSE: %.6f mm\n', RMSE_nom1);
fprintf('Nominal Mean Error: %.6f mm\n', mean(error_nom1));
fprintf('Nominal Max Error: %.6f mm\n', max(error_nom1));
fprintf('Calibrated RMSE: %.6f mm\n', RMSE_cal1);
fprintf('Calibrated Mean Error: %.6f mm\n', mean(error_cal1));
fprintf('Calibrated Max Error: %.6f mm\n', max(error_cal1));
fprintf('RMSE Percent Improvement: %.2f \n', RMSE_improv_cal1);
fprintf('Solver Exit Flag: %d\n', exitflag1);

fprintf('\nCase 2 Training Results:\n');
fprintf('Nominal RMSE: %.6f mm\n', RMSE_nom2);
fprintf('Nominal Mean Error: %.6f mm\n', mean(error_nom2));
fprintf('Nominal Max Error: %.6f mm\n', max(error_nom2));
fprintf('Calibrated RMSE: %.6f mm\n', RMSE_cal2);
fprintf('Calibrated Mean Error: %.6f mm\n', mean(error_cal2));
fprintf('Calibrated Max Error: %.6f mm\n', max(error_cal2));
fprintf('RMSE Percent Improvement: %.2f \n', RMSE_improv_cal2);
fprintf('Solver Exit Flag: %d\n', exitflag2);

if exitflag1 <= 0 || exitflag2 <= 0
    warning('Calibration solver did not report successful termination.');
end

%% Visualization of Residuals
figure;
plot(error_nom1, 'LineWidth', 2);
hold on;
plot(error_cal1, 'LineWidth', 2);
grid on;
xlabel('Training Sample');
ylabel('Positioning Error (mm)');
ylim([-1, 15]);
title('Case 1: Geometric Calibration');
legend('Nominal', 'Calibrated');

figure;
plot(error_nom2, 'LineWidth', 2);
hold on;
plot(error_cal2, 'LineWidth', 2);
grid on;
xlabel('Training Sample');
ylabel('Positioning Error (mm)');
ylim([-1, 30]);
title('Case 2: Geometric Calibration');
legend('Nominal', 'Calibrated');

%% 11. Save Calibrated Parameters
save('Geometric_Calibration_Results.mat', 'beta_nom', 'beta_cal1', 'beta_cal2', 'RMSE_nom1', 'RMSE_nom2', 'RMSE_cal1', 'RMSE_cal2', 'exitflag1', 'exitflag2');