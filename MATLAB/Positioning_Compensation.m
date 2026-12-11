clc; clear all; close all;

%% Load Data
load('Robot_Error_Data.mat', 'Q_test', 'E1_test', 'E2_test');
load('Geometric_Calibration_Results.mat', 'beta_nom', 'beta_cal1', 'beta_cal2');
load('MLP_Compensation_Results.mat', 'net1', 'net2', 'mu1', 'sigma1', 'mu2', 'sigma2');

%% Reference Robot Parameters
% [a1; a2; d1; d2]
beta_ref = [505; 396; deg2rad(1); deg2rad(-1.5)];

% Configuration-dependent error amplitude
A = deg2rad(2);

%% Compensation Parameters
maxIter = 25;
tol = 0.001;    % Position tolerance (mm)
N = size(Q_test, 1);

% Preserve the inverse kinematic solution branch
branch = sign(Q_test(:,2));
branch(branch == 0) = 1;

%% Desired Cartesian Positions
P_des = FK(Q_test, beta_nom, 0);

%% Verify Reference Model Consistency
% This is verification that the reference models match those that were used
% to generate the training data.
E1_check = FK(Q_test, beta_ref, 0) - P_des;
E2_check = FK(Q_test, beta_ref, A) - P_des;

assert(max(vecnorm(E1_check - E1_test, 2, 2)) < 1e-6, 'Case 1 reference model does not match training data.');
assert(max(vecnorm(E2_check - E2_test, 2, 2)) < 1e-6, 'Case 2 reference model does not match training data.');

%% Nominal Positions
Q_nom = IK(P_des, beta_nom, branch);

% Actual positions obtained using nominal commands
P_nom1 = FK(Q_nom, beta_ref, 0);
P_nom2 = FK(Q_nom, beta_ref, A);

%% Geometric Calibration Positions
Q_cal1 = IK(P_des, beta_cal1, branch);
Q_cal2 = IK(P_des, beta_cal2, branch);

% Actual positions obtained using calibrated commands
P_cal1 = FK(Q_cal1, beta_ref, 0);
P_cal2 = FK(Q_cal2, beta_ref, A);

%% MLP Positions
fprintf('Performing Case 1 MLP compensation...\n');
[Q_mlp1, iter1, residual1] = MLP_IK(P_des, Q_nom, beta_nom, net1, mu1, sigma1, branch, maxIter, tol);
fprintf('Performing Case 2 MLP compensation...\n');
[Q_mlp2, iter2, residual2] = MLP_IK(P_des, Q_nom, beta_nom, net2, mu2, sigma2, branch, maxIter, tol);

% Actual positions obtained using MLP commands
P_mlp1 = FK(Q_mlp1, beta_ref, 0);
P_mlp2 = FK(Q_mlp2, beta_ref, A);

%% Calculate Actual Positioning Errors
% Case 1
err_nom1 = vecnorm(P_nom1 - P_des, 2, 2);
err_cal1 = vecnorm(P_cal1 - P_des, 2, 2);
err_mlp1 = vecnorm(P_mlp1 - P_des, 2, 2);

% Case 2
err_nom2 = vecnorm(P_nom2 - P_des, 2, 2);
err_cal2 = vecnorm(P_cal2 - P_des, 2, 2);
err_mlp2 = vecnorm(P_mlp2 - P_des, 2, 2);

% Combine errors for comparison
errors1 = [err_nom1, err_cal1, err_mlp1];
errors2 = [err_nom2, err_cal2, err_mlp2];

%% Performance Metrics
methods = {'Nominal';'Geometric Calibration';'MLP Compensation'};

% Case 1
RMSE1 = sqrt(mean(errors1.^2, 1))';
Mean1 = mean(errors1, 1)';
Max1 = max(errors1, [], 1)';

Reduction1 = 100 * (1 - RMSE1/RMSE1(1));

Results1 = table(RMSE1, Mean1, Max1, Reduction1,'RowNames', methods, 'VariableNames', {'RMSE_mm', 'Mean_mm', 'Max_mm', 'RMSE_Reduction_pct'});

% Case 2
RMSE2 = sqrt(mean(errors2.^2, 1))';
Mean2 = mean(errors2, 1)';
Max2 = max(errors2, [], 1)';

Reduction2 = 100 * (1 - RMSE2/RMSE2(1));

Results2 = table(RMSE2, Mean2, Max2, Reduction2, 'RowNames', methods, 'VariableNames', {'RMSE_mm', 'Mean_mm', 'Max_mm', 'RMSE_Reduction_pct'});

%% Results Visualization
fprintf('\nCASE 1: GEOMETRIC ERROR\n');
disp(Results1);

fprintf('\nCASE 2: CONFIGURATION-DEPENDENT ERROR\n');
disp(Results2);

fprintf('\nMLP INVERSE KINEMATICS CONVERGENCE\n');

fprintf('Case 1 iterations: %d\n', iter1);
fprintf('Case 1 converged targets: %d/%d\n', sum(residual1 <= tol), N);

fprintf('Case 2 iterations: %d\n', iter2);
fprintf('Case 2 converged targets: %d/%d\n', sum(residual2 <= tol), N);

fprintf('Case 1 maximum predicted residual: %.6f mm\n', max(residual1));

fprintf('Case 2 maximum predicted residual: %.6f mm\n', max(residual2));

%% Identify Worst-Performing Configurations
[worstError1, idx1] = max(err_mlp1);
[worstError2, idx2] = max(err_mlp2);

fprintf('\nCASE 1: WORST MLP POSITIONING ERROR\n');
fprintf('Error: %.4f mm\n', worstError1);
fprintf('Nominal joint angles (deg):\n');
disp(rad2deg(Q_nom(idx1,:)));
fprintf('Compensated joint angles (deg):\n');
disp(rad2deg(Q_mlp1(idx1,:)));

fprintf('\nCASE 2: WORST MLP POSITIONING ERROR\n');
fprintf('Error: %.4f mm\n', worstError2);
fprintf('Nominal joint angles (deg):\n');
disp(rad2deg(Q_nom(idx2,:)));
fprintf('Compensated joint angles (deg):\n');
disp(rad2deg(Q_mlp2(idx2,:)));

%% Correlation Between Joint Limit Proximity and MLP Error
% Joint angle limits (verify against data generation)
t1_max = 180;
t2_max = 150;

% Convert nominal configurations to degrees
Q_deg = rad2deg(Q_nom);

% Normalized proximity to outer joint limits
% A value of 1 indicates the outer joint limit
prox1 = abs(Q_deg(:,1))/t1_max;
prox2 = abs(Q_deg(:,2))/t2_max;

% Pearson correlation coefficients
r11 = corr(prox1, err_mlp1);
r12 = corr(prox2, err_mlp1);

r21 = corr(prox1, err_mlp2);
r22 = corr(prox2, err_mlp2);

% Simultaneous proximity to both outer limits
prox_combined = prox1 .* prox2;

r_combined1 = corr(prox_combined, err_mlp1);
r_combined2 = corr(prox_combined, err_mlp2);

%% Display Correlation Results
Correlation = [
    r11, r12, r_combined1;
    r21, r22, r_combined2
];

Correlation_Results = array2table(Correlation, ...
    'VariableNames', {'Joint1', 'Joint2', 'Combined'}, ...
    'RowNames', {'Case1', 'Case2'});

disp(Correlation_Results);

%% Positioning RMSE Comparison
figure;
bar([RMSE1, RMSE2]);
set(gca, 'XTickLabel', methods);
ylabel('Positioning RMSE (mm)');
title('Positioning Compensation Performance');
legend('Case 1', 'Case 2', 'Location', 'best');
grid on;

%% Case 1 Position Error Distribution
figure;
hold on;
plot(sort(err_nom1), 'LineWidth', 1.5);
plot(sort(err_cal1), 'LineWidth', 1.5);
plot(sort(err_mlp1), 'LineWidth', 1.5);
xlabel('Sorted Sample Index');
ylabel('Positioning Error (mm)');
title('Case 1: Geometric Error');
legend(methods, 'Location', 'best');
grid on;
hold off;

%% Case 2 Position Error Distribution
figure;
hold on;
plot(sort(err_nom2), 'LineWidth', 1.5);
plot(sort(err_cal2), 'LineWidth', 1.5);
plot(sort(err_mlp2), 'LineWidth', 1.5);
xlabel('Sorted Sample Index');
ylabel('Positioning Error (mm)');
title('Case 2: Configuration-Dependent Error');
legend(methods, 'Location', 'best');
grid on;
hold off;

%% Positioning Error vs. Joint Angles
figure;
tiledlayout(2,2);

% Case 1 - Joint 1
nexttile;
scatter(rad2deg(Q_nom(:,1)), err_mlp1, 15, 'filled');
xlabel('\theta_1 (deg)');
ylabel('Positioning Error (mm)');
title('Case 1: Joint 1');
grid on;

% Case 1 - Joint 2
nexttile;
scatter(rad2deg(Q_nom(:,2)), err_mlp1, 15, 'filled');
xlabel('\theta_2 (deg)');
ylabel('Positioning Error (mm)');
title('Case 1: Joint 2');
grid on;

% Case 2 - Joint 1
nexttile;
scatter(rad2deg(Q_nom(:,1)), err_mlp2, 15, 'filled');
xlabel('\theta_1 (deg)');
ylabel('Positioning Error (mm)');
title('Case 2: Joint 1');
grid on;

% Case 2 - Joint 2
nexttile;
scatter(rad2deg(Q_nom(:,2)), err_mlp2, 15, 'filled');
xlabel('\theta_2 (deg)');
ylabel('Positioning Error (mm)');
title('Case 2: Joint 2');
grid on;

sgtitle('MLP Positioning Error vs. Joint Configuration');

%% Joint Configuration Space Error
figure;
tiledlayout(1,2);

nexttile;

scatter(rad2deg(Q_nom(:,1)), ...
        rad2deg(Q_nom(:,2)), ...
        30, err_mlp1, 'filled');

xlabel('\theta_1 (deg)');
ylabel('\theta_2 (deg)');
title('Case 1: MLP Compensation');

cb = colorbar;
cb.Label.String = 'Positioning Error (mm)';

grid on;

nexttile;

scatter(rad2deg(Q_nom(:,1)), ...
        rad2deg(Q_nom(:,2)), ...
        30, err_mlp2, 'filled');

xlabel('\theta_1 (deg)');
ylabel('\theta_2 (deg)');
title('Case 2: MLP Compensation');

cb = colorbar;
cb.Label.String = 'Positioning Error (mm)';

grid on;

sgtitle('Positioning Error Across Configuration Space');

%% Save Results
save('Positioning_Compensation_Results.mat', ...
    'P_des', ...
    'Q_nom', 'Q_cal1', 'Q_cal2', 'Q_mlp1', 'Q_mlp2', ...
    'P_nom1', 'P_cal1', 'P_mlp1', ...
    'P_nom2', 'P_cal2', 'P_mlp2', ...
    'errors1', 'errors2', ...
    'Results1', 'Results2', ...
    'iter1', 'iter2', 'residual1', 'residual2');

%% Local Function: Forward Kinematics
function P = FK(Q, beta, A)

    a1 = beta(1);
    a2 = beta(2);
    d1 = beta(3);
    d2 = beta(4);

    t1 = Q(:,1);
    t2 = Q(:,2);

    % Effective joint angles
    t1_eff = t1 + d1;
    t2_eff = t2 + d2 + A*sin(2*t1 + t2);

    x = a1*cos(t1_eff) + ...
        a2*cos(t1_eff + t2_eff);

    y = a1*sin(t1_eff) + ...
        a2*sin(t1_eff + t2_eff);

    P = [x, y];

end


%% Local Function: Analytical Inverse Kinematics

function Q = IK(P, beta, branch)

    a1 = beta(1);
    a2 = beta(2);
    d1 = beta(3);
    d2 = beta(4);

    x = P(:,1);
    y = P(:,2);

    c2 = (x.^2 + y.^2 - a1^2 - a2^2) ...
        / (2*a1*a2);

    % Verify that the target is reachable
    if any(abs(c2) > 1 + 1e-10)
        error('An inverse kinematic target is unreachable.');
    end

    % Prevent numerical round-off errors
    c2 = max(-1, min(1, c2));

    t2_eff = branch .* acos(c2);

    t1_eff = atan2(y, x) - atan2( ...
        a2*sin(t2_eff), ...
        a1 + a2*cos(t2_eff));

    % Account for geometric joint offsets
    t1 = t1_eff - d1;
    t2 = t2_eff - d2;

    % Keep joint 1 within [-pi, pi)
    t1 = mod(t1 + pi, 2*pi) - pi;

    Q = [t1, t2];

end


%% Local Function: MLP Error Prediction

function E = MLP_Error(Q, net, mu, sigma)

    % Apply the same input normalization used in training
    X = single(Q/pi);

    % Predict normalized positioning error
    Y = minibatchpredict(net, X);

    % Convert predictions back to millimeters
    E = double(Y).*sigma + mu;

end


%% Local Function: MLP Inverse Kinematics

function [Q, iter, residual] = MLP_IK( ...
    P_des, Q_init, beta_nom, net, ...
    mu, sigma, branch, maxIter, tol)

    Q = Q_init;
    iter = 0;

    for k = 1:maxIter

        % Predict the positioning error
        E_pred = MLP_Error(Q, net, mu, sigma);

        % Predict the actual end-effector position
        P_pred = FK(Q, beta_nom, 0) + E_pred;

        % Calculate predicted positioning residual
        residual = vecnorm(P_pred - P_des, 2, 2);

        % Identify targets that still require correction
        active = residual > tol;

        if ~any(active)
            break;
        end

        % Adjust the desired Cartesian position
        P_adjusted = P_des(active,:) - E_pred(active,:);

        % Recalculate commanded joint angles
        Q(active,:) = IK( ...
            P_adjusted, beta_nom, branch(active));

        iter = k;

    end

    % Evaluate final predicted positioning residual
    E_pred = MLP_Error(Q, net, mu, sigma);

    P_pred = FK(Q, beta_nom, 0) + E_pred;

    residual = vecnorm(P_pred - P_des, 2, 2);

end