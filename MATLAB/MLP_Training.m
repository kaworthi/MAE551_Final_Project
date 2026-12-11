clc; clear all; close all;

%% Load Data
load('Robot_Error_Data.mat', 'Q_train', 'Q_val', 'Q_test', 'E1_train', 'E1_val', 'E1_test', 'E2_train', 'E2_val', 'E2_test');
load('Geometric_Calibration_Results.mat', 'beta_nom', 'beta_cal1', 'beta_cal2');
rng(42);

%% Data Normalization
% Input Data
% Joint angles are in radians, normalizing by pi will place them in the
% range [-1, 1].

X_train = Q_train/pi;
X_val   = Q_val/pi;
X_test  = Q_test/pi;

% Output Data
% Case 1
mu1 = mean(E1_train,1);
sigma1 = std(E1_train,0,1);

Y1_train = (E1_train - mu1)./sigma1;
Y1_val   = (E1_val - mu1)./sigma1;

% Case 2
mu2 = mean(E2_train,1);
sigma2 = std(E2_train,0,1);

Y2_train = (E2_train - mu2)./sigma2;
Y2_val   = (E2_val - mu2)./sigma2;

%% MLP Architecture
layers = [
    featureInputLayer(2, ...
        'Normalization','none', ...
        'Name','Input')

    fullyConnectedLayer(32, ...
        'WeightsInitializer','glorot', ...
        'BiasInitializer','zeros', ...
        'Name','Hidden1')

    tanhLayer('Name','Tanh1')

    fullyConnectedLayer(32, ...
        'WeightsInitializer','glorot', ...
        'BiasInitializer','zeros', ...
        'Name','Hidden2')

    tanhLayer('Name','Tanh2')

    fullyConnectedLayer(2, ...
        'WeightsInitializer','glorot', ...
        'BiasInitializer','zeros', ...
        'Name','Output')
];

%% Training Hyperparameters
learningRate = 0.001;
maxEpochs = 2000;
miniBatchSize = 32;
L2 = 1e-4;
patience = 20;

% Validation rate approximately once per epoch
valFrequency = max(1,floor(size(X_train,1)/miniBatchSize));

% Case 1 Training Options
options1 = trainingOptions('adam', ...
    'InitialLearnRate',learningRate, ...
    'MaxEpochs',maxEpochs, ...
    'MiniBatchSize',miniBatchSize, ...
    'L2Regularization',L2, ...
    'Shuffle','every-epoch', ...
    'ValidationData',{X_val,Y1_val}, ...
    'ValidationFrequency',valFrequency, ...
    'ValidationPatience',patience, ...
    'OutputNetwork','best-validation', ...
    'ExecutionEnvironment','cpu', ...
    'Plots','training-progress', ...
    'Verbose',false);

% Case 2 Training Options
options2 = options1;
options2.ValidationData = {X_val,Y2_val};

%% Train MLP for Case 1
disp('Training Case 1 MLP...');
rng(42);
[net1,info1] = trainnet(X_train,Y1_train,layers,'mse',options1);

%% Train MLP for Case 2
disp('Training Case 2 MLP...');
rng(42);
[net2,info2] = trainnet(X_train,Y2_train,layers,'mse',options2);

%% Error Prediction on Test Data
Y1_pred = minibatchpredict(net1,X_test, 'ExecutionEnvironment','cpu');
Y2_pred = minibatchpredict(net2,X_test, 'ExecutionEnvironment','cpu');

% Denormalize Predictions
E1_pred = double(Y1_pred).*sigma1 + mu1;
E2_pred = double(Y2_pred).*sigma2 + mu2;

%% Forward Kinematics
%{
beta = [a1; a2; d1; d2]
a1, a2: link lengths (mm)
d1, d2: joint angle offsets (rad)
%}

FK = @(Q,beta) [beta(1)*cos(Q(:,1) + beta(3)) + beta(2)*cos(Q(:,1) + beta(3) + Q(:,2) + beta(4)), beta(1)*sin(Q(:,1) + beta(3)) + beta(2)*sin(Q(:,1) + beta(3) + Q(:,2) + beta(4))];

%% Compute End Effector Positions
% Nominal robot end effector positions
P_nom = FK(Q_test,beta_nom);

% Reference robot end effector positions
P_ref1 = P_nom + E1_test;
P_ref2 = P_nom + E2_test;

% Geometrically calibrated end effector positions
P_cal1 = FK(Q_test,beta_cal1);
P_cal2 = FK(Q_test,beta_cal2);

% MLP-corrected end effector positions
P_mlp1 = P_nom + E1_pred;
P_mlp2 = P_nom + E2_pred;

%% Residual Positioning Errors
% Case 1
R_nom1 = P_ref1 - P_nom;
R_cal1 = P_ref1 - P_cal1;
R_mlp1 = P_ref1 - P_mlp1;

% Case 2
R_nom2 = P_ref2 - P_nom;
R_cal2 = P_ref2 - P_cal2;
R_mlp2 = P_ref2 - P_mlp2;

% Euclidean error magnitudes for each configuration
err_nom1 = vecnorm(R_nom1,2,2);
err_cal1 = vecnorm(R_cal1,2,2);
err_mlp1 = vecnorm(R_mlp1,2,2);

err_nom2 = vecnorm(R_nom2,2,2);
err_cal2 = vecnorm(R_cal2,2,2);
err_mlp2 = vecnorm(R_mlp2,2,2);

%% Performance Metrics
%{
Each column corresponds to a different method.
Column 1: Nominal
Column 2: Geometric Calibration
Column 3: MLP Compensation
%}

Errors1 = [err_nom1,err_cal1,err_mlp1];
Errors2 = [err_nom2,err_cal2,err_mlp2];

% Root mean squared Euclidean error
RMSE1 = sqrt(mean(Errors1.^2,1));
RMSE2 = sqrt(mean(Errors2.^2,1));

% Mean Euclidean error
Mean1 = mean(Errors1,1);
Mean2 = mean(Errors2,1);

% Maximum Euclidean error
Max1 = max(Errors1,[],1);
Max2 = max(Errors2,[],1);

% Percentage reduction relative to nominal model
Reduction1 = 100*(1 - RMSE1/RMSE1(1));
Reduction2 = 100*(1 - RMSE2/RMSE2(1));


%% Results
Methods = {'Nominal'; 'Geometric Calibration'; 'MLP Compensation'};

Results1 = table(RMSE1',Mean1',Max1',Reduction1', 'VariableNames',{'RMSE_mm','Mean_mm','Max_mm', 'RMSE_Reduction_pct'}, 'RowNames',Methods);
Results2 = table(RMSE2',Mean2',Max2',Reduction2', 'VariableNames',{'RMSE_mm','Mean_mm','Max_mm', 'RMSE_Reduction_pct'}, 'RowNames',Methods);

fprintf('\nCASE 1: GEOMETRIC ERROR\n');
disp(Results1);

fprintf('\nCASE 2: GEOMETRIC AND CONFIGURATION-DEPENDENT ERROR\n');
disp(Results2);


%% Case 1 Training and Validation Loss
figure('Name','Case 1 Learning Curve');
semilogy(info1.TrainingHistory.Iteration, info1.TrainingHistory.Loss,'b');
hold on;
semilogy(info1.ValidationHistory.Iteration, info1.ValidationHistory.Loss,'r','LineWidth',1.5);
grid on;
xlabel('Iteration');
ylabel('Normalized Loss');
title('Case 1: MLP Training and Validation Loss');
legend('Training Loss','Validation Loss');

%% Case 2 Training and Validation Loss
figure('Name','Case 2 Learning Curve');
semilogy(info2.TrainingHistory.Iteration, info2.TrainingHistory.Loss,'b');
hold on;
semilogy(info2.ValidationHistory.Iteration, info2.ValidationHistory.Loss,'r','LineWidth',1.5);
grid on;
xlabel('Iteration');
ylabel('Normalized Loss');
title('Case 2: MLP Training and Validation Loss');
legend('Training Loss','Validation Loss');

%% RMSE Comparison
figure('Name','RMSE Comparison');
bar([RMSE1;RMSE2]);
grid on;
xticklabels({'Case 1','Case 2'});
ylabel('RMSE (mm)');
title('Comparison of Positioning Error Models');
legend('Nominal', 'Geometric Calibration', 'MLP Compensation', 'Location','best');

%% Case 1 Test Errors
figure('Name','Case 1 Residual Errors');
plot(err_nom1,'Color',[0.6 0.6 0.6]);
hold on;
plot(err_cal1,'b','LineWidth',1);
plot(err_mlp1,'r','LineWidth',1);
grid on;
xlabel('Test Configuration');
ylabel('Residual Error Magnitude (mm)');
title('Case 1: Test Dataset Residual Errors');
legend('Nominal', 'Geometric Calibration', 'MLP Compensation');

%% Case 2 Test Errors
figure('Name','Case 2 Residual Errors');
plot(err_nom2,'Color',[0.6 0.6 0.6]);
hold on;
plot(err_cal2,'b','LineWidth',1);
plot(err_mlp2,'r','LineWidth',1);
grid on;
xlabel('Test Configuration');
ylabel('Residual Error Magnitude (mm)');
title('Case 2: Test Dataset Residual Errors');
legend('Nominal', 'Geometric Calibration', 'MLP Compensation');

%% Predicted vs. Actual Errors Plot
Actual = {E1_test,E2_test};
Predicted = {E1_pred,E2_pred};
Components = {'X','Y'};

for c = 1:2
    figure('Name',sprintf('Case %d Error Prediction',c));
    for j = 1:2

        subplot(1,2,j);

        scatter(Actual{c}(:,j),Predicted{c}(:,j),15,'filled');
        hold on;

        limits = [min([Actual{c}(:,j);Predicted{c}(:,j)]), max([Actual{c}(:,j);Predicted{c}(:,j)])];

        plot(limits,limits,'k--','LineWidth',1.5);

        grid on;
        axis equal;
        xlim(limits);
        ylim(limits);

        xlabel('Actual Error (mm)');
        ylabel('Predicted Error (mm)');

        title(sprintf('Case %d: %s Error',c,Components{j}));
    end
end


%% 20. Save Trained Networks and Results

save('MLP_Compensation_Results.mat', ...
    'net1','net2', ...
    'mu1','sigma1','mu2','sigma2', ...
    'info1','info2', ...
    'E1_pred','E2_pred', ...
    'Results1','Results2', ...
    'Errors1','Errors2', ...
    'RMSE1','RMSE2');

disp('MLP training and evaluation complete.');

%% 21. Identify Worst Performing Configurations

[maxErr1,idx1] = max(err_mlp1);
[maxErr2,idx2] = max(err_mlp2);

fprintf('\nCase 1 Worst Configuration:\n');
fprintf('Theta 1: %.2f deg\n',rad2deg(Q_test(idx1,1)));
fprintf('Theta 2: %.2f deg\n',rad2deg(Q_test(idx1,2)));
fprintf('Error: %.4f mm\n',maxErr1);

fprintf('\nCase 2 Worst Configuration:\n');
fprintf('Theta 1: %.2f deg\n',rad2deg(Q_test(idx2,1)));
fprintf('Theta 2: %.2f deg\n',rad2deg(Q_test(idx2,2)));
fprintf('Error: %.4f mm\n',maxErr2);


%% 22. Case 1 Configuration Space Error

figure('Name','Case 1 Configuration Space Error');

scatter(rad2deg(Q_test(:,1)), ...
        rad2deg(Q_test(:,2)), ...
        30,err_mlp1,'filled');

colorbar;
colormap(turbo);
grid on;

xlabel('\theta_1 (deg)');
ylabel('\theta_2 (deg)');
title('Case 1: MLP Residual Error (mm)');


%% 23. Case 2 Configuration Space Error

figure('Name','Case 2 Configuration Space Error');

scatter(rad2deg(Q_test(:,1)), ...
        rad2deg(Q_test(:,2)), ...
        30,err_mlp2,'filled');

colorbar;
colormap(turbo);
grid on;

xlabel('\theta_1 (deg)');
ylabel('\theta_2 (deg)');
title('Case 2: MLP Residual Error (mm)');


%% 24. Additional Error Statistics

fprintf('\nCase 1 Error Percentiles (mm):\n');
disp(prctile(err_mlp1,[50 90 95 99]));

fprintf('\nCase 2 Error Percentiles (mm):\n');
disp(prctile(err_mlp2,[50 90 95 99]));