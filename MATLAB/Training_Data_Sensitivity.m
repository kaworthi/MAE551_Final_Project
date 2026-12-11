clc; clear; close all;

%% Load Data
load('Robot_Error_Data.mat');

%% 1. Study Parameters

N_train_list = [50 100 250 500 1000];
N_sizes = length(N_train_list);

beta_nom = [500; 400; 0; 0];
beta_ref = [505; 396; deg2rad(1); deg2rad(-1.5)];

A = [0, deg2rad(2)];

maxIter = 25;
tol = 0.001;

%% 2. Prepare Fixed Testing Data

P_des = FK(Q_test, beta_nom, 0);

branch = sign(Q_test(:,2));

E_train_all = {E1_train, E2_train};
E_val_all   = {E1_val, E2_val};
E_test_all  = {E1_test, E2_test};

X_val  = Q_val/pi;
X_test = Q_test/pi;

%% 3. Initialize Results

Nominal_RMSE = zeros(N_sizes,2);

Cal_Pred_RMSE = zeros(N_sizes,2);
MLP_Pred_RMSE = zeros(N_sizes,2);

Cal_Pos_RMSE = zeros(N_sizes,2);
MLP_Pos_RMSE = zeros(N_sizes,2);

Cal_Pos_Mean = zeros(N_sizes,2);
MLP_Pos_Mean = zeros(N_sizes,2);

Cal_Pos_Max = zeros(N_sizes,2);
MLP_Pos_Max = zeros(N_sizes,2);

Cal_Reduction = zeros(N_sizes,2);
MLP_Reduction = zeros(N_sizes,2);

MLP_Converged = zeros(N_sizes,2);
Training_Time = zeros(N_sizes,2);

%% 4. Geometric Calibration Settings

lb = [0; 0; -pi; -pi];
ub = [Inf; Inf; pi; pi];

cal_options = optimoptions('lsqnonlin', ...
    'Display','off');

%% 5. Training Dataset Sensitivity Study

for k = 1:N_sizes

    N = N_train_list(k);

    % Select nested training subset
    Q_sub = Q_train(1:N,:);
    X_sub = Q_sub/pi;

    P_nom_sub = FK(Q_sub,beta_nom,0);

    for c = 1:2

        fprintf('\nCase %d | Training samples: %d\n',c,N);

        %% Select Error Case

        E_sub = E_train_all{c}(1:N,:);
        E_val = E_val_all{c};
        E_test = E_test_all{c};

        P_ref_sub = P_nom_sub + E_sub;
        P_ref_test = P_des + E_test;

        Nominal_RMSE(k,c) = RMSE(E_test);

        %% Geometric Calibration

        residual = @(beta) reshape( ...
            P_ref_sub - FK(Q_sub,beta,0),[],1);

        beta_cal = lsqnonlin(residual, ...
            beta_nom,lb,ub,cal_options);

        % Forward-model prediction error
        P_cal_pred = FK(Q_test,beta_cal,0);

        Cal_Pred_RMSE(k,c) = RMSE( ...
            P_ref_test - P_cal_pred);

        %% Standardize MLP Outputs

        mu = mean(E_sub,1);
        sigma = std(E_sub,0,1);

        Y_sub = (E_sub-mu)./sigma;
        Y_val = (E_val-mu)./sigma;

        %% Define MLP

        rng(42);

        layers = [
            featureInputLayer(2,'Normalization','none')
            fullyConnectedLayer(32)
            tanhLayer
            fullyConnectedLayer(32)
            tanhLayer
            fullyConnectedLayer(2)
        ];

        %% Train MLP

        options = trainingOptions('adam', ...
            'InitialLearnRate',0.001, ...
            'MaxEpochs',2000, ...
            'MiniBatchSize',32, ...
            'L2Regularization',1e-4, ...
            'Shuffle','every-epoch', ...
            'ValidationData',{X_val,Y_val}, ...
            'ValidationFrequency',max(1,ceil(N/32)), ...
            'ValidationPatience',20, ...
            'OutputNetwork','best-validation', ...
            'ExecutionEnvironment','cpu', ...
            'Plots','none', ...
            'Verbose',false);

        tic;

        net = trainnet(X_sub,Y_sub,layers,'mse',options);

        Training_Time(k,c) = toc;

        %% MLP Forward-Model Prediction Error

        E_pred = minibatchpredict(net,X_test);

        E_pred = double(E_pred).*sigma + mu;

        P_mlp_pred = P_des + E_pred;

        MLP_Pred_RMSE(k,c) = RMSE( ...
            P_ref_test - P_mlp_pred);

        %% Geometric Positioning Compensation

        Q_cal = IK(P_des,beta_cal,branch);

        P_cal_actual = FK(Q_cal,beta_ref,A(c));

        e_cal = P_des - P_cal_actual;

        %% MLP Positioning Compensation

        [Q_mlp,converged] = MLP_IK( ...
            P_des,Q_test,beta_nom,branch, ...
            net,mu,sigma,maxIter,tol);

        P_mlp_actual = FK(Q_mlp,beta_ref,A(c));

        e_mlp = P_des - P_mlp_actual;

        %% Calculate Positioning Metrics

        Cal_Pos_RMSE(k,c) = RMSE(e_cal);
        MLP_Pos_RMSE(k,c) = RMSE(e_mlp);

        Cal_Pos_Mean(k,c) = mean(vecnorm(e_cal,2,2));
        MLP_Pos_Mean(k,c) = mean(vecnorm(e_mlp,2,2));

        Cal_Pos_Max(k,c) = max(vecnorm(e_cal,2,2));
        MLP_Pos_Max(k,c) = max(vecnorm(e_mlp,2,2));

        Cal_Reduction(k,c) = 100*(1 - ...
            Cal_Pos_RMSE(k,c)/Nominal_RMSE(k,c));

        MLP_Reduction(k,c) = 100*(1 - ...
            MLP_Pos_RMSE(k,c)/Nominal_RMSE(k,c));

        MLP_Converged(k,c) = sum(converged);

        fprintf('Calibration positioning RMSE: %.4f mm\n', ...
            Cal_Pos_RMSE(k,c));

        fprintf('MLP prediction RMSE: %.4f mm\n', ...
            MLP_Pred_RMSE(k,c));

        fprintf('MLP positioning RMSE: %.4f mm\n', ...
            MLP_Pos_RMSE(k,c));

        fprintf('Converged: %d/%d\n', ...
            MLP_Converged(k,c),size(Q_test,1));

    end
end

%% 6. Display Results

for c = 1:2

    fprintf('\nCASE %d: FORWARD-MODEL PREDICTION\n',c);

    Prediction_Results = table( ...
        N_train_list', ...
        Nominal_RMSE(:,c), ...
        Cal_Pred_RMSE(:,c), ...
        MLP_Pred_RMSE(:,c), ...
        'VariableNames',{'N_train','Nominal_RMSE_mm', ...
        'Cal_RMSE_mm','MLP_RMSE_mm'});

    disp(Prediction_Results);

    fprintf('\nCASE %d: POSITIONING COMPENSATION\n',c);

    Positioning_Results = table( ...
        N_train_list', ...
        Nominal_RMSE(:,c), ...
        Cal_Pos_RMSE(:,c), ...
        MLP_Pos_RMSE(:,c), ...
        Cal_Pos_Max(:,c), ...
        MLP_Pos_Max(:,c), ...
        MLP_Reduction(:,c), ...
        MLP_Converged(:,c), ...
        Training_Time(:,c), ...
        'VariableNames',{'N_train','Nominal_RMSE_mm', ...
        'Cal_RMSE_mm','MLP_RMSE_mm', ...
        'Cal_Max_mm','MLP_Max_mm', ...
        'MLP_Reduction_pct','Converged','Training_sec'});

    disp(Positioning_Results);

end

%% 7. Plot Forward-Model Prediction RMSE

for c = 1:2

    figure;
    hold on; grid on;

    plot(N_train_list,Nominal_RMSE(:,c),'k--', ...
        'LineWidth',1.5);

    plot(N_train_list,Cal_Pred_RMSE(:,c),'bs-', ...
        'LineWidth',1.5,'MarkerSize',7);

    plot(N_train_list,MLP_Pred_RMSE(:,c),'ro-', ...
        'LineWidth',1.5,'MarkerSize',7);

    xlabel('Number of Training Samples');
    ylabel('Prediction RMSE (mm)');

    title(sprintf('Case %d: Forward-Model Prediction',c));

    legend('Nominal','Geometric Calibration','MLP', ...
        'Location','best');

    xticks(N_train_list);

end

%% 8. Plot Positioning Compensation RMSE

for c = 1:2

    figure;
    hold on; grid on;

    plot(N_train_list,Nominal_RMSE(:,c),'k--', ...
        'LineWidth',1.5);

    plot(N_train_list,Cal_Pos_RMSE(:,c),'bs-', ...
        'LineWidth',1.5,'MarkerSize',7);

    plot(N_train_list,MLP_Pos_RMSE(:,c),'ro-', ...
        'LineWidth',1.5,'MarkerSize',7);

    xlabel('Number of Training Samples');
    ylabel('Positioning RMSE (mm)');

    title(sprintf('Case %d: Positioning Compensation',c));

    legend('Nominal','Geometric Calibration','MLP', ...
        'Location','best');

    xticks(N_train_list);

end

%% 9. Plot MLP Positioning RMSE
figure;
hold on; grid on;

semilogy(N_train_list,MLP_Pos_RMSE(:,1),'bo-', ...
    'LineWidth',1.5,'MarkerSize',7);

semilogy(N_train_list,MLP_Pos_RMSE(:,2),'rs-', ...
    'LineWidth',1.5,'MarkerSize',7);

xlabel('Number of Training Samples');
ylabel('Positioning RMSE (mm)');
title('MLP Training Dataset Size Sensitivity');

legend('Case 1','Case 2','Location','best');

xticks(N_train_list);
set(gca,'YScale','log');

%% 10. Save Results

save('Training_Data_Sensitivity_Results.mat', ...
    'N_train_list','Nominal_RMSE', ...
    'Cal_Pred_RMSE','MLP_Pred_RMSE', ...
    'Cal_Pos_RMSE','MLP_Pos_RMSE', ...
    'Cal_Pos_Mean','MLP_Pos_Mean', ...
    'Cal_Pos_Max','MLP_Pos_Max', ...
    'Cal_Reduction','MLP_Reduction', ...
    'MLP_Converged','Training_Time');

%% Local Functions

function P = FK(Q,beta,A)

    a1 = beta(1);
    a2 = beta(2);
    d1 = beta(3);
    d2 = beta(4);

    t1 = Q(:,1);
    t2 = Q(:,2);

    t1_eff = t1 + d1;

    t2_eff = t2 + d2 + A*sin(2*t1+t2);

    x = a1*cos(t1_eff) + a2*cos(t1_eff+t2_eff);
    y = a1*sin(t1_eff) + a2*sin(t1_eff+t2_eff);

    P = [x,y];

end

function Q = IK(P,beta,branch)

    a1 = beta(1);
    a2 = beta(2);
    d1 = beta(3);
    d2 = beta(4);

    x = P(:,1);
    y = P(:,2);

    c2 = (x.^2+y.^2-a1^2-a2^2)/(2*a1*a2);

    c2 = max(-1,min(1,c2));

    t2_eff = branch.*acos(c2);

    t1_eff = atan2(y,x) - atan2( ...
        a2*sin(t2_eff),a1+a2*cos(t2_eff));

    t1 = t1_eff-d1;
    t2 = t2_eff-d2;

    t1 = mod(t1+pi,2*pi)-pi;

    Q = [t1,t2];

end

function E = MLP_Error(Q,net,mu,sigma)

    E = minibatchpredict(net,Q/pi);

    E = double(E).*sigma + mu;

end

function [Q,converged] = MLP_IK( ...
    P_des,Q_init,beta_nom,branch, ...
    net,mu,sigma,maxIter,tol)

    Q = Q_init;

    for i = 1:maxIter

        E_pred = MLP_Error(Q,net,mu,sigma);

        P_pred = FK(Q,beta_nom,0) + E_pred;

        error = vecnorm(P_des-P_pred,2,2);

        active = error > tol;

        if ~any(active)
            break;
        end

        P_adjusted = P_des-E_pred;

        Q(active,:) = IK(P_adjusted(active,:), ...
            beta_nom,branch(active));

    end

    E_pred = MLP_Error(Q,net,mu,sigma);

    P_pred = FK(Q,beta_nom,0)+E_pred;

    converged = vecnorm(P_des-P_pred,2,2) <= tol;

end

function value = RMSE(E)

    value = sqrt(mean(sum(E.^2,2)));

end
