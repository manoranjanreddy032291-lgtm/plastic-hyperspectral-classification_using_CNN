function expTable = task6_run_experiments(trainImds, valImds, settings, resultsDir, modelDir, plotsDir)
% TASK6_RUN_EXPERIMENTS Executes controlled ablation studies across network depth,
% dropout regularization, and learning rates, logging metrics and saving comparison plots.

    codeDir    = fileparts(mfilename('fullpath'));
    if isempty(codeDir), codeDir = pwd; end
    projectDir = fileparts(codeDir);

    if nargin < 4 || isempty(resultsDir), resultsDir = fullfile(projectDir, 'Results'); end
    if nargin < 5 || isempty(modelDir),   modelDir   = fullfile(projectDir, 'Model');   end
    if nargin < 6 || isempty(plotsDir),   plotsDir   = fullfile(resultsDir, 'Plots');   end

    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
    if ~exist(modelDir, 'dir'),   mkdir(modelDir);   end
    if ~exist(plotsDir, 'dir'),   mkdir(plotsDir);   end
    addpath(codeDir);

    if nargin < 1 || isempty(trainImds) || nargin < 2 || isempty(valImds)
        dsFile = fullfile(resultsDir, 'task4_datastores.mat');
        if ~isfile(dsFile)
            error('task6_run_experiments:MissingDatastore', 'task4_datastores.mat not found. Run Task 4 first.');
        end
        loaded = load(dsFile);
        trainImds = loaded.trainImds;
        valImds   = loaded.valImds;
    end

    if nargin < 3 || isempty(settings)
        settingsFile = fullfile(modelDir, 'preprocessing_settings.mat');
        if ~isfile(settingsFile)
            error('task6_run_experiments:MissingSettings', 'preprocessing_settings.mat not found. Run Task 3 first.');
        end
        loaded = load(settingsFile);
        settings = loaded.settings;
    end

    clear loadAndPadCube;
    trainImds.ReadFcn = @(f) loadAndPadCube(f);
    valImds.ReadFcn   = @(f) loadAndPadCube(f);

    classNames = settings.classNames;
    if iscell(classNames), classNames = string(classNames); end
    numClasses = numel(classNames);

    inputSize = [settings.targetHeight, settings.targetWidth, numel(settings.selectedBands)];

    % 5 controlled ablation configurations:
    % 1. Baseline: 3 conv blocks, dropout 0.3, LR 0.001
    % 2. Modified Depth: 2 conv blocks, dropout 0.3, LR 0.001 (factor: network depth)
    % 3. Modified Regularization: 3 conv blocks, dropout 0.5, LR 0.001 (factor: dropout)
    % 4. High Learning Rate: 3 conv blocks, dropout 0.3, LR 0.010 (factor: learning rate)
    % 5. Low Learning Rate: 3 conv blocks, dropout 0.3, LR 0.0001 (factor: learning rate)
    configs = {
        'Baseline: 3 blocks, dropout 0.3',  3, 0.3, 0.0010;
        'Modified: 2 blocks, dropout 0.3',  2, 0.3, 0.0010;
        'Modified: 3 blocks, dropout 0.5',  3, 0.5, 0.0010;
        'LearningRate: High (0.01)',        3, 0.3, 0.0100;
        'LearningRate: Low (0.0001)',       3, 0.3, 0.0001
    };

    numExp       = size(configs, 1);
    ConfigName   = strings(numExp, 1);
    ConvBlocks   = zeros(numExp, 1);
    DropoutRate  = zeros(numExp, 1);
    LearningRate = zeros(numExp, 1);
    TrainAcc     = zeros(numExp, 1);
    ValAcc       = zeros(numExp, 1);
    MeanClassAcc = zeros(numExp, 1);
    MacroPrec    = zeros(numExp, 1);
    MacroF1      = zeros(numExp, 1);
    WeightedF1   = zeros(numExp, 1);

    fprintf('\n--- Task 6: Controlled CNN Hyperparameter & Architecture Experiments ---\n');

    for i = 1:numExp
        rng(43, 'twister');
        ConfigName(i)   = configs{i, 1};
        ConvBlocks(i)   = configs{i, 2};
        DropoutRate(i)  = configs{i, 3};
        LearningRate(i) = configs{i, 4};

        % Construct network architecture based on block count
        if ConvBlocks(i) == 2
            % 2-block architecture (tests shallower depth)
            layers = [
                imageInputLayer(inputSize, 'Normalization', 'none', 'Name', 'input')
                convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'conv1')
                batchNormalizationLayer('Name', 'bn1')
                reluLayer('Name', 'relu1')
                maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool1')
                convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv2')
                batchNormalizationLayer('Name', 'bn2')
                reluLayer('Name', 'relu2')
                dropoutLayer(DropoutRate(i), 'Name', 'drop')
                fullyConnectedLayer(numClasses, 'Name', 'fc')
                softmaxLayer('Name', 'softmax')
                classificationLayer('Name', 'output')
            ];
        else
            % Standard 3-block architecture
            layers = [
                imageInputLayer(inputSize, 'Normalization', 'none', 'Name', 'input')
                convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'conv1')
                batchNormalizationLayer('Name', 'bn1')
                reluLayer('Name', 'relu1')
                maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool1')
                convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv2')
                batchNormalizationLayer('Name', 'bn2')
                reluLayer('Name', 'relu2')
                maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool2')
                convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv3')
                batchNormalizationLayer('Name', 'bn3')
                reluLayer('Name', 'relu3')
                dropoutLayer(DropoutRate(i), 'Name', 'drop')
                fullyConnectedLayer(numClasses, 'Name', 'fc')
                softmaxLayer('Name', 'softmax')
                classificationLayer('Name', 'output')
            ];
        end

        opts = trainingOptions('adam', ...
            'InitialLearnRate', LearningRate(i), ...
            'MaxEpochs', 25, ...
            'MiniBatchSize', 16, ...
            'Shuffle', 'every-epoch', ...
            'ValidationData', valImds, ...
            'Verbose', false, ...
            'Plots', 'none');

        net = trainNetwork(trainImds, layers, opts);

        % Training Accuracy
        predTrain = classify(net, trainImds);
        trueTrain = trainImds.Labels;
        TrainAcc(i) = (sum(predTrain == trueTrain) / numel(trueTrain)) * 100;

        % Validation Accuracy & Metrics
        predVal = classify(net, valImds);
        trueVal = valImds.Labels;

        cm  = confusionmat(trueVal, predVal, 'Order', categorical(classNames, classNames));
        tot = sum(cm(:));
        ValAcc(i) = (sum(diag(cm)) / tot) * 100;

        prec = zeros(numClasses, 1);
        rec  = zeros(numClasses, 1);
        f1   = zeros(numClasses, 1);
        sup  = sum(cm, 2);

        for c = 1:numClasses
            tp = cm(c, c);
            fp = sum(cm(:, c)) - tp;
            fn = sum(cm(c, :)) - tp;
            if (tp + fp) > 0, prec(c) = tp / (tp + fp); end
            if (tp + fn) > 0, rec(c)  = tp / (tp + fn); end
            if (prec(c) + rec(c)) > 0, f1(c) = 2 * prec(c) * rec(c) / (prec(c) + rec(c)); end
        end

        MeanClassAcc(i) = mean(rec) * 100;
        MacroPrec(i)    = mean(prec) * 100;
        MacroF1(i)      = mean(f1) * 100;
        WeightedF1(i)   = (sum(f1 .* sup) / tot) * 100;

        fprintf('  [%d/%d] %-34s | Train: %5.1f%% | Val: %5.1f%% | Macro-F1: %5.1f%%\n', ...
            i, numExp, ConfigName(i), TrainAcc(i), ValAcc(i), MacroF1(i));
    end

    expTable = table(ConfigName, ConvBlocks, DropoutRate, LearningRate, ...
        TrainAcc, ValAcc, MeanClassAcc, MacroPrec, MacroF1, WeightedF1, ...
        'VariableNames', {'Configuration', 'ConvBlocks', 'DropoutRate', 'LearningRate', ...
        'TrainAccuracy_Pct', 'ValAccuracy_Pct', 'MeanRecall_Pct', 'MacroPrecision_Pct', 'MacroF1_Pct', 'WeightedF1_Pct'});

    disp(expTable);

    % Save canonical CSV results table
    writetable(expTable, fullfile(resultsDir, 'experiment_results.csv'));
    fprintf('Saved table: Results/experiment_results.csv\n');

    % Render and export Comparison of CNN Design Choices plot
    figComp = figure('Name', 'Task 6: Comparison of CNN Design Choices', 'Position', [100, 100, 750, 480], 'Color', 'w');
    
    % Grouped bar chart comparing baseline and modified architectures
    compIdx = [1, 2, 3];
    barData = [TrainAcc(compIdx), ValAcc(compIdx)];
    b = bar(barData, 'grouped');
    b(1).FaceColor = [0, 0.447, 0.741];     % Blue (Training)
    b(2).FaceColor = [0.850, 0.325, 0.098]; % Orange (Validation)
    
    xticks(1:numel(compIdx));
    xticklabels(ConfigName(compIdx));
    xtickangle(15);
    ylabel('Accuracy (%)', 'FontSize', 11, 'FontWeight', 'bold');
    xlabel('CNN Configuration', 'FontSize', 11, 'FontWeight', 'bold');
    title('Comparison of CNN Design Choices', 'FontSize', 13, 'FontWeight', 'bold');
    ylim([0, 105]);
    grid on;
    legend({'Training Accuracy', 'Validation Accuracy'}, 'Location', 'east');
    
    plotFile = fullfile(plotsDir, 'task6_CNN_comparison.png');
    exportgraphics(figComp, plotFile, 'Resolution', 300);
    drawnow;
    fprintf('Saved and displayed plot: %s\n', plotFile);
end
