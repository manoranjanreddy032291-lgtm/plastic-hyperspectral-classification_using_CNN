function [confMat, classMetricsTable, evalMetrics] = task7_evaluate_model(trainedNet, testImds, settings, resultsDir, plotsDir, modelDir)
% TASK7_EVALUATE_MODEL Evaluates the trained CNN on the held-out test split,
% generates the 4x4 confusion matrix, and computes class-wise and macro/weighted metrics.

    codeDir    = fileparts(mfilename('fullpath'));
    if isempty(codeDir), codeDir = pwd; end
    projectDir = fileparts(codeDir);

    if nargin < 4 || isempty(resultsDir), resultsDir = fullfile(projectDir, 'Results'); end
    if nargin < 5 || isempty(plotsDir),   plotsDir   = fullfile(resultsDir, 'Plots');   end
    if nargin < 6 || isempty(modelDir),   modelDir   = fullfile(projectDir, 'Model');   end

    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
    if ~exist(plotsDir, 'dir'),   mkdir(plotsDir);   end
    addpath(codeDir);

    if nargin < 1 || isempty(trainedNet)
        modelFile = fullfile(modelDir, 'trained_cnn.mat');
        if ~isfile(modelFile)
            error('task7_evaluate_model:MissingModel', 'trained_cnn.mat not found. Run Task 5 first.');
        end
        loaded = load(modelFile);
        trainedNet = loaded.trainedNet;
    end

    if nargin < 2 || isempty(testImds)
        dsFile = fullfile(resultsDir, 'task4_datastores.mat');
        if ~isfile(dsFile)
            error('task7_evaluate_model:MissingDatastore', 'task4_datastores.mat not found. Run Task 4 first.');
        end
        loaded = load(dsFile);
        testImds = loaded.testImds;
    end

    if nargin < 3 || isempty(settings)
        settingsFile = fullfile(modelDir, 'preprocessing_settings.mat');
        if ~isfile(settingsFile)
            error('task7_evaluate_model:MissingSettings', 'preprocessing_settings.mat not found. Run Task 3 first.');
        end
        loaded = load(settingsFile);
        settings = loaded.settings;
    end

    clear loadAndPadCube;
    testImds.ReadFcn = @(fPath) loadAndPadCube(fPath);

    classNames = settings.classNames;
    if iscell(classNames), classNames = string(classNames); end
    numClasses = numel(classNames);

    % Predict on test dataset
    [predLabels, scores] = classify(trainedNet, testImds);
    trueLabels = testImds.Labels;

    confMat = confusionmat(trueLabels, predLabels, 'Order', categorical(classNames, classNames));
    totalSamples = sum(confMat(:));
    overallAccuracy = sum(diag(confMat)) / totalSamples;

    % Compute per-class metrics (handling undefined denominators with 0.0)
    TP        = zeros(numClasses, 1);
    FP        = zeros(numClasses, 1);
    FN        = zeros(numClasses, 1);
    support   = zeros(numClasses, 1);
    precision = zeros(numClasses, 1);
    recall    = zeros(numClasses, 1);
    f1Score   = zeros(numClasses, 1);

    for c = 1:numClasses
        TP(c)      = confMat(c, c);
        FP(c)      = sum(confMat(:, c)) - TP(c);
        FN(c)      = sum(confMat(c, :)) - TP(c);
        support(c) = sum(confMat(c, :));

        if (TP(c) + FP(c)) > 0, precision(c) = TP(c) / (TP(c) + FP(c)); end
        if (TP(c) + FN(c)) > 0, recall(c)    = TP(c) / (TP(c) + FN(c)); end
        if (precision(c) + recall(c)) > 0
            f1Score(c) = 2 * precision(c) * recall(c) / (precision(c) + recall(c));
        end
    end

    macroPrecision    = mean(precision);
    macroRecall       = mean(recall);
    macroF1           = mean(f1Score);
    weightedPrecision = sum(precision .* support) / totalSamples;
    weightedRecall    = sum(recall    .* support) / totalSamples;
    weightedF1        = sum(f1Score   .* support) / totalSamples;

    evalMetrics.overallAccuracy   = overallAccuracy;
    evalMetrics.macroPrecision    = macroPrecision;
    evalMetrics.macroRecall       = macroRecall;
    evalMetrics.macroF1           = macroF1;
    evalMetrics.weightedPrecision = weightedPrecision;
    evalMetrics.weightedRecall    = weightedRecall;
    evalMetrics.weightedF1        = weightedF1;

    fprintf('\n--- Task 7: Held-Out Test Evaluation (N = %d) ---\n', totalSamples);
    disp(array2table(confMat, 'RowNames', classNames, 'VariableNames', classNames));

    classMetricsTable = table(string(classNames(:)), support, TP, FP, FN, precision, recall, f1Score, ...
        'VariableNames', {'Polymer', 'Support', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1_Score'});
    disp(classMetricsTable);

    fprintf('Overall Accuracy   : %.2f%% (%d/%d)\n', overallAccuracy * 100, sum(diag(confMat)), totalSamples);
    fprintf('Macro Metrics      : Precision = %.4f | Recall = %.4f | F1 = %.4f\n', ...
        macroPrecision, macroRecall, macroF1);
    fprintf('Weighted Metrics   : Precision = %.4f | Recall = %.4f | F1 = %.4f\n', ...
        weightedPrecision, weightedRecall, weightedF1);

    % Inspect boundary or misclassified samples
    offDiag = confMat - diag(diag(confMat));
    if sum(offDiag(:)) == 0
        [maxProbs, ~] = max(scores, [], 2);
        [minConf, minIdx] = min(maxProbs);
        [~, sampleName] = fileparts(testImds.Files{minIdx});
        fprintf('All %d test samples classified correctly (100%%).\n', totalSamples);
        fprintf('Lowest-confidence sample: %s.bil (Class: %s, Conf: %.1f%%)\n', ...
            sampleName, char(trueLabels(minIdx)), minConf * 100);
    else
        errIdx = find(trueLabels ~= predLabels);
        fprintf('Misclassified samples (%d):\n', numel(errIdx));
        for k = 1:numel(errIdx)
            [~, sampleName] = fileparts(testImds.Files{errIdx(k)});
            fprintf('  %s.bil -> True: %s | Predicted: %s (Conf: %.1f%%)\n', ...
                sampleName, char(trueLabels(errIdx(k))), char(predLabels(errIdx(k))), max(scores(errIdx(k), :)) * 100);
        end
    end

    % Display and export 4x4 confusion matrix chart
    figCM = figure('Name', 'Task 7: Held-Out Test Confusion Matrix', 'Position', [100, 100, 560, 460], 'Color', 'w');
    confusionchart(confMat, classNames, ...
        'Title', sprintf('Held-Out Test Confusion Matrix (Accuracy: %.1f%%)', overallAccuracy * 100), ...
        'RowSummary', 'row-normalized', 'ColumnSummary', 'column-normalized');

    plotFile = fullfile(plotsDir, 'confusion_matrix_test.png');
    exportgraphics(figCM, plotFile, 'Resolution', 300);
    drawnow;

    writetable(classMetricsTable, fullfile(resultsDir, 'task7_class_metrics.csv'));
    save(fullfile(resultsDir, 'evaluation_metrics.mat'), 'confMat', 'classMetricsTable', ...
        'overallAccuracy', 'macroPrecision', 'macroRecall', 'macroF1', ...
        'weightedPrecision', 'weightedRecall', 'weightedF1');

    fprintf('Saved: %s and Results/task7_class_metrics.csv\n', plotFile);
end
