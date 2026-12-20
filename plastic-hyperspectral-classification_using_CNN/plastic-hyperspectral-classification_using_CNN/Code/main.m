function [metadataTable, settings, trainImds, valImds, testImds, trainedNet, expTable, evalMetrics, credibilityReport] = main(datasetDir, resultsDir, plotsDir, modelDir)
% MAIN Master execution function for the Hyperspectral Polymer Classification Pipeline.
% Runs Tasks 1 through 8 sequentially:
%   1. Reads dataset & extracts metadata (dimensions, scan groups, wavelengths)
%   2. Stratified 70/15/15 train/val/test split & training-only PCA band selection
%   3. Target canvas dimension standardization via centered zero-padding
%   4. MATLAB ImageDatastore construction with custom BIL reader
%   5. 3-block 2D CNN architecture training with Adam optimization
%   6. Controlled hyperparameter ablation experiments (Learning Rate & Dropout)
%   7. Final held-out test evaluation & 4x4 confusion matrix analysis
%   8. Unseen image classification and integrity audit

    clc;
    totalTimer = tic;

    codeDir    = fileparts(mfilename('fullpath'));
    if isempty(codeDir), codeDir = pwd; end
    projectDir = fileparts(codeDir);

    if nargin < 1 || isempty(datasetDir), datasetDir = fullfile(projectDir, 'Dataset'); end
    if nargin < 2 || isempty(resultsDir), resultsDir = fullfile(projectDir, 'Results'); end
    if nargin < 3 || isempty(plotsDir),   plotsDir   = fullfile(resultsDir, 'Plots');   end
    if nargin < 4 || isempty(modelDir),   modelDir   = fullfile(projectDir, 'Model');   end

    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
    if ~exist(plotsDir, 'dir'),   mkdir(plotsDir);   end
    if ~exist(modelDir, 'dir'),   mkdir(modelDir);   end
    addpath(codeDir);

    fprintf('========================================================================\n');
    fprintf('  HYPERSPECTRAL POLYMER CLASSIFICATION PIPELINE (TASKS 1 - 8)\n');
    fprintf('  Project Directory: %s\n', projectDir);
    fprintf('========================================================================\n');

    % Task 1: Read & inspect data
    t = tic;
    metadataTable = task1_read_and_inspect(datasetDir, resultsDir, plotsDir);
    fprintf('  [1/8] Task 1 completed (%.2fs)\n', toc(t));

    % Task 2: Stratified split & PCA band selection
    t = tic;
    [metadataTable, selectedBands, explained, importance] = task2_split_and_pca(metadataTable, resultsDir, plotsDir, modelDir);
    fprintf('  [2/8] Task 2 completed (%.2fs)\n', toc(t));

    % Task 3: Spatial padding & normalization settings
    t = tic;
    settings = task3_pad_hypercube(metadataTable, selectedBands, resultsDir, plotsDir, modelDir);
    fprintf('  [3/8] Task 3 completed (%.2fs)\n', toc(t));

    % Task 4: Construct image datastores
    t = tic;
    [trainImds, valImds, testImds, splitTable] = task4_create_datastores(metadataTable, settings, resultsDir, modelDir);
    fprintf('  [4/8] Task 4 completed (%.2fs)\n', toc(t));

    % Task 5: Train CNN classifier
    t = tic;
    trainedNet = task5_build_and_train_cnn(trainImds, valImds, settings, resultsDir, modelDir);
    fprintf('  [5/8] Task 5 completed (%.2fs)\n', toc(t));

    % Task 6: Controlled ablation experiments
    t = tic;
    expTable = task6_run_experiments(trainImds, valImds, settings, resultsDir, modelDir);
    fprintf('  [6/8] Task 6 completed (%.2fs)\n', toc(t));

    % Task 7: Held-out test evaluation
    t = tic;
    [confMat, classMetricsTable, evalMetrics] = task7_evaluate_model(trainedNet, testImds, settings, resultsDir, plotsDir, modelDir);
    fprintf('  [7/8] Task 7 completed (%.2fs)\n', toc(t));

    % Task 8: Unseen image inference
    t = tic;
    unseenSample = '';
    if ~isempty(testImds.Files)
        unseenSample = testImds.Files{1};
    end
    [predictedLabel, probabilities, credibilityReport] = task8_classify_unseen_image(unseenSample);
    fprintf('  [8/8] Task 8 completed (%.2fs)\n', toc(t));

    fprintf('\n========================================================================\n');
    fprintf('  Pipeline finished successfully in %.2f seconds.\n', toc(totalTimer));
    fprintf('  Artifacts generated:\n');
    fprintf('    - Model:    %s\n', fullfile(modelDir, 'trained_cnn.mat'));
    fprintf('    - Settings: %s\n', fullfile(modelDir, 'preprocessing_settings.mat'));
    fprintf('    - Metrics:  %s\n', fullfile(resultsDir, 'experiment_results.csv'));
    fprintf('    - Plots:    %s\n', plotsDir);
    fprintf('========================================================================\n\n');
end
