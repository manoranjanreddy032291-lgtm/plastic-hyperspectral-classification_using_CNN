function trainedNet = task5_build_and_train_cnn(trainImds, valImds, settings, resultsDir, modelDir)
% TASK5_BUILD_AND_TRAIN_CNN Builds and trains a 3-block 2D CNN classifier for
% 4-class hyperspectral polymer identification using Adam optimization.

    codeDir    = fileparts(mfilename('fullpath'));
    if isempty(codeDir), codeDir = pwd; end
    projectDir = fileparts(codeDir);

    if nargin < 4 || isempty(resultsDir), resultsDir = fullfile(projectDir, 'Results'); end
    if nargin < 5 || isempty(modelDir),   modelDir   = fullfile(projectDir, 'Model');   end

    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
    if ~exist(modelDir, 'dir'),   mkdir(modelDir);   end
    addpath(codeDir);

    if nargin < 1 || isempty(trainImds) || nargin < 2 || isempty(valImds)
        dsFile = fullfile(resultsDir, 'task4_datastores.mat');
        if ~isfile(dsFile)
            error('task5_build_and_train_cnn:MissingDatastore', 'task4_datastores.mat not found. Run Task 4 first.');
        end
        loaded = load(dsFile);
        trainImds = loaded.trainImds;
        valImds   = loaded.valImds;
    end

    if nargin < 3 || isempty(settings)
        settingsFile = fullfile(modelDir, 'preprocessing_settings.mat');
        if ~isfile(settingsFile)
            error('task5_build_and_train_cnn:MissingSettings', 'preprocessing_settings.mat not found. Run Task 3 first.');
        end
        loaded = load(settingsFile);
        settings = loaded.settings;
    end

    clear loadAndPadCube;
    trainImds.ReadFcn = @(f) loadAndPadCube(f);
    valImds.ReadFcn   = @(f) loadAndPadCube(f);

    targetH  = settings.targetHeight;
    targetW  = settings.targetWidth;
    numBands = numel(settings.selectedBands);
    numClasses = numel(settings.classNames);
    inputSize  = [targetH, targetW, numBands];

    % Fixed random seed 43 for reproducible weight initialization and batch shuffling
    rng(43, 'twister');

    layers = [
        imageInputLayer(inputSize, 'Name', 'input', 'Normalization', 'none')

        % Block 1: Low-level spatial-spectral feature extraction
        convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'conv_1')
        batchNormalizationLayer('Name', 'bn_1')
        reluLayer('Name', 'relu_1')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'maxpool_1')

        % Block 2: Intermediate representation
        convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv_2')
        batchNormalizationLayer('Name', 'bn_2')
        reluLayer('Name', 'relu_2')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'maxpool_2')

        % Block 3: High-level semantic representation
        convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv_3')
        batchNormalizationLayer('Name', 'bn_3')
        reluLayer('Name', 'relu_3')
        dropoutLayer(0.3, 'Name', 'dropout')

        % Classification Head
        fullyConnectedLayer(numClasses, 'Name', 'fc')
        softmaxLayer('Name', 'softmax')
        classificationLayer('Name', 'output')
    ];

    analyzeNetwork(layers);

    options = trainingOptions('adam', ...
        'InitialLearnRate', 0.001, ...
        'MaxEpochs', 25, ...
        'MiniBatchSize', 16, ...
        'ValidationData', valImds, ...
        'ValidationFrequency', 5, ...
        'Shuffle', 'every-epoch', ...
        'Verbose', true, ...
        'Plots', 'training-progress');

    fprintf('\n--- Task 5: Training CNN Classifier ---\n');
    trainedNet = trainNetwork(trainImds, layers, options);

    save(fullfile(modelDir, 'trained_cnn.mat'), 'trainedNet');
    fprintf('Model saved: %s\n', fullfile(modelDir, 'trained_cnn.mat'));
end
