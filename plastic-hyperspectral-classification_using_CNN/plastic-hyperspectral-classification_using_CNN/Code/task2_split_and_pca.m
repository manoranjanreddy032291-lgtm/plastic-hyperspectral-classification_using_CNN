function [metadataTable, selectedBands, explained, importance] = task2_split_and_pca(metadataTable, resultsDir, plotsDir, modelDir)
% TASK2_SPLIT_AND_PCA Creates a stratified 70/15/15 train/validation/test split,
% fits PCA strictly on sampled training spectra, ranks original wavelength bands
% using variance-weighted squared loadings, and selects the top 10 common bands.

    codeDir    = fileparts(mfilename('fullpath'));
    if isempty(codeDir), codeDir = pwd; end
    projectDir = fileparts(codeDir);

    if nargin < 2 || isempty(resultsDir), resultsDir = fullfile(projectDir, 'Results'); end
    if nargin < 3 || isempty(plotsDir),   plotsDir   = fullfile(resultsDir, 'Plots');   end
    if nargin < 4 || isempty(modelDir),   modelDir   = fullfile(projectDir, 'Model');   end

    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
    if ~exist(plotsDir, 'dir'),   mkdir(plotsDir);   end
    if ~exist(modelDir, 'dir'),   mkdir(modelDir);   end
    addpath(codeDir);

    if nargin < 1 || isempty(metadataTable)
        t1File = fullfile(resultsDir, 'task1_metadata.mat');
        if ~isfile(t1File)
            error('task2_split_and_pca:MissingTask1', 'task1_metadata.mat not found. Run Task 1 first.');
        end
        loaded = load(t1File);
        metadataTable  = loaded.metadataTable;
        polymerClasses = loaded.classes;
        wavelengths    = loaded.wavelengths;
    else
        polymerClasses = categories(metadataTable.Class);
        wavelengths    = linspace(900, 1700, 168)';
        t1File = fullfile(resultsDir, 'task1_metadata.mat');
        if isfile(t1File)
            loaded = load(t1File, 'wavelengths');
            if isfield(loaded, 'wavelengths'), wavelengths = loaded.wavelengths; end
        end
    end

    % 1. Stratified 70% Train, 15% Validation, 15% Test Split (seed = 43)
    rng(43, 'twister');
    splitCol = strings(height(metadataTable), 1);

    for c = 1:numel(polymerClasses)
        clsIdx = find(metadataTable.Class == polymerClasses{c});
        clsIdx = clsIdx(randperm(numel(clsIdx)));
        nTotal = numel(clsIdx);

        nTrain = round(0.70 * nTotal);
        if mod(c, 2) == 1
            nVal = floor(0.15 * nTotal);
        else
            nVal = ceil(0.15 * nTotal);
        end

        splitCol(clsIdx(1:nTrain))                 = "Train";
        splitCol(clsIdx(nTrain + 1:nTrain + nVal)) = "Validation";
        splitCol(clsIdx(nTrain + nVal + 1:end))    = "Test";
    end
    metadataTable.Split = categorical(splitCol, {'Train', 'Validation', 'Test'});

    % 2. Sample Training Pixels for PCA (400 random pixels per training cube)
    trainIdx       = find(metadataTable.Split == 'Train');
    numTrainImages = numel(trainIdx);
    pixelsPerImage = 400;

    firstCube = readBilCube(metadataTable.FilePath{trainIdx(1)}, metadataTable.HdrPath{trainIdx(1)});
    numBands  = size(firstCube, 3);

    allSpectra = zeros(numTrainImages * pixelsPerImage, numBands);
    rowStart   = 1;

    for i = 1:numTrainImages
        cube = double(readBilCube(metadataTable.FilePath{trainIdx(i)}, metadataTable.HdrPath{trainIdx(i)}));
        pix  = reshape(cube, [], numBands);
        pix  = pix(all(isfinite(pix), 2), :);

        nTake = min(size(pix, 1), pixelsPerImage);
        sampled = pix(randperm(size(pix, 1), nTake), :);

        rowEnd = rowStart + nTake - 1;
        allSpectra(rowStart:rowEnd, :) = sampled;
        rowStart = rowEnd + 1;
    end
    allSpectra = allSpectra(1:rowEnd, :);

    % 3. Run PCA and Rank Original Bands by Variance-Weighted Squared Loadings
    [coeff, ~, ~, ~, explained] = pca(allSpectra, 'Centered', true, 'Economy', true);
    cumVar = cumsum(explained);

    numPCs = find(cumVar >= 95, 1, 'first');
    if isempty(numPCs), numPCs = 10; end

    weights       = explained(1:numPCs) ./ sum(explained(1:numPCs));
    importance    = (coeff(:, 1:numPCs).^2) * weights(:);
    [~, ranking]  = sort(importance, 'descend');
    selectedBands = sort(ranking(1:10));

    fprintf('\n--- Task 2: PCA Band Selection ---\n');
    fprintf('Training Spectra Matrix : %d x %d\n', size(allSpectra, 1), size(allSpectra, 2));
    fprintf('Components for 95%% Var  : %d (Cumulative: %.2f%%)\n', numPCs, cumVar(numPCs));
    fprintf('Selected 10 Bands       : %s\n', mat2str(selectedBands'));

    % 4. Plot Explained Variance & Band Importance
    fig = figure('Name', 'Task 2: PCA Explained Variance & Band Loadings', 'Position', [100, 100, 950, 380], 'Color', 'w');

    subplot(1, 2, 1);
    yyaxis left;  bar(1:10, explained(1:10)); ylabel('Explained Variance (%)');
    yyaxis right; plot(1:10, cumVar(1:10), '-ro', 'LineWidth', 2); ylabel('Cumulative (%)');
    title('PCA Explained Variance'); xlabel('Principal Component'); grid on;

    subplot(1, 2, 2);
    plot(wavelengths, importance, 'b-', 'LineWidth', 1.5); hold on;
    plot(wavelengths(selectedBands), importance(selectedBands), 'ro', 'MarkerFaceColor', 'r');
    title('Band Importance & Selected 10 Bands'); xlabel('Wavelength (nm)'); ylabel('Importance'); grid on;

    plotFile = fullfile(plotsDir, 'pca_explained_variance_loadings.png');
    exportgraphics(fig, plotFile, 'Resolution', 300);
    drawnow;

    % 5. Compute Training Mean and Standard Deviation on Selected Bands
    sumPix   = zeros(1, 10);
    sumSqPix = zeros(1, 10);
    totalPix = 0;

    for i = 1:numTrainImages
        cube = double(readBilCube(metadataTable.FilePath{trainIdx(i)}, metadataTable.HdrPath{trainIdx(i)}));
        pix  = reshape(cube(:, :, selectedBands), [], 10);
        sumPix   = sumPix   + sum(pix, 1);
        sumSqPix = sumSqPix + sum(pix.^2, 1);
        totalPix = totalPix + size(pix, 1);
    end

    bandMean = sumPix / totalPix;
    bandVar  = max((sumSqPix / totalPix) - (bandMean.^2), 0);
    bandStd  = max(sqrt(bandVar), 1e-6);

    % Save settings
    targetH = max(metadataTable.Rows);
    targetW = max(metadataTable.Cols);

    settings.selectedBands   = selectedBands;
    settings.selectedBans    = selectedBands; % Backward compatibility
    settings.classNames      = polymerClasses;
    settings.polymerClasses  = polymerClasses;
    settings.targetHeight    = targetH;
    settings.targetWidth     = targetW;
    settings.targetSize      = [targetH, targetW];
    settings.padValue        = 0;
    settings.padMethod       = 'balanced_zero_padding_after_zscore';
    settings.bandMean        = bandMean;
    settings.bandStd         = bandStd;
    settings.wavelengths     = wavelengths;

    save(fullfile(resultsDir, 'task2_split_and_pca.mat'), ...
        'metadataTable', 'selectedBands', 'explained', 'importance', 'polymerClasses', 'wavelengths');
    save(fullfile(modelDir, 'preprocessing_settings.mat'), 'settings');
    fprintf('Saved: %s and Model/preprocessing_settings.mat\n', plotFile);
end
