function settings = task3_pad_hypercube(metadataTable, selectedBands, resultsDir, plotsDir, modelDir)
% TASK3_PAD_HYPERCUBE Standardizes hyperspectral spatial dimensions via centered zero-padding
% to the maximum canvas [HT x WT x 10] across the dataset, preserving original measurements.

    codeDir    = fileparts(mfilename('fullpath'));
    if isempty(codeDir), codeDir = pwd; end
    projectDir = fileparts(codeDir);

    if nargin < 3 || isempty(resultsDir), resultsDir = fullfile(projectDir, 'Results'); end
    if nargin < 4 || isempty(plotsDir),   plotsDir   = fullfile(resultsDir, 'Plots');   end
    if nargin < 5 || isempty(modelDir),   modelDir   = fullfile(projectDir, 'Model');   end

    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
    if ~exist(plotsDir, 'dir'),   mkdir(plotsDir);   end
    if ~exist(modelDir, 'dir'),   mkdir(modelDir);   end
    addpath(codeDir);

    if nargin < 1 || isempty(metadataTable) || nargin < 2 || isempty(selectedBands)
        t2File = fullfile(resultsDir, 'task2_split_and_pca.mat');
        if ~isfile(t2File)
            error('task3_pad_hypercube:MissingTask2', 'task2_split_and_pca.mat not found. Run Task 2 first.');
        end
        loaded = load(t2File);
        metadataTable  = loaded.metadataTable;
        selectedBands  = loaded.selectedBands;
        polymerClasses = loaded.polymerClasses;
    else
        polymerClasses = categories(metadataTable.Class);
    end

    HT = max(metadataTable.Rows);
    WT = max(metadataTable.Cols);

    % Load or compute training normalization stats
    settingsFile = fullfile(modelDir, 'preprocessing_settings.mat');
    if isfile(settingsFile)
        loaded = load(settingsFile);
        settings = loaded.settings;
    else
        trainIdx = find(metadataTable.Split == 'Train');
        sumPix = zeros(1, numel(selectedBands));
        sumSqPix = zeros(1, numel(selectedBands));
        totalPix = 0;

        for i = 1:numel(trainIdx)
            cube = readBilCube(metadataTable.FilePath{trainIdx(i)}, metadataTable.HdrPath{trainIdx(i)});
            pix  = reshape(double(cube(:, :, selectedBands)), [], numel(selectedBands));
            sumPix   = sumPix + sum(pix, 1);
            sumSqPix = sumSqPix + sum(pix.^2, 1);
            totalPix = totalPix + size(pix, 1);
        end
        settings.bandMean = sumPix / totalPix;
        settings.bandStd  = max(sqrt(max((sumSqPix / totalPix) - (settings.bandMean.^2), 0)), 1e-6);
    end

    settings.selectedBands  = selectedBands;
    settings.selectedBans   = selectedBands;
    settings.targetHeight   = HT;
    settings.targetWidth    = WT;
    settings.targetSize     = [HT, WT];
    settings.padValue       = 0;
    settings.padMethod      = 'balanced_zero_padding_after_zscore';
    settings.classNames     = polymerClasses;
    settings.polymerClasses = polymerClasses;

    save(settingsFile, 'settings');

    fprintf('\n--- Task 3: Spatial Padding ---\n');
    fprintf('Target Canvas : [%d x %d x %d]\n', HT, WT, numel(selectedBands));
    fprintf('Padding Method: %s\n', settings.padMethod);

    % Visualize raw vs padded cubes
    scale01 = @(x) (x - min(x(:))) ./ (max(x(:)) - min(x(:)) + eps);
    fig = figure('Name', 'Task 3: Raw vs. Balanced Padded Hyperspectral Cubes', 'Position', [100, 100, 950, 400], 'Color', 'w');

    b1 = min(2, numel(selectedBands));
    b2 = min(5, numel(selectedBands));
    b3 = numel(selectedBands);

    for c = 1:numel(polymerClasses)
        idx  = find(metadataTable.Class == polymerClasses{c}, 1);
        cube = readBilCube(metadataTable.FilePath{idx}, metadataTable.HdrPath{idx});
        padC = padAndNormalizeCube(cube, settings);

        subplot(2, 4, c);
        image(cat(3, scale01(cube(:,:,selectedBands(b1))), scale01(cube(:,:,selectedBands(b2))), scale01(cube(:,:,selectedBands(b3)))));
        axis image off; title(sprintf('%s Raw (%dx%d)', polymerClasses{c}, size(cube,1), size(cube,2)));

        subplot(2, 4, c + 4);
        image(cat(3, scale01(padC(:,:,b1)), scale01(padC(:,:,b2)), scale01(padC(:,:,b3))));
        axis image off; title(sprintf('Padded (%dx%dx%d)', HT, WT, numel(selectedBands)));
    end

    plotFile = fullfile(plotsDir, 'task3_padding_verification.png');
    exportgraphics(fig, plotFile, 'Resolution', 300);
    drawnow;
    fprintf('Saved: %s\n', plotFile);
end
