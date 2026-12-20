function [predictedLabel, probabilities, credibilityReport] = task8_classify_unseen_image(bilPath, hdrPath, showPlot)
% TASK8_CLASSIFY_UNSEEN_IMAGE Classifies a single unseen .bil/.hdr cube, applies
% saved preprocessing (PCA bands, normalization, canvas padding), and runs an integrity audit.

    codeDir    = fileparts(mfilename('fullpath'));
    if isempty(codeDir), codeDir = pwd; end
    projectDir = fileparts(codeDir);
    datasetDir = fullfile(projectDir, 'Dataset');
    resultsDir = fullfile(projectDir, 'Results');
    plotsDir   = fullfile(resultsDir, 'Plots');
    modelDir   = fullfile(projectDir, 'Model');

    if ~exist(plotsDir, 'dir'), mkdir(plotsDir); end
    addpath(codeDir);

    if nargin < 3 || isempty(showPlot), showPlot = true; end

    % 1. Resolve File Path (Argument, Interactive Chooser, or Test Sample Fallback)
    if nargin < 1 || isempty(bilPath)
        dsFile = fullfile(resultsDir, 'task4_datastores.mat');
        defaultFile = '';
        if isfile(dsFile)
            dsData = load(dsFile, 'testImds');
            if ~isempty(dsData.testImds.Files)
                defaultFile = dsData.testImds.Files{1};
            end
        end

        if usejava('desktop')
            [fileName, pathName] = uigetfile({'*.bil', 'Hyperspectral BIL Files (*.bil)'}, ...
                'Select Unseen Hyperspectral Cube (.bil)', datasetDir);
            if isequal(fileName, 0)
                if ~isempty(defaultFile)
                    fprintf('Selection canceled. Using first held-out test sample:\n  %s\n', defaultFile);
                    bilPath = defaultFile;
                else
                    predictedLabel = categorical.empty;
                    probabilities  = [];
                    credibilityReport = struct();
                    return;
                end
            else
                bilPath = fullfile(pathName, fileName);
            end
        else
            bilPath = defaultFile;
        end
    end

    if isempty(bilPath) || ~isfile(bilPath)
        error('task8_classify_unseen_image:MissingBIL', 'Valid BIL file not found: %s', string(bilPath));
    end

    [folder, baseName] = fileparts(bilPath);
    if nargin < 2 || isempty(hdrPath)
        hdrPath = fullfile(folder, [baseName, '.hdr']);
    end
    if ~isfile(hdrPath)
        error('task8_classify_unseen_image:MissingHDR', 'Matching HDR file not found: %s', hdrPath);
    end

    % 2. Load Preprocessing Settings & Model
    settingsFile = fullfile(modelDir, 'preprocessing_settings.mat');
    if ~isfile(settingsFile)
        error('task8_classify_unseen_image:MissingSettings', 'preprocessing_settings.mat not found. Run Task 3 first.');
    end
    loadedSettings = load(settingsFile);
    settings = loadedSettings.settings;

    modelFile = fullfile(modelDir, 'trained_cnn.mat');
    if ~isfile(modelFile)
        error('task8_classify_unseen_image:MissingModel', 'trained_cnn.mat not found. Run Task 5 first.');
    end
    loadedModel = load(modelFile);
    trainedNet = loadedModel.trainedNet;

    classNames = settings.classNames;
    if iscell(classNames), classNames = string(classNames); end

    % 3. Read Cube & Integrity Audit
    [rawCube, meta] = readBilCube(bilPath, hdrPath);
    [rawH, rawW, rawB] = size(rawCube);

    targetH = settings.targetHeight;
    targetW = settings.targetWidth;
    auditPassed = true;
    auditNotes  = strings(0, 1);

    % Band count check
    if rawB < max(settings.selectedBands)
        auditPassed = false;
        auditNotes = [auditNotes; sprintf("Insufficient bands (%d < required %d).", rawB, max(settings.selectedBands))];
    end

    % Canvas dimension check
    exceedsCanvas = (rawH > targetH) || (rawW > targetW);
    if exceedsCanvas
        auditNotes = [auditNotes; sprintf("Dimensions [%dx%d] exceed canvas [%dx%d]. Center-cropped for inference.", rawH, rawW, targetH, targetW)];
        startH = max(1, floor((rawH - targetH) / 2) + 1);
        startW = max(1, floor((rawW - targetW) / 2) + 1);
        procCube = padAndNormalizeCube(rawCube(startH:min(rawH, startH+targetH-1), startW:min(rawW, startW+targetW-1), :), settings);
    else
        procCube = padAndNormalizeCube(rawCube, settings);
    end

    % Pixel validity check
    if any(~isfinite(rawCube(:)))
        auditPassed = false;
        auditNotes = [auditNotes; "Non-finite (NaN/Inf) pixels detected."];
    end

    minVal = min(rawCube(:));
    maxVal = max(rawCube(:));
    meanVal = mean(rawCube(:), 'all');

    % 4. CNN Inference
    [predictedLabel, probabilities] = classify(trainedNet, procCube);
    [sortedProbs, sortIdx] = sort(probabilities, 'descend');
    confidence = sortedProbs(1) * 100;
    margin     = (sortedProbs(1) - sortedProbs(2)) * 100;

    if confidence >= 90 && margin >= 50
        credibilityTier = "High Confidence (Strong Match)";
    elseif confidence >= 70 && margin >= 20
        credibilityTier = "Moderate Confidence";
    else
        credibilityTier = "Low / Uncertain";
        auditNotes = [auditNotes; "Low classification margin to second-best class."];
    end

    % Cross-check against folder/filename label if present
    trueLabel = "Unknown (External)";
    for c = 1:numel(classNames)
        tag = char(classNames(c));
        if contains(folder, tag, 'IgnoreCase', true) || contains(baseName, tag, 'IgnoreCase', true)
            trueLabel = string(tag);
            break;
        end
    end

    % Compile Report
    credibilityReport.FileName         = baseName;
    credibilityReport.FilePath         = bilPath;
    credibilityReport.RawDimensions    = [rawH, rawW, rawB];
    credibilityReport.TargetCanvas     = [targetH, targetW];
    credibilityReport.CanvasFit        = ~exceedsCanvas;
    credibilityReport.PredictedClass   = string(predictedLabel);
    credibilityReport.Confidence_Pct   = confidence;
    credibilityReport.SeparationMargin = margin;
    credibilityReport.CredibilityTier  = credibilityTier;
    credibilityReport.TrueLabel        = trueLabel;
    credibilityReport.AuditPassed      = auditPassed;
    credibilityReport.AuditNotes       = auditNotes;

    fprintf('\n--- Task 8: Inference Result ---\n');
    fprintf('File                : %s.bil\n', baseName);
    fprintf('Raw Dimensions      : [%d x %d x %d]\n', rawH, rawW, rawB);
    fprintf('Canvas Status       : Target [%d x %d] -> ', targetH, targetW);
    if exceedsCanvas, fprintf('EXCEEDED (center-cropped)\n'); else, fprintf('PASSED (fits canvas)\n'); end
    fprintf('Predicted Polymer   : %s (%.1f%% confidence)\n', char(predictedLabel), confidence);
    fprintf('Credibility Tier    : %s\n', credibilityTier);
    if trueLabel ~= "Unknown (External)"
        fprintf('Ground Truth        : %s\n', trueLabel);
    end
    for c = 1:numel(classNames)
        fprintf('  %-6s : %5.1f%%\n', char(classNames(c)), probabilities(c) * 100);
    end

    % 5. Visualization
    if showPlot
        scale01 = @(x) (x - min(x(:))) ./ (max(x(:)) - min(x(:)) + eps);
        figPred = figure('Name', 'Task 8: Unseen Specimen Classification', 'Position', [120, 120, 800, 340], 'Color', 'w');

        subplot(1, 2, 1);
        b1 = min(2, size(procCube, 3));
        b2 = min(5, size(procCube, 3));
        b3 = size(procCube, 3);
        rgb = cat(3, scale01(procCube(:,:,b1)), scale01(procCube(:,:,b2)), scale01(procCube(:,:,b3)));
        image(rgb); axis image off;
        title(sprintf('Specimen: %s\nPredicted: %s (%.1f%%)', ...
            strrep(baseName, '_', '\_'), char(predictedLabel), confidence), 'FontWeight', 'bold');

        subplot(1, 2, 2);
        classNamesCell = cellstr(string(classNames));
        bChart = bar(categorical(classNamesCell, classNamesCell), probabilities * 100, ...
            'FaceColor', [0.15, 0.45, 0.75]);
        ylabel('Probability (%)'); xlabel('Polymer'); ylim([0 115]); grid on;
        title(sprintf('Class Probabilities\nTier: %s', credibilityTier), 'FontWeight', 'normal');

        xtips = bChart.XEndPoints;
        ytips = bChart.YEndPoints;
        labels = arrayfun(@(x) sprintf('%.1f%%', x), probabilities * 100, 'UniformOutput', false);
        text(xtips, ytips + 3, labels, 'HorizontalAlignment', 'center', 'FontSize', 9, 'FontWeight', 'bold');

        plotFile = fullfile(plotsDir, 'task8_unseen_prediction.png');
        exportgraphics(figPred, plotFile, 'Resolution', 300);
        drawnow;
        fprintf('Saved: %s\n', plotFile);
    end
end
