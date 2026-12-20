%% MAIN PIPELINE (TASKS 1 TO 4): Portable, Safe, and Verified Data Pipeline
clc; clear; close all;
% Problem 1 Fix: Dynamic relative path resolution (works on PC & MATLAB Drive)
codeDir    = fileparts(mfilename('fullpath'));
if isempty(codeDir), codeDir = pwd; end
projectDir = fileparts(codeDir);
datasetDir = fullfile(projectDir, 'Dataset');
resultsDir = fullfile(projectDir, 'Results');
plotsDir   = fullfile(resultsDir, 'Plots');
modelDir   = fullfile(projectDir, 'Model');
if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
if ~exist(plotsDir, 'dir'),   mkdir(plotsDir);   end
if ~exist(modelDir, 'dir'),   mkdir(modelDir);   end
addpath(codeDir);

%% ================= TASK 1: Read & Inspect Hyperspectral Data =================
classNames = {'HDPE', 'PET', 'PP', 'PS'};
fileList = {}; labelList = {}; heightList = []; widthList = []; bandList = []; scanGroup = {};
wavelengths = []; wavelengthSource = '';
for c = 1:numel(classNames)
    clsFolder = fullfile(datasetDir, classNames{c});
    bilFiles  = dir(fullfile(clsFolder, '*.bil'));
    for k = 1:numel(bilFiles)
        bPath = fullfile(clsFolder, bilFiles(k).name);
        [~, bName, ~] = fileparts(bilFiles(k).name);
        hPath = fullfile(clsFolder, [bName, '.hdr']);
        [cube, meta] = readBilCube(bPath, hPath);
        if isempty(wavelengths)
            wavelengths      = meta.wavelengths;
            wavelengthSource = meta.wavelengthSource;
        end
        tok = regexp(bName, '^(scan\d+)', 'tokens', 'once');
        if isempty(tok), sGrp = bName; else, sGrp = [classNames{c} '_' tok{1}]; end
        fileList{end+1, 1}   = bPath; %#ok<SAGROW>
        labelList{end+1, 1}  = classNames{c}; %#ok<SAGROW>
        heightList(end+1, 1) = size(cube, 1); %#ok<SAGROW>
        widthList(end+1, 1)  = size(cube, 2); %#ok<SAGROW>
        bandList(end+1, 1)   = size(cube, 3); %#ok<SAGROW>
        scanGroup{end+1, 1}  = sGrp; %#ok<SAGROW>
    end
end
metadataTable = table(fileList, categorical(labelList, classNames), heightList, widthList, bandList, string(scanGroup), ...
    'VariableNames', {'FilePath', 'Polymer', 'Height', 'Width', 'Bands', 'ScanGroup'});
fprintf('=== TASK 1: DATASET & HDR METADATA VERIFICATION ===\n');
fprintf('Total Cubes: %d | Max Size: [%d x %d] | Bands: %d\n', ...
    height(metadataTable), max(heightList), max(widthList), unique(bandList));
fprintf('Wavelength Calibration Source: %s\n\n', wavelengthSource);

%% ======== TASK 2: Scan-Grouped Stratified Split & Training-Only PCA ========
rng(43, 'twister');
splitCol = strings(height(metadataTable), 1);
for c = 1:numel(classNames)
    idx = find(metadataTable.Polymer == classNames{c});
    uScans = unique(metadataTable.ScanGroup(idx), 'stable');
    uScans = uScans(randperm(numel(uScans)));
    % Guarantee at least 1 scan group in Val and Test, then match 70/15/15 as closely as possible
    nTr = 0; nVal = 0; totalCls = numel(idx);
    for g = 1:numel(uScans)
        gIdx = idx(metadataTable.ScanGroup(idx) == uScans(g));
        remGroups = numel(uScans) - g;
        if nTr < round(0.70 * totalCls) && remGroups >= 2
            splitCol(gIdx) = "Train"; nTr = nTr + numel(gIdx);
        elseif nVal < round(0.15 * totalCls) && remGroups >= 1
            splitCol(gIdx) = "Validation"; nVal = nVal + numel(gIdx);
        else
            splitCol(gIdx) = "Test";
        end
    end
end
metadataTable.Split = categorical(splitCol, ["Train", "Validation", "Test"]);

% Problem 3 Fix: Report exact split counts and percentages per class
fprintf('=== TASK 2: ACTUAL SCAN-GROUPED SPLIT COUNTS & PERCENTAGES ===\n');
for c = 1:numel(classNames)
    cMask = metadataTable.Polymer == classNames{c};
    nTot = sum(cMask);
    nTr  = sum(cMask & metadataTable.Split == "Train");
    nVa  = sum(cMask & metadataTable.Split == "Validation");
    nTe  = sum(cMask & metadataTable.Split == "Test");
    assert(nTr > 0 && nVa > 0 && nTe > 0, 'Empty split detected for %s!', classNames{c});
    fprintf('  %-5s : Train = %2d (%5.1f%%) | Val = %2d (%5.1f%%) | Test = %2d (%5.1f%%) | Total = %2d\n', ...
        classNames{c}, nTr, 100*nTr/nTot, nVa, 100*nVa/nTot, nTe, 100*nTe/nTot, nTot);
end
nTrAll = sum(metadataTable.Split == "Train");
nVaAll = sum(metadataTable.Split == "Validation");
nTeAll = sum(metadataTable.Split == "Test");
NAll   = height(metadataTable);
fprintf('  TOTAL : Train = %3d (%5.1f%%) | Val = %2d (%5.1f%%) | Test = %2d (%5.1f%%) | Total = %3d\n\n', ...
    nTrAll, 100*nTrAll/NAll, nVaAll, 100*nVaAll/NAll, nTeAll, 100*nTeAll/NAll, NAll);

% Fit PCA on Training Data Only
trainIdx = find(metadataTable.Split == "Train");
sampledPixels = [];
for i = 1:numel(trainIdx)
    cube = readBilCube(metadataTable.FilePath{trainIdx(i)});
    pix  = reshape(cube, [], size(cube, 3));
    step = max(1, floor(size(pix, 1) / 250));
    sampledPixels = [sampledPixels; pix(1:step:end, :)]; %#ok<AGROW>
end

[coeff, ~, ~, ~, explained] = pca(zscore(sampledPixels));
bandImportance = sum(abs(coeff(:, 1:10)) .* (explained(1:10)' / 100), 2);
[~, sortIdx]   = sort(bandImportance, 'descend');
selectedBands  = sort(sortIdx(1:10))';

save(fullfile(resultsDir, 'task2_split_and_pca.mat'), ...
    'metadataTable', 'selectedBands', 'explained', 'wavelengths', 'wavelengthSource');

%% ======== TASK 3: Numerically Safe Normalization & Fixed Padding ========
sumPix = zeros(1, 10); sumSqPix = zeros(1, 10); totalPix = 0;
for i = 1:numel(trainIdx)
    cube = readBilCube(metadataTable.FilePath{trainIdx(i)});
    sub  = reshape(double(cube(:, :, selectedBands)), [], 10);
    sumPix   = sumPix   + sum(sub, 1);
    sumSqPix = sumSqPix + sum(sub.^2, 1);
    totalPix = totalPix + size(sub, 1);
end
% Problem 5 Fix: Clamp variance >= 0 before sqrt, and floor std >= 1e-6
bandMean = sumPix / totalPix;
bandVar  = max((sumSqPix / totalPix) - (bandMean .^ 2), 0);
bandStd  = max(sqrt(bandVar), 1e-6);
settings.selectedBands    = selectedBands;
settings.wavelengths      = wavelengths(selectedBands);
settings.wavelengthSource = wavelengthSource;
settings.bandMean         = bandMean;
settings.bandStd          = bandStd;
settings.targetHeight     = max(metadataTable.Height); % 68
settings.targetWidth      = max(metadataTable.Width);  % 73
settings.classNames       = classNames;
save(fullfile(modelDir, 'preprocessing_settings.mat'), 'settings');

%% ======== TASK 4: Build & Verify Portable ImageDatastores ========
clear loadAndPadCube; % Clear persistent cache so fresh settings are loaded
customReader = @(fPath) loadAndPadCube(fPath);
trMask = metadataTable.Split == "Train";
vaMask = metadataTable.Split == "Validation";
teMask = metadataTable.Split == "Test";
trainImds = imageDatastore(metadataTable.FilePath(trMask), 'FileExtensions', '.bil', 'Labels', metadataTable.Polymer(trMask), 'ReadFcn', customReader);
valImds   = imageDatastore(metadataTable.FilePath(vaMask), 'FileExtensions', '.bil', 'Labels', metadataTable.Polymer(vaMask), 'ReadFcn', customReader);
testImds  = imageDatastore(metadataTable.FilePath(teMask), 'FileExtensions', '.bil', 'Labels', metadataTable.Polymer(teMask), 'ReadFcn', customReader);
sampleTensor = readimage(trainImds, 1);
fprintf('=== TASK 4: DATASTORE VERIFICATION ===\n');
fprintf('Verified Custom Reader Output Size: [%d x %d x %d] (%s)\n', ...
    size(sampleTensor,1), size(sampleTensor,2), size(sampleTensor,3), class(sampleTensor));
save(fullfile(resultsDir, 'task4_datastores.mat'), 'trainImds', 'valImds', 'testImds', 'metadataTable');
