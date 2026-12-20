function [trainImds, valImds, testImds, splitSummaryTable] = task4_create_datastores(metadataTable, settings, resultsDir, modelDir)
% TASK4_CREATE_DATASTORES Builds MATLAB imageDatastore objects for training,
% validation, and test splits with the custom BIL reader loadAndPadCube.

    codeDir    = fileparts(mfilename('fullpath'));
    if isempty(codeDir), codeDir = pwd; end
    projectDir = fileparts(codeDir);

    if nargin < 3 || isempty(resultsDir), resultsDir = fullfile(projectDir, 'Results'); end
    if nargin < 4 || isempty(modelDir),   modelDir   = fullfile(projectDir, 'Model');   end

    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
    if ~exist(modelDir, 'dir'),   mkdir(modelDir);   end
    addpath(codeDir);

    if nargin < 1 || isempty(metadataTable)
        t2File = fullfile(resultsDir, 'task2_split_and_pca.mat');
        if ~isfile(t2File)
            error('task4_create_datastores:MissingTask2', 'task2_split_and_pca.mat not found. Run Task 2 first.');
        end
        loaded = load(t2File);
        metadataTable = loaded.metadataTable;
    end

    if nargin < 2 || isempty(settings)
        settingsFile = fullfile(modelDir, 'preprocessing_settings.mat');
        if ~isfile(settingsFile)
            error('task4_create_datastores:MissingSettings', 'preprocessing_settings.mat not found. Run Task 3 first.');
        end
        loaded = load(settingsFile);
        settings = loaded.settings;
    end

    % Separate partitions
    trainTbl = metadataTable(metadataTable.Split == "Train", :);
    valTbl   = metadataTable(metadataTable.Split == "Validation", :);
    testTbl  = metadataTable(metadataTable.Split == "Test", :);

    % Reset reader cache and bind reader function
    clear loadAndPadCube;
    customReader = @(fPath) loadAndPadCube(fPath);

    trainImds = imageDatastore(trainTbl.FilePath, 'FileExtensions', '.bil', 'Labels', trainTbl.Class, 'ReadFcn', customReader);
    valImds   = imageDatastore(valTbl.FilePath,   'FileExtensions', '.bil', 'Labels', valTbl.Class,   'ReadFcn', customReader);
    testImds  = imageDatastore(testTbl.FilePath,  'FileExtensions', '.bil', 'Labels', testTbl.Class,  'ReadFcn', customReader);

    % Verify sample tensor dimensions
    sampleTensor = readimage(trainImds, 1);
    fprintf('\n--- Task 4: Datastore Verification ---\n');
    fprintf('Reader Output Tensor: [%d x %d x %d] (%s)\n', ...
        size(sampleTensor, 1), size(sampleTensor, 2), size(sampleTensor, 3), class(sampleTensor));

    % Compile partition summary
    trCounts = countEachLabel(trainImds);
    vaCounts = countEachLabel(valImds);
    teCounts = countEachLabel(testImds);

    Polymer   = [string(trCounts.Label); "TOTAL"];
    Train_Cnt = [trCounts.Count; sum(trCounts.Count)];
    Val_Cnt   = [vaCounts.Count; sum(vaCounts.Count)];
    Test_Cnt  = [teCounts.Count; sum(teCounts.Count)];
    Total_Cnt = Train_Cnt + Val_Cnt + Test_Cnt;

    splitSummaryTable = table(Polymer, Train_Cnt, round(100 * Train_Cnt ./ Total_Cnt, 1), ...
        Val_Cnt, round(100 * Val_Cnt ./ Total_Cnt, 1), ...
        Test_Cnt, round(100 * Test_Cnt ./ Total_Cnt, 1), Total_Cnt, ...
        'VariableNames', {'Polymer', 'Train', 'Train_Pct', 'Validation', 'Val_Pct', 'Test', 'Test_Pct', 'Total'});

    disp(splitSummaryTable);

    save(fullfile(resultsDir, 'task4_datastores.mat'), 'trainImds', 'valImds', 'testImds', 'metadataTable');
    fprintf('Saved: Results/task4_datastores.mat\n');
end
