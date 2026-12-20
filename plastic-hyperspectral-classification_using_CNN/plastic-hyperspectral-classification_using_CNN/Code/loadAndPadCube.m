function procCube = loadAndPadCube(filePath)
% LOADANDPADCUBE Datastore custom reader. Loads a raw BIL cube, applies cached
% PCA band extraction, training z-score normalization, and spatial zero-padding.

    if nargin < 1 || isempty(filePath)
        error('loadAndPadCube:MissingInput', 'File path argument is required.');
    end
    filePath = char(filePath);

    if ~isfile(filePath)
        error('loadAndPadCube:MissingFile', 'File not found: %s', filePath);
    end

    persistent cachedSettings
    if isempty(cachedSettings)
        codeDir = fileparts(mfilename('fullpath'));
        if isempty(codeDir), codeDir = pwd; end
        settingsFile = fullfile(fileparts(codeDir), 'Model', 'preprocessing_settings.mat');

        if ~isfile(settingsFile)
            error('loadAndPadCube:MissingSettings', ...
                'Preprocessing settings not found at %s. Run Task 2/3 first.', settingsFile);
        end
        loaded = load(settingsFile);
        if isfield(loaded, 'settings')
            cachedSettings = loaded.settings;
        else
            cachedSettings = loaded;
        end
    end

    [dirPath, fileName] = fileparts(filePath);
    hdrPath = fullfile(dirPath, [fileName, '.hdr']);

    rawCube  = readBilCube(filePath, hdrPath);
    procCube = padAndNormalizeCube(rawCube, cachedSettings);
end
