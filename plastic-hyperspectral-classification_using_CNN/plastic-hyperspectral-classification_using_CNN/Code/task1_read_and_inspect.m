function metadataTable = task1_read_and_inspect(datasetDir, resultsDir, plotsDir)
% TASK1_READ_AND_INSPECT Reads all hyperspectral cubes from the dataset,
% extracts metadata (dimensions, scan groups, wavelengths), and plots representative
% pseudo-RGB images alongside pixel spectra.

    codeDir    = fileparts(mfilename('fullpath'));
    if isempty(codeDir), codeDir = pwd; end
    projectDir = fileparts(codeDir);

    if nargin < 1 || isempty(datasetDir), datasetDir = fullfile(projectDir, 'Dataset'); end
    if nargin < 2 || isempty(resultsDir), resultsDir = fullfile(projectDir, 'Results'); end
    if nargin < 3 || isempty(plotsDir),   plotsDir   = fullfile(resultsDir, 'Plots');   end

    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
    if ~exist(plotsDir, 'dir'),   mkdir(plotsDir);   end
    addpath(codeDir);

    classes     = {'HDPE', 'PET', 'PP', 'PS'};
    wavelengths = linspace(900, 1700, 168)';
    records     = [];

    % Scan dataset directories and extract cube dimensions
    for c = 1:numel(classes)
        clsName  = classes{c};
        bilFiles = dir(fullfile(datasetDir, clsName, '*.bil'));

        for f = 1:numel(bilFiles)
            [~, baseName] = fileparts(bilFiles(f).name);
            bilPath = fullfile(datasetDir, clsName, [baseName, '.bil']);
            hdrPath = fullfile(datasetDir, clsName, [baseName, '.hdr']);

            [cube, meta] = readBilCube(bilPath, hdrPath);
            if isfield(meta, 'wavelengths') && ~isempty(meta.wavelengths)
                wavelengths = meta.wavelengths;
            end

            token = regexp(baseName, '^(scan\d+)', 'tokens', 'once');
            if isempty(token)
                scanGroup = baseName;
            else
                scanGroup = [clsName '_' token{1}];
            end

            rec.FileName  = baseName;
            rec.FilePath  = bilPath;
            rec.BilPath   = bilPath;
            rec.HdrPath   = hdrPath;
            rec.Class     = string(clsName);
            rec.Polymer   = string(clsName);
            rec.ScanGroup = string(scanGroup);
            [rec.Rows, rec.Cols, rec.Bands] = size(cube);
            rec.Height    = rec.Rows;
            rec.Width     = rec.Cols;
            records       = [records; rec]; %#ok<AGROW>
        end
    end

    if isempty(records)
        error('task1_read_and_inspect:NoData', 'No .bil files found in %s', datasetDir);
    end

    metadataTable = struct2table(records);
    metadataTable.Class   = categorical(metadataTable.Class, classes);
    metadataTable.Polymer = categorical(metadataTable.Polymer, classes);

    fprintf('\n--- Task 1: Dataset Summary ---\n');
    fprintf('Total Cubes: %d | Spatial Range: [%d-%d] x [%d-%d] | Bands: %d\n', ...
        height(metadataTable), min(metadataTable.Rows), max(metadataTable.Rows), ...
        min(metadataTable.Cols), max(metadataTable.Cols), metadataTable.Bands(1));

    % Plot representative pseudo-RGB (bands 30, 20, 10) and center-pixel spectra
    scale01 = @(x) (x - min(x(:))) ./ (max(x(:)) - min(x(:)) + eps);
    fig = figure('Name', 'Task 1: Pseudo-RGB & Spectral Signatures', 'Position', [100, 100, 1050, 480], 'Color', 'w');

    for c = 1:numel(classes)
        sampleIdx = find(metadataTable.Class == classes{c}, 1);
        cube = readBilCube(metadataTable.FilePath{sampleIdx}, metadataTable.HdrPath{sampleIdx});
        rgb  = cat(3, scale01(cube(:,:,30)), scale01(cube(:,:,20)), scale01(cube(:,:,10)));

        subplot(2, 4, c);
        image(rgb); axis image off;
        title(classes{c}, 'FontWeight', 'bold');

        subplot(2, 4, c + 4);
        centerPix = squeeze(cube(round(end/2), round(end/2), :));
        plot(wavelengths, centerPix, 'LineWidth', 1.5);
        grid on; xlabel('Wavelength (nm)'); ylabel('Intensity');
        title([classes{c} ' Spectrum'], 'FontWeight', 'normal');
    end

    plotFile = fullfile(plotsDir, 'task1_pseudoRGB_and_spectra.png');
    exportgraphics(fig, plotFile, 'Resolution', 300);
    drawnow;

    save(fullfile(resultsDir, 'task1_metadata.mat'), 'metadataTable', 'classes', 'wavelengths');
    fprintf('Saved: %s\n', plotFile);
end
