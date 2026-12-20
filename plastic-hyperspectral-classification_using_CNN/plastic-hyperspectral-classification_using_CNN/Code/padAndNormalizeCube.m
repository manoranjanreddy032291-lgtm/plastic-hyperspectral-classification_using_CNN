function outCube = padAndNormalizeCube(rawCube, settings)
% PADANDNORMALIZECUBE Extracts selected PCA bands, applies training Z-score normalization,
% and centers the cube via zero-padding onto the target canvas [targetH x targetW].

    if isfield(settings, 'selectedBands')
        bands = settings.selectedBands;
    elseif isfield(settings, 'selectedBans')
        bands = settings.selectedBans;
    else
        error('padAndNormalizeCube:MissingBands', 'Selected band indices missing from settings.');
    end

    subCube = double(rawCube(:, :, bands));
    [rows, cols, numBands] = size(subCube);

    % Normalize using training set mean and standard deviation
    bMean = reshape(settings.bandMean(:), 1, 1, numBands);
    bStd  = reshape(max(settings.bandStd(:), 1e-6), 1, 1, numBands);
    normCube = (subCube - bMean) ./ bStd;

    % Target canvas dimensions (default 68 x 73)
    targetH = 68;
    targetW = 73;
    if isfield(settings, 'targetHeight') && isfield(settings, 'targetWidth')
        targetH = settings.targetHeight;
        targetW = settings.targetWidth;
    elseif isfield(settings, 'targetSize')
        targetH = settings.targetSize(1);
        targetW = settings.targetSize(2);
    end

    if rows > targetH || cols > targetW
        error('padAndNormalizeCube:ExceedsCanvas', ...
            'Cube dimensions [%dx%d] exceed target canvas [%dx%d].', rows, cols, targetH, targetW);
    end

    % Centered zero-padding (zeros represent the training mean in normalized space)
    outCube = zeros(targetH, targetW, numBands, 'single');
    padTop  = floor((targetH - rows) / 2);
    padLeft = floor((targetW - cols) / 2);
    outCube((padTop + 1):(padTop + rows), (padLeft + 1):(padLeft + cols), :) = single(normCube);
end
