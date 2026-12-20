function [cube, meta] = readBilCube(bilFile, hdrFile)
% READBILCUBE Reads an ENVI/Specim hyperspectral .bil binary cube and parses its .hdr header.

    if nargin < 1 || isempty(bilFile)
        % Standalone execution fallback: locate a sample .bil file or prompt user
        codeDir = fileparts(mfilename('fullpath'));
        if isempty(codeDir), codeDir = pwd; end
        projectDir = fileparts(codeDir);
        datasetDir = fullfile(projectDir, 'Dataset');

        sampleFiles = dir(fullfile(datasetDir, '**', '*.bil'));
        if ~isempty(sampleFiles)
            bilFile = fullfile(sampleFiles(1).folder, sampleFiles(1).name);
            fprintf('readBilCube: Standalone run detected. Testing on sample:\n  %s\n', bilFile);
        else
            [fName, fPath] = uigetfile('*.bil', 'Select a .bil hyperspectral file');
            if isequal(fName, 0)
                error('readBilCube:MissingInput', 'bilFile is required. Pass the path to a .bil file, e.g. readBilCube(bilPath).');
            end
            bilFile = fullfile(fPath, fName);
        end
    end


    if nargin < 2 || isempty(hdrFile)
        [folder, baseName] = fileparts(bilFile);
        hdrFile = fullfile(folder, [baseName, '.hdr']);
    end

    if ~isfile(hdrFile)
        error('readBilCube:MissingHDR', 'Header file not found: %s', hdrFile);
    end

    hdrText = fileread(hdrFile);

    % Parse spatial and spectral dimensions
    lines   = parseScalar(hdrText, 'lines', []);
    samples = parseScalar(hdrText, 'samples', []);
    bands   = parseScalar(hdrText, 'bands', 168);

    if isempty(lines) || isempty(samples)
        error('readBilCube:InvalidDims', 'Missing lines or samples in %s', hdrFile);
    end

    % Parse binary layout parameters
    offset     = parseScalar(hdrText, 'header offset', 0);
    interleave = lower(parseString(hdrText, 'interleave', 'bil'));
    dataTypeID = parseScalar(hdrText, 'data type', 12);
    byteOrder  = parseScalar(hdrText, 'byte order', 0);

    % Map ENVI data types to MATLAB multibandread precision
    if contains(lower(hdrText), 'uint16')
        precision = 'uint16=>double';
    elseif contains(lower(hdrText), 'int16')
        precision = 'int16=>double';
    elseif contains(lower(hdrText), 'float')
        precision = 'single=>double';
    else
        switch dataTypeID
            case 1,  precision = 'uint8=>double';
            case 2,  precision = 'int16=>double';
            case 3,  precision = 'int32=>double';
            case 4,  precision = 'single=>double';
            case 5,  precision = 'double=>double';
            case 12, precision = 'uint16=>double';
            case 13, precision = 'uint32=>double';
            otherwise, precision = 'uint16=>double';
        end
    end

    if byteOrder == 1
        machfmt = 'ieee-be';
    else
        machfmt = 'ieee-le';
    end

    % Extract calibrated wavelengths if present in header, else default to 900-1700 nm
    meta.lines = lines;
    meta.samples = samples;
    meta.bands = bands;
    meta.interleave = interleave;
    meta.precision = precision;
    meta.byteOrder = machfmt;
    meta.wavelengths = parseWavelengths(hdrText, bands);

    if isempty(meta.wavelengths)
        meta.wavelengths = linspace(900, 1700, bands)';
        meta.wavelengthSource = 'Uniform 900-1700 nm grid';
    else
        meta.wavelengthSource = 'HDR Metadata';
    end

    cube = multibandread(bilFile, [lines, samples, bands], precision, offset, interleave, machfmt);
end

function val = parseScalar(txt, key, defaultVal)
    tok = regexp(txt, ['(?i)\<' key '\>\s*=\s*([0-9]+)'], 'tokens', 'once');
    if isempty(tok)
        val = defaultVal;
    else
        val = str2double(tok{1});
    end
end

function str = parseString(txt, key, defaultStr)
    tok = regexp(txt, ['(?i)\<' key '\>\s*=\s*([a-zA-Z0-9_]+)'], 'tokens', 'once');
    if isempty(tok)
        str = defaultStr;
    else
        str = strtrim(tok{1});
    end
end

function wl = parseWavelengths(txt, bands)
    tok = regexp(txt, '(?i)wavelength\s*=\s*\{([^}]+)\}', 'tokens', 'once');
    if isempty(tok)
        nums = regexp(txt, '(?i)wavelength[^\n]*\n([0-9\.\,\s\n]+)', 'tokens', 'once');
        if isempty(nums), wl = []; return; end
        vals = str2num(nums{1}); %#ok<ST2NM>
    else
        vals = str2num(tok{1}); %#ok<ST2NM>
    end
    if numel(vals) == bands
        wl = vals(:);
    else
        wl = [];
    end
end
