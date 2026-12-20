function [predictedLabel, probabilities, credibilityReport] = classify_unseen_image(bilPath, hdrPath)
% CLASSIFY_UNSEEN_IMAGE Predicts the polymer class of an unseen hyperspectral cube.
% Submission Deliverable #8 wrapper function routing directly to task8_classify_unseen_image.

    if nargin < 1, bilPath = []; end
    if nargin < 2, hdrPath = []; end

    [predictedLabel, probabilities, credibilityReport] = task8_classify_unseen_image(bilPath, hdrPath);
end
