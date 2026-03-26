function idx = sample_categorical(p)
% PURPOSE: This function samples a categorical index with probabilities p.

% INPUTS:
% - p: (scalar) probabilities.

% OUTPUTS:
% - idx: (scalar) drawn index.

    u = rand;
    cp = cumsum(p);
    idx = find(u <= cp, 1, 'first');

end