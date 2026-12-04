"""Explicit, checkpoint-recorded input scale outside the unchanged network."""
from torch import nn

class FixedInputScale(nn.Module):
    def __init__(self, network, multiplier):
        super().__init__()
        self.network = network
        self.multiplier = float(multiplier)
        if not self.multiplier > 0:
            raise ValueError('Input multiplier must be positive')

    def forward(self, cached_input):
        # Cache already contains crop -> resize -> count threshold -> normalization.
        # Undo the recorded normalization once. Do not apply threshold again.
        return self.network(cached_input * self.multiplier)

def input_multiplier(config, cache_metadata):
    policy = config['input_policy']
    if policy['name'] != 'restore_preprocessed_count_scale':
        raise ValueError(f'Unknown input policy: {policy}')
    recorded = float(cache_metadata['scales']['input_divisor'])
    if float(policy['multiplier']) != recorded:
        raise ValueError('Input multiplier does not match verified cache provenance')
    return recorded
