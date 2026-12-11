"""Export Viterbi state sequences for B4 word models."""

import json
from pathlib import Path

import pandas as pd


def export_state_paths(model, records, sequences, output):
    """Save per-record state paths and a compact state-occupancy table."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths, occupancy = [], []
    for row, sequence in zip(records.itertuples(index=False), sequences):
        log_probability, states = model.viterbi(sequence, row.label)
        states = [int(state) for state in states]
        counts = {state: states.count(state) for state in range(model.config.n_states)}
        paths.append({'path': str(row.path), 'speaker': str(row.speaker),
                      'word': str(row.label), 'frames': len(states),
                      'log_probability': float(log_probability),
                      'states': json.dumps(states)})
        for state, count in counts.items():
            occupancy.append({'path': str(row.path), 'speaker': str(row.speaker),
                              'word': str(row.label), 'state': state,
                              'frames': count,
                              'fraction': count / max(len(states), 1)})
    pd.DataFrame(paths).to_csv(output / 'viterbi_state_paths.csv', index=False)
    pd.DataFrame(occupancy).to_csv(output / 'viterbi_state_occupancy.csv', index=False)
