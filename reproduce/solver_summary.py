"""Recompute the preregistered numerical 12+12 versus rPIE comparison by object."""
import csv
from pathlib import Path
from statistics import mean

SOURCE = Path(__file__).resolve().parents[1] / 'evidence/scan'


def rows(name):
    with (SOURCE/name).open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


if __name__ == '__main__':
    cases = rows('simulation_runs.csv')
    reference = rows('simulation_pairs.csv')
    if len(reference) != 32 or len(cases) != 2*3*32 or len({r['id'] for r in reference})!=32:
        raise ValueError('Changed number of objects or initializations')
    measurements = []
    for item in reference:
        scores = []
        init_sets = []
        for method,column in [('R_to_A_12','complex_rel_primary'),('evolution_8','complex_rel_comparator')]:
            group = [r for r in cases if r['method']==method and r['id']==item['id']]
            init_sets.append({r['init'] for r in group})
            if len(group)!=3 or len(init_sets[-1])!=3 or any(r['status']!='ok' for r in group):
                raise ValueError('Changed replication or solver failure')
            value=mean(float(r['complex_rel']) for r in group)
            if abs(value-float(item[column]))>1e-12:raise ValueError(item['id'])
            scores.append(value)
        if init_sets[0]!=init_sets[1] or (scores[0]<scores[1])!=(item['strict_win']=='True'):
            raise ValueError('Changed pairing')
        measurements.append(scores)
    primary,baseline=zip(*measurements)
    print(f'32 objects, 3 initializations each. Scaled rPIE {mean(baseline):.9f}; fixed 12+12 {mean(primary):.9f}.')
    print(f'Objects with lower aligned complex-field relative L2: {sum(a<b for a,b in measurements)}/32')
