"""Common selection rule used by both the result audit and the simulator."""


def select(rows, choice):
    rows = list(rows)
    best = min(rows, key=lambda row: (float(row['val_fm']), int(row['step'])))
    if choice == 'min':
        return best
    if choice != 'later':
        raise ValueError(choice)
    later = [r for r in rows if int(r['step']) > int(best['step'])]
    if not later:
        raise ValueError('No validation checkpoint follows the minimum')
    return min(
        later,
        key=lambda r: (abs(float(r['val_fm']) / float(best['val_fm']) - 1.045), int(r['step'])),
    )
