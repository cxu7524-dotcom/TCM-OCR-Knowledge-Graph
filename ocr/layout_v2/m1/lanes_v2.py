"""Expand only across empty strips; never cross the seam."""


def expand(ink, limits, stop, margin):
    result = ink.copy()
    for edge in range(4):
        for _ in range(margin):
            trial = result.copy()
            trial[edge] += -1 if edge < 2 else 1
            if (edge < 2 and trial[edge] < limits[edge]) or (
                edge >= 2 and trial[edge] > limits[edge]
            ):
                break
            x, y, X, Y = result
            strips = (
                stop[y:Y, trial[0] : x],
                stop[trial[1] : y, x:X],
                stop[y:Y, X : trial[2]],
                stop[Y : trial[3], x:X],
            )
            if strips[edge].any():
                break
            result = trial
    return result
