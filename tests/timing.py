"""Time measurements for the cost tests, shared by the test files (``pythonpath = ["tests"]``)."""

import gc
import time
from collections.abc import Callable


def timed(function: Callable[..., object], *args: object) -> float:
    """Seconds one call takes."""
    # The garbage collector stays off while the clock runs. It starts when allocations pass a count,
    # not when the measured code asks, and a full collection walks every live object of the process,
    # those other tests left behind included: a pause whose cost depends on the heap, not on the input,
    # landing in one run and not the other, which breaks the ratio of a linearity test. The collection
    # before clears the garbage of earlier runs, so it isn't charged to this one.
    gc.collect()
    gc.disable()
    try:
        started = time.perf_counter()
        function(*args)
        return time.perf_counter() - started
    finally:
        gc.enable()


def relative(function: Callable[[object], object], subject: object, reference: object, runs: int = 3) -> float:
    """How many times longer ``subject`` takes than ``reference``: the best of ``runs`` each.

    A ratio, not seconds, so the test doesn't depend on the machine. The two are measured in turn,
    not one series after the other: a laptop changes its clock speed within seconds, and a series that
    runs at another speed than the other is a ratio of the machine, not of the code."""
    best_subject = best_reference = float("inf")
    for _ in range(runs):
        best_subject = min(best_subject, timed(function, subject))
        best_reference = min(best_reference, timed(function, reference))
    return best_subject / best_reference


# Linearity is tested against 4 times the input, not twice: linear gives about 4 and quadratic 16.
# Against twice (2 and 4, a bound of 2.6) a laptop's noise failed linear shapes now and then. Measured
# at 4 times on a laptop, linear shapes gave 3.5 to 6.4 (the short run gets the turbo clock, the long
# one a hotter CPU, so the noise leans upwards). 8 is twice linear and half of quadratic: a quadratic
# part that is half the cost at the smaller size already gives 10.
GROWTH_BOUND = 8


def growth(function: Callable[[object], object], small: object, large: object, runs: int = 3) -> float:
    """How much longer ``large`` (4 times ``small``) takes than ``small``: about 4 when linear."""
    return relative(function, large, small, runs)
