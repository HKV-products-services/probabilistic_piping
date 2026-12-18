from dataclasses import field

from pydantic.dataclasses import dataclass


@dataclass
class ProbResult:
    """
    A class to represent the result of a probabilistic analysis.

    Attributes
    h : float
        Water level.
    prob_cond : float
        Conditional probability of failure.
    converged : bool
        Indicates whether the analysis has converged.
    z_val : float or None
        Value of the limit state function.
    physical_design : dict of str to float or None
        Physical space design point.
    standard_design : dict of str to float or None
        Standard space design point.
    importancefactors : dict of str to float or None
        Importance factors.
    functionevals : int
        Number of function evaluations.
    mechanism : str or None
        Type of the limit state function.
    message : str or None
        Explanation when the analysis needed recovery or found no failures,
        otherwise None. A FORM result that is recovered from the solver error
        is built in the best evaluated point: the point closest to the origin
        among the points within the limit state tolerance, otherwise the point
        closest to the limit state. It is not reliable when converged is False.
        A constant limit state function can then give a probability of about
        0.5 with Cobyla. A simulation without failures has prob_cond 0 and converged
        False, and z_val, physical_design, standard_design and importancefactors
        are None. A simulation in which every sample fails has prob_cond 1 and
        the same None fields, because there is no design point.

    Notes
    -----
    A simulation result follows the FORM convention: the importance factors are
    -u*/beta and the design point lies on the limit state. The direction is
    taken from the mean of the failure domain. Above a failure probability of
    0.5 this mean approaches the distribution mean as the probability nears 1,
    so the direction becomes mostly noise and strong variables can differ from
    FORM.
    """

    h: float
    prob_cond: float
    converged: bool = False
    z_val: float | None = None
    physical_design: dict[str, float] | None = None
    standard_design: dict[str, float] | None = None
    importancefactors: dict[str, float] | None = None
    functionevals: int = 0
    mechanism: str | None = None
    message: str | None = None


@dataclass(config={"arbitrary_types_allowed": True})
class ProbResults:
    """
    A class to represent the results of probabilistic analysis.

    Attributes
    ----------
    results : list of ProbResult
        A list to store instances of ProbResult, initialized as an empty list.
    """

    results: list[ProbResult] = field(default_factory=list)
