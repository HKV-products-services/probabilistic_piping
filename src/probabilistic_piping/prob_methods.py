"""Reliability analysis with openturns, independent of piping.

The module turns a limit state function into a failure probability with FORM,
Monte Carlo or directional sampling. Everything that depends on openturns and
its versions lives here.
"""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager

import numpy as np
import openturns as ot
import tqdm.auto as tqdm

from probabilistic_piping.prob_result import ProbResult

CalcOptions = Mapping[str, float | int | str]


def reliability_analysis(
    z: Callable[[np.ndarray], np.ndarray],
    distribution: ot.Distribution,
    calc_options: CalcOptions,
    *,
    h: float,
    mechanism: str,
    progress: bool = False,
    leave: bool = True,
    debug: bool = False,
) -> ProbResult:
    """
    Calculate the failure probability P(Z < 0).

    Parameters
    ----------
    z : Callable
        Limit state function. Takes an array of shape (n, d) with one point per
        row, in the order of the description of `distribution`, and returns the
        n values of Z. Failure is Z < 0.
    distribution : ot.Distribution
        Joint distribution of the stochasts, with their names as description.
    calc_options : dict of str to float or int or str
        Calculation options. "Rekentechniek" chooses the method: "FORM
        AbdoRackwitz", "FORM Cobyla", "Monte Carlo" or "DS <root strategy>
        <sampling strategy>". FORM also needs "FORM start". Other options are
        set on the openturns algorithm, see `set_calc_options`.
    h : float
        Water level, stored in the result.
    mechanism : str
        Type of the limit state function, stored in the result.
    progress : bool, optional
        If True, show a progress bar, by default False.
    leave : bool, optional
        If True, keep the progress bar after the calculation, by default True.
    debug : bool, optional
        If True, print the options that are set and recovered errors.

    Returns
    -------
    ProbResult
        Result of the calculation. A FORM result that did not reach the limit
        state within the tolerance is recovered, see `ProbResult.message`.

    Raises
    ------
    ValueError
        If "Rekentechniek" is unknown.
    Exception
        An error in `z` is raised as the original error. An error of the solver
        itself, such as the limit on the number of calls, is raised as openturns
        gives it.
    """
    description = list(distribution.getDescription())
    z_errors = _ZErrors()
    z_checked = z_errors.wrap(z)

    def z_sample(x: ot.Point) -> list[float]:
        return [z_checked(np.array([x], dtype=float))[0]]

    def z_vecsample(X: ot.Sample) -> np.ndarray:
        return np.asarray(z_checked(np.array(X, dtype=float)))[:, np.newaxis]

    otzfunc = ot.PythonFunction(len(description), 1, z_sample, func_sample=z_vecsample)
    otzfunc.setInputDescription(description)
    # Via een MemoizeFunction telt elke evaluatie mee in functionevals, ook
    # die voor de gradiënt van FORM: de PythonFunction zelf telt die niet.
    # Een punt dat al berekend is komt uit de cache en telt niet mee.
    otzfunc = ot.MemoizeFunction(otzfunc)
    otzfunc.clearHistory()

    # Falen is equivalent met Z < 0
    G = ot.CompositeRandomVector(otzfunc, ot.RandomVector(distribution))
    event = ot.ThresholdEvent(G, ot.Less(), 0.0)

    rekentechniek = str(calc_options["Rekentechniek"])
    if rekentechniek.startswith("FORM"):
        result, optimAlgo, message = _form(
            rekentechniek,
            calc_options,
            distribution,
            otzfunc,
            event,
            z_errors,
            progress,
            leave,
            debug,
        )
        prob_result = _FORM_prob_result(h, mechanism, optimAlgo, otzfunc, result)
        prob_result.message = message
        return prob_result
    if rekentechniek == "Monte Carlo" or rekentechniek.startswith("DS"):
        algo = _simulation(
            rekentechniek, calc_options, event, z_errors, progress, leave, debug
        )
        return _simulation_prob_result(h, mechanism, algo, otzfunc, distribution)
    raise ValueError(f"Onbekende rekentechniek '{rekentechniek}'")


class _ZErrors:
    """
    Keep the first error from the limit state function.

    OpenTURNS passes an error in the limit state function on as a RuntimeError,
    just like a failing solver. The original error is kept, so that it can be
    raised again after the solver fails.
    """

    def __init__(self) -> None:
        self.errors: list[Exception] = []

    def wrap(
        self, z: Callable[[np.ndarray], np.ndarray]
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Return `z` that keeps its errors."""

        def z_checked(X: np.ndarray) -> np.ndarray:
            try:
                return z(X)
            except Exception as e:
                self.errors.append(e)
                raise

        return z_checked

    def raise_first(self) -> None:
        """Raise the first kept error, if any."""
        if self.errors:
            raise self.errors[0] from None

    @contextmanager
    def original_error(self) -> Iterator[None]:
        """Raise the original error instead of the openturns error."""
        try:
            yield
        except Exception:
            self.raise_first()
            raise


def _form(
    rekentechniek: str,
    calc_options: CalcOptions,
    distribution: ot.Distribution,
    otzfunc: ot.MemoizeFunction,
    event: ot.ThresholdEvent,
    z_errors: _ZErrors,
    progress: bool,
    leave: bool,
    debug: bool,
) -> tuple[ot.FORMResult, ot.AbdoRackwitz | ot.Cobyla, str | None]:
    """
    Run FORM and recover the result if the solver misses the limit state.

    The steps:

    1. the starting point of the solver, according to "FORM start";
    2. the solver (AbdoRackwitz or Cobyla) with the calculation options;
    3. the calculation; if the solver does not reach the limit state within
       the tolerance, the result is recovered in the best evaluated point;
    4. for AbdoRackwitz the status check afterwards.

    Returns
    -------
    tuple of ot.FORMResult, ot.AbdoRackwitz or ot.Cobyla, str or None
        FORM result, the solver, and the error message if the result was
        recovered, otherwise None.
    """
    # Een fout in de z-functie geeft ook hier de oorspronkelijke fout
    startmethod = str(calc_options["FORM start"])
    with z_errors.original_error():
        startpoint = get_FORM_startpoint(distribution, otzfunc, method=startmethod)
    # De solver volgt uit de rekentechniek, bijv. "FORM AbdoRackwitz"
    _, algoname = rekentechniek.split(" ")
    optimAlgo = getattr(ot, algoname)()
    set_calc_options(optimAlgo, calc_options, debug)
    if algoname == "AbdoRackwitz":
        # Vanaf openturns 1.28 geeft AbdoRackwitz zelf een fout als de
        # iteraties op zijn (status FAILURE). FORM komt dan niet aan zijn
        # toets op de grenstoestand toe en heeft geen punt om te
        # herstellen. Zet de statuscheck uit, zodat het punt zoals
        # voorheen naar die toets gaat. Dit zet ook de andere fouten van
        # de solver uit: die geven we na de berekening alsnog, zie
        # "Statuscheck van AbdoRackwitz" hieronder.
        optimAlgo.setCheckStatus(False)
    optimAlgo.setStartingPoint(startpoint)
    algo = ot.FORM(optimAlgo, event)
    # De voortgangsbalk telt de stappen van de solver: Cobyla meldt
    # voortgang per aanroep van de z-functie, AbdoRackwitz per iteratie
    if algoname == "Cobyla":
        max_iter = optimAlgo.getMaximumCallsNumber()
    else:
        max_iter = optimAlgo.getMaximumIterationNumber()

    with tqdm.tqdm(
        desc=rekentechniek,
        disable=(not progress),
        leave=leave,
        total=max_iter,
    ) as pbar:
        set_pbar = lambda _: pbar.update(1)  # noqa: E731
        optimAlgo.setProgressCallback(set_pbar)
        # Op basis van de volgende pull request:
        #  - https://github.com/openturns/openturns/pull/2561
        # Wordt vanaf openturns 1.23 een error gegeneerd op:
        #  - residual <= factor * limitStateTolerance
        message = None
        # Alleen de evaluaties van de solver; de geschiedenis telt elke
        # aanroep, ook die uit de cache, net als de solver zelf
        otzfunc.clearHistory()
        try:
            algo.run()
            result = algo.getResult()
        except Exception as e:
            # Herstel alleen als de solver klaar is, maar de
            # grenstoestand niet binnen de tolerantie ligt:
            #  - FORM gaf de fout na de solver en bewaart zijn punt;
            #  - Cobyla vond geen punt (vanaf openturns 1.28), zonder
            #    dat het aantal aanroepen op was.
            # Een fout in de z-functie of van de solver zelf gaat door.
            # Het herstelde resultaat ligt in het beste punt uit de
            # evaluaties. Het krijgt de foutmelding als message mee;
            # converged volgt later uit de toets op |z| in dat punt.

            # Een fout in de z-functie is geen solver fout
            z_errors.raise_first()
            if debug:
                print(f"Error: {e}")
            analytical = algo.getAnalyticalResult()
            # FORM heeft een punt, maar niet op de grenstoestand
            form_has_point = analytical.getStandardSpaceDesignPoint().getDimension() > 0
            # Vanaf openturns 1.28 bewaart Cobyla geen punt als het de
            # grenstoestand niet binnen de tolerantie bereikt. Op de
            # limiet van het aantal aanroepen gaf Cobyla altijd een fout.
            cobyla_no_point = "No feasible point" in str(e)
            at_call_limit = (
                otzfunc.getInputHistory().getSize() >= optimAlgo.getMaximumCallsNumber()
            )
            if not (form_has_point or (cobyla_no_point and not at_call_limit)):
                # De solver faalde zelf, geef de fout door
                raise
            message = str(e)
            result = _FORM_result_from_history(otzfunc, distribution, event, optimAlgo)

    if algoname == "AbdoRackwitz":
        # Statuscheck van AbdoRackwitz: die staat hierboven uit, dus geef
        # hier de fouten die de solver anders zelf gaf, zoals de limiet
        # van het aantal aanroepen, een timeout of een gradiënt van nul.
        # Alleen FAILURE (iteraties op) laten we door: dat punt is al
        # door FORM getoetst en zo nodig hersteld. Dit geldt ook na een
        # herstelde fout: de limiet van het aantal aanroepen geeft ook
        # de fout van FORM, en moet een fout blijven.
        # De status staat bij FORM, ook als FORM een fout gaf.
        optim_result = algo.getAnalyticalResult().getOptimizationResult()
        if optim_result.getStatus() not in (
            ot.OptimizationResult.SUCCESS,
            ot.OptimizationResult.FAILURE,
        ):
            raise RuntimeError(
                "AbdoRackwitz raised an exception: " + optim_result.getStatusMessage()
            )

    return result, optimAlgo, message


def _simulation(
    rekentechniek: str,
    calc_options: CalcOptions,
    event: ot.ThresholdEvent,
    z_errors: _ZErrors,
    progress: bool,
    leave: bool,
    debug: bool,
) -> ot.ProbabilitySimulationAlgorithm | ot.DirectionalSampling:
    """Run Monte Carlo or directional sampling and return the algorithm."""
    if rekentechniek == "Monte Carlo":
        experiment = ot.MonteCarloExperiment()
        algo = ot.ProbabilitySimulationAlgorithm(event, experiment)
    else:
        # Bijv. "DS MediumSafe OrthogonalDirection"
        _, rootname, samplingname = rekentechniek.split(" ")
        rootStrategy = getattr(ot, rootname)()
        samplingStrategy = getattr(ot, samplingname)()
        algo = ot.DirectionalSampling(event, rootStrategy, samplingStrategy)
    set_calc_options(algo, calc_options, debug)
    with tqdm.tqdm(
        desc=rekentechniek,
        disable=(not progress),
        leave=leave,
        total=int(algo.getMaximumOuterSampling() * algo.getBlockSize()),
    ) as pbar:
        set_pbar = lambda _: pbar.update(algo.getBlockSize())  # noqa: E731
        algo.setProgressCallback(set_pbar)
        with z_errors.original_error():
            algo.run()
    return algo


def _FORM_result_from_history(
    otzfunc: ot.MemoizeFunction,
    distribution: ot.Distribution,
    event: ot.ThresholdEvent,
    optimAlgo: ot.AbdoRackwitz | ot.Cobyla,
) -> ot.FORMResult:
    """
    Build a FORM result in the best evaluated point of a failed FORM run.

    Among the points within the limit state tolerance this is the point
    closest to the origin, as openturns chooses it itself. Without such a
    point it is the point closest to the limit state (smallest |z|).

    Parameters
    ----------
    otzfunc : ot.MemoizeFunction
        Limit state function, with the evaluations of the solver in its
        history.
    distribution : ot.Distribution
        Joint distribution of the stochasts.
    event : ot.ThresholdEvent
        Failure event of the FORM run.
    optimAlgo : ot.AbdoRackwitz or ot.Cobyla
        Optimization algorithm of the FORM run.

    Returns
    -------
    ot.FORMResult
        FORM result in the chosen point.
    """
    # Alle punten die de solver evalueerde (fysieke ruimte) met hun z
    to_standard = distribution.getIsoProbabilisticTransformation()
    inputs = otzfunc.getInputHistory()
    abs_z = np.abs(np.asarray(otzfunc.getOutputHistory())[:, 0])
    # Afstand tot de oorsprong in de standaardruimte: de beta van elk punt
    beta = np.linalg.norm(np.asarray(to_standard(inputs)), axis=1)

    # Punten op de grenstoestand volgens dezelfde tolerantie als FORM
    within = abs_z <= _limit_state_tolerance(optimAlgo)
    if within.any():
        # Het ontwerppunt: het punt op de grenstoestand met de kleinste beta
        best = int(np.flatnonzero(within)[np.argmin(beta[within])])
    else:
        # Geen punt op de grenstoestand: het punt dat er het dichtst bij ligt
        best = int(np.argmin(abs_z))

    # De kans hangt af van de kant van de oorsprong: Phi(-beta) als de
    # oorsprong veilig is, anders Phi(beta). Dat bepaalt z in de oorsprong
    # (het punt met mediaanwaarden); als FORM die al evalueerde, komt hij
    # uit de cache.
    origin = distribution.getInverseIsoProbabilisticTransformation()(
        ot.Point(distribution.getDimension())
    )
    origin_in_failure = event.getOperator().compare(
        otzfunc(origin)[0], event.getThreshold()
    )
    # Openturns berekent beta, de kans en het ontwerppunt in dit punt
    return ot.FORMResult(to_standard(inputs[best]), event, origin_in_failure)


def _limit_state_tolerance(optimAlgo: ot.AbdoRackwitz | ot.Cobyla) -> float:
    """
    Return the largest |z| that FORM accepts as on the limit state.

    Criterium op dezelfde wijze als in openturns geimplementeerd:
     - residual <= factor * limitStateTolerance
     - https://github.com/openturns/openturns/blob/cf34b286354ff871523b92020122a8645d6b2b34/lib/src/Uncertainty/Algorithm/Analytical/Analytical.cxx#L143
    De residual is |z| in het ontwerppunt. De factor verschilt per openturns
    versie (1.1 of 1.15): lees hem uit.
    """
    factor = ot.ResourceMap.GetAsScalar("Analytical-LimitStateToleranceFactor")
    return factor * optimAlgo.getMaximumConstraintError()


def _FORM_prob_result(
    h: float,
    mechanism: str,
    optimAlgo: ot.AbdoRackwitz | ot.Cobyla,
    otzfunc: ot.MemoizeFunction,
    result: ot.FORMResult,
) -> ProbResult:
    """Create a ProbResult from a FORM result."""
    description = list(otzfunc.getInputDescription())
    beta = result.getHasoferReliabilityIndex()
    up = {
        k: p
        for k, p in zip(description, result.getStandardSpaceDesignPoint(), strict=True)
    }
    pp = {
        k: p
        for k, p in zip(description, result.getPhysicalSpaceDesignPoint(), strict=True)
    }
    # Bij beta 0 (ontwerppunt op het gemiddelde) zijn er geen alfa's
    alphas = {k: -p / beta for k, p in up.items()} if beta != 0 else None

    # Openturns geeft een fout als het ontwerppunt niet op de grenstoestand
    # ligt; die vangen we af en herstellen we. Toets daarom hier zelf of het
    # resultaat geconvergeerd is, met dezelfde tolerantie als FORM. Zo werkt
    # de toets ook voor een ontwerppunt dat uit de evaluaties is hersteld.
    z_val = otzfunc(result.getPhysicalSpaceDesignPoint())[0]
    converged = abs(z_val) <= _limit_state_tolerance(optimAlgo)

    return ProbResult(
        h,
        result.getEventProbability(),
        converged,
        z_val,
        pp,
        up,
        alphas,
        otzfunc.getEvaluationCallsNumber(),
        mechanism,
    )


def _simulation_prob_result(
    h: float,
    mechanism: str,
    algo: ot.ProbabilitySimulationAlgorithm | ot.DirectionalSampling,
    otzfunc: ot.MemoizeFunction,
    distribution: ot.Distribution,
) -> ProbResult:
    """Create a ProbResult from a simulation (Monte Carlo or directional sampling)."""
    result = algo.getResult()
    description = list(otzfunc.getInputDescription())
    pf = result.getProbabilityEstimate()
    if pf == 0:
        # Zonder falende samples is er geen ontwerppunt te bepalen
        return ProbResult(
            h=h,
            prob_cond=0.0,
            converged=False,
            functionevals=otzfunc.getEvaluationCallsNumber(),
            mechanism=mechanism,
            message="Geen falende samples gevonden",
        )
    converged = (
        result.getCoefficientOfVariation() <= algo.getMaximumCoefficientOfVariation()
    )
    if pf == 1:
        # Als alle samples falen is beta afgekapt en zegt het ontwerppunt niets
        return ProbResult(
            h=h,
            prob_cond=1.0,
            converged=converged,
            functionevals=otzfunc.getEvaluationCallsNumber(),
            mechanism=mechanism,
            message="Alle samples falen, geen ontwerppunt te bepalen",
        )
    beta = ot.Normal().computeInverseSurvivalFunction(pf)[0]
    sens = ot.SimulationSensitivityAnalysis(result)
    mean_uvals = distribution.getIsoProbabilisticTransformation()(
        sens.computeMeanPointInEventDomain()
    )
    mean_uvals = np.array(mean_uvals)
    udist = np.linalg.norm(mean_uvals)
    direction = mean_uvals / udist
    # Net als bij FORM: alfa = -u*/beta, het ontwerppunt ligt op beta * richting
    # Bij beta 0 (pf exact 0.5) zijn er geen alfa's
    alphas = (
        {k: a for k, a in zip(description, -np.sign(beta) * direction, strict=True)}
        if beta != 0
        else None
    )
    u_point = list(direction * beta)
    p_point = distribution.getInverseIsoProbabilisticTransformation()(u_point)
    up = {k: p for k, p in zip(description, u_point, strict=True)}
    pp = {k: p for k, p in zip(description, p_point, strict=True)}

    return ProbResult(
        h,
        pf,
        converged,
        otzfunc(list(pp.values()))[0],
        pp,
        up,
        alphas,
        otzfunc.getEvaluationCallsNumber(),
        mechanism,
    )


def set_calc_options(
    optimAlgo: ot.AbdoRackwitz
    | ot.Cobyla
    | ot.ProbabilitySimulationAlgorithm
    | ot.DirectionalSampling,
    calc_options: CalcOptions,
    debug: bool,
) -> None:
    """
    Set calculation options for the optimization algorithm.

    Parameters
    ----------
    optimAlgo : ot.AbdoRackwitz or ot.Cobyla or ot.ProbabilitySimulationAlgorithm or ot.DirectionalSampling
        The optimization algorithm instance to configure.
    calc_options : dict of str to float or int or str
        A dictionary containing the calculation options to set, where keys are option names and values are option values.
    debug : bool
        If True, print debug information about the options being set.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If MaximumCallsNumber or MaximumEvaluationNumber is not a whole number
        from 1 to 4294967295 and the algorithm has a limit on the number of calls.
        MaximumEvaluationNumber is the old name of MaximumCallsNumber (OpenTURNS < 1.24),
        MaximumCallsNumber wins if both are present.
    """
    options = dict(calc_options)
    if hasattr(optimAlgo, "setMaximumCallsNumber"):
        limits = {}
        for name in ("MaximumEvaluationNumber", "MaximumCallsNumber"):
            val = options.pop(name, None)
            if val is None:
                continue
            if (
                not isinstance(val, int | float)
                or not 1 <= val <= 2**32 - 1
                or val != int(val)
            ):
                raise ValueError(
                    f"Onjuiste waarde voor {name}: {val}, "
                    "moet een geheel getal van 1 tot 4294967295 zijn"
                )
            limits[name] = int(val)
        # MaximumCallsNumber (laatste) wint van de oude naam
        if limits:
            options["MaximumCallsNumber"] = list(limits.values())[-1]
    for option_name, option_val in options.items():
        attr_name = f"set{option_name}"
        if hasattr(optimAlgo, attr_name):
            getattr(optimAlgo, attr_name)(option_val)
            if debug:
                print(f"set {option_name} to {option_val}")


def get_FORM_startpoint(
    distribution: ot.JointDistribution,
    otzfunc: ot.Function,
    method: str = "slice",
) -> list[float]:
    """
    Get the starting point for the FORM analysis.

    Parameters
    ----------
    distribution : ot.JointDistribution
        Distribution of the input variables.
    otzfunc : ot.Function
        OpenTURNS function representing the limit state function.
    method : str, optional
        Method to determine the starting point, by default "slice".

    Returns
    -------
    list[float]
        Starting point for the FORM analysis.
    """
    if method == "mean":
        initial_point = distribution.getMean()
    elif method == "slice":
        # Voor deze startmethode gaan we uit dat alle stochasten
        # sterkte-stochasten zijn, en dus dat we aan de rechterzijde
        # van de verdeling moeten zoeken.
        marginals = [
            distribution.getMarginal(i) for i in range(distribution.getDimension())
        ]
        initial_points, zvals = [], []
        for sp in [0.5, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]:
            point = [m.computeQuantile(sp)[0] for m in marginals]
            initial_points.append(point)
            zvals.append(otzfunc(point)[0])
        initial_point = initial_points[np.argmin(np.abs(zvals))]

    return initial_point
