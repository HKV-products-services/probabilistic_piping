import unicodedata
from collections.abc import Iterable
from dataclasses import field
from typing import Any, Self

import numpy as np
import openturns as ot
import pandas as pd
from pydantic import validate_call
from pydantic.dataclasses import dataclass


@dataclass(config={"arbitrary_types_allowed": True})
class ProbInput:
    """
    A class to represent probabilistic input data.

    Attributes
    ----------
    params : dict[str, float | int | str]
        Dictionary of deterministic parameters, by default empty.
    stochasts : dict[str, object]
        Dictionary of stochastic distributions, by default empty.
    charvals : dict[str, float]
        Dictionary of characteristic values, by default empty.
    calc_options : dict[str, float | int | str]
        Dictionary of calculation options, by default empty.
    hlist : list[float] | None
        List of water levels.
    """

    params: dict[str, float | int | str] = field(default_factory=dict)
    stochasts: dict[str, object] = field(default_factory=dict)
    charvals: dict[str, float] = field(default_factory=dict)
    calc_options: dict[str, float | int | str] = field(default_factory=dict)
    hlist: list[float] | None = None

    @staticmethod
    @validate_call
    def _convert_str_to_num(val: float | int | str) -> float | int | str:
        """
        Convert a string to a number (float or int) if possible.

        Parameters
        ----------
        value : float or int or str
            The value to convert.

        Returns
        -------
        float or int or str
            The converted number if the string represents a number, otherwise the original string.
        """
        try:
            val = float(val)
            if int(val) == val:
                val = int(val)
        except ValueError:
            pass

        return val

    @classmethod
    @validate_call(config=dict(arbitrary_types_allowed=True))
    def from_dataframe(cls, df: pd.DataFrame) -> Self:
        """
        Create a ProbInput instance from a pandas DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame containing the probabilistic piping input data.

        Returns
        -------
        ProbInput
            An instance of the ProbInput class.
        """
        # Columns present in dataframe
        df_cols = df.columns.tolist()

        convert_to_num = [
            "Mean",
            "Spreiding",
            "StDev",
            "Verschuiving",
            "Afknot_links",
            "Afknot_rechts",
        ]
        for colname in convert_to_num:
            if colname in df_cols:
                df[colname] = pd.to_numeric(df[colname], errors="coerce")

        params: dict[str, float | int | str] = {}
        stochasts: dict[str, object] = {}
        charvals: dict[str, float] = {}
        calc_options: dict[str, float | int | str] = {}
        hlist: list[float] = []
        # Spreadsheet cells have no static type. They are checked at runtime by
        # the validate_call methods they are passed to, so typing stops here.
        rows: Iterable[Any] = df.itertuples()
        for row in rows:
            var_type = row.Kansverdeling.lower().strip()
            var_name = row.Index
            waarde = ProbInput._convert_str_to_num(row.Waarde)
            if var_name == "h":
                # Add characteristic waterlevel and make list of waterlevels.
                charvals[var_name] = float(waarde)
                rmin, rmax, rstep = float(row.Min), float(row.Max), float(row.Step)
                hsteps = int((rmax - rmin) / rstep) + 1
                hlist = np.linspace(rmin, rmax, hsteps).tolist()
            elif var_type == "rekeninstelling":
                # Save value als calculation setting
                calc_options[var_name] = waarde
            elif var_type == "geen stochast":
                # Not a stochastic variable, save as deterministic variable
                params[var_name] = waarde
            else:
                # Validate spread, spread-type and standard deviation
                if "Spreiding" in df_cols and "Spreidingstype" in df_cols:
                    ProbInput.validate_stdev(
                        var_name, row.Mean, row.Spreiding, row.Spreidingstype, row.StDev
                    )
                stochasts[var_name] = ProbInput.create_stochast(
                    row.Kansverdeling,
                    row.Mean,
                    row.StDev,
                    row.Verschuiving,
                    row.Afknot_links,
                    row.Afknot_rechts,
                )
                charvals[var_name] = float(waarde)

        # Add water level if it wasn't present in the dataframe.
        if "h" not in charvals:
            charvals["h"] = np.nan

        return cls(params, stochasts, charvals, calc_options, hlist)

    @staticmethod
    @validate_call
    def validate_stdev(
        stochast: str, mean: float, spread: float, spread_type: str, stdev: float
    ) -> None:
        """
        Validate the standard deviation of a stochastic variable.

        Parameters
        ----------
        stochast : str
            Name of the stochastic variable.
        mean : float
            Mean value of the stochastic variable.
        spread : float
            Spread value of the stochastic variable.
        spread_type : str
            Type of spread (e.g., "standaardafwijking" or "variatiecoefficient").
        stdev : float
            Standard deviation of the stochastic variable.

        Raises
        ------
        ValueError
            If the spread and standard deviation are inconsistent.
        """
        check_type = spread_type.lower().strip()
        check_type = (
            unicodedata.normalize("NFKD", check_type).encode("ascii", "ignore").decode()
        )

        # Determine check_stdev
        if check_type == "standaardafwijking":
            check_stdev = spread
        elif check_type == "variatiecoefficient":
            check_stdev = abs(mean) * spread
        else:
            raise ValueError(f"Onbekend spreidingstype {spread_type}")

        # Check stdev
        if not np.isclose(check_stdev, stdev, atol=0, rtol=1e-03):
            raise ValueError(
                f"De opgegeven spreiding en standaardafwijking van {stochast=} is inconsistent"
            )

    @staticmethod
    @validate_call
    def create_stochast(
        dist_type: str,
        mu: float,
        sigma: float,
        shift: float,
        afknot_l: float,
        afknot_r: float,
    ) -> ot.Distribution | ot.TruncatedDistribution:
        """
        Create a stochastic distribution.

        Parameters
        ----------
        dist_type : str
            Type of the distribution (e.g., "normaal", "lognormaal").
        mu : float
            Mean value of the distribution.
        sigma : float
            Standard deviation of the distribution.
        shift : float
            Shift value of the distribution.
        afknot_l : float
            Left truncation value.
        afknot_r : float
            Right truncation value.

        Returns
        -------
        ot.Distribution or ot.TruncatedDistribution
            Created distribution.

        Raises
        ------
        ValueError
            If the distribution type is unknown.
        """
        dist_type = dist_type.lower().strip()
        if dist_type == "normaal":
            dist = ot.Normal(mu, sigma)
        elif dist_type == "lognormaal":
            dist = ot.LogNormalMuSigma(mu, sigma, shift).getDistribution()
        elif dist_type == "gamma":
            dist = ot.GammaMuSigma(mu, sigma, shift).getDistribution()
        elif dist_type == "gumbel":
            dist = ot.GumbelMuSigma(mu, sigma).getDistribution()
        elif dist_type == "uniform":
            dist = ot.UniformMuSigma(mu, sigma).getDistribution()
        elif dist_type == "weibullmin":
            dist = ot.WeibullMinMuSigma(mu, sigma, shift).getDistribution()
        elif dist_type == "weibullmax":
            dist = ot.WeibullMaxMuSigma(mu, sigma, shift).getDistribution()
        elif dist_type == "arcsinus":
            dist = ot.ArcsineMuSigma(mu, sigma).getDistribution()
        else:
            raise ValueError(f"Onbekende verdeling {dist_type}")

        if not np.isnan(afknot_l) and not np.isnan(afknot_r):
            dist = ot.TruncatedDistribution(dist, ot.Interval(afknot_l, afknot_r))
        elif not np.isnan(afknot_l):
            dist = ot.TruncatedDistribution(
                dist, afknot_l, ot.TruncatedDistribution.LOWER
            )
        elif not np.isnan(afknot_r):
            dist = ot.TruncatedDistribution(
                dist, afknot_r, ot.TruncatedDistribution.UPPER
            )

        return dist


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
