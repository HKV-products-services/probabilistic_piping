from collections.abc import Callable
from dataclasses import field

import numpy as np
import openturns as ot
from pydantic import BaseModel, ConfigDict
from pydantic.dataclasses import dataclass

from probabilistic_piping.piping_equations import PipingEquations
from probabilistic_piping.piping_settings import PipingSettings
from probabilistic_piping.prob_input import ProbInput
from probabilistic_piping.prob_methods import reliability_analysis
from probabilistic_piping.prob_result import ProbResult


@dataclass
class RelevantStochasts:
    """
    Dataclass to hold relevant stochastic variables for different types of analyses.

    Attributes
    ----------
    algemeen : list of str
        General stochastic variables.
    uplift : list of str
        Stochastic variables relevant for uplift analysis.
    heave : list of str
        Stochastic variables relevant for heave analysis.
    sellmeijer : list of str
        Stochastic variables relevant for Sellmeijer analysis.
    combi : list of str
        Combined stochastic variables for combined analyses.
    timedep_piping : list of str
        Stochastic variables for timedep analyses: combi plus the variables
        of pipe growth.
    TRWD_4A : list of str
        Stochastic variables that are also used by uplift, heave, combi and
        timedep_piping when methode_stijghoogte is "TRWD_4A".
    """

    algemeen: list[str] = field(
        default_factory=lambda: [
            "d_70m",
            "g",
            "gamma_water",
            "r_c",
            "v",
            "gamma_sp",
        ]
    )
    uplift: list[str] = field(
        default_factory=lambda: [
            "D_cover",
            "gamma_sat",
            "h_exit",
            "m_u",
            "r_exit",
            "phi_gem",
            "h_gem",
        ]
    )
    heave: list[str] = field(
        default_factory=lambda: [
            "D_cover",
            "h_exit",
            "i_ch",
            "r_exit",
            "phi_gem",
            "h_gem",
        ]
    )
    sellmeijer: list[str] = field(
        default_factory=lambda: [
            "D",
            "D_cover",
            "d_70",
            "eta",
            "h_exit",
            "k",
            "L",
            "m_p",
            "theta",
        ]
    )
    combi: list[str] = field(
        default_factory=lambda: [
            "D_cover",
            "gamma_sat",
            "h_exit",
            "m_u",
            "r_exit",
            "phi_gem",
            "h_gem",
            "i_ch",
            "D",
            "d_70",
            "eta",
            "k",
            "L",
            "m_p",
            "theta",
        ]
    )
    timedep_piping: list[str] = field(
        default_factory=lambda: [
            "D_cover",
            "gamma_sat",
            "h_exit",
            "m_u",
            "r_exit",
            "phi_gem",
            "h_gem",
            "i_ch",
            "D",
            "d_70",
            "eta",
            "k",
            "L",
            "m_p",
            "theta",
            "n_aq",
            "l_ini",
            "dldt_constant",
            "dldt_Ce",
            "dldt_kezdi_C",
            "dldt_kezdi_mv",
            "intervention_hours",
        ]
    )
    TRWD_4A: list[str] = field(
        default_factory=lambda: [
            "k",
            "D",
            "L_dijkbasis",
            "L_vl",
            "L_al",
            "D_vl",
            "D_al",
            "k_vl",
            "k_al",
        ]
    )


class ProbPipingBase(BaseModel):
    """
    Base class for probabilistic piping calculations.

    Attributes
    ----------
    model_config :ConfigDict
        Configuration for the pydantic model.
    progress : bool
        Flag to indicate if progress should be shown.
    debug : bool
        Flag to indicate if debug information should be printed.
    rel_stochasts : RelevantStochasts
        Relevant stochastic variables for different types of analyses.
    piping_eq : PipingEquations
        Piping equations to use for the calculations.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    progress: bool = False
    debug: bool = False
    rel_stochasts: RelevantStochasts = field(default_factory=RelevantStochasts)
    piping_eq: PipingEquations = field(default_factory=PipingEquations)

    def prob_calculation(
        self,
        h: float,
        z_type: str,
        z_func: Callable,
        settings: PipingSettings,
        prob_input: ProbInput,
        copula: ot.Distribution | None = None,
        leave: bool = True,
    ) -> tuple[PipingSettings, ProbResult]:
        """
        Perform a probabilistic calculation.

        Parameters
        ----------
        h : float
            Water level.
        z_type : str
            Type of the limit state function.
        z_func : Callable
            Limit state function.
        settings : PipingSettings
            Piping settings.
        prob_input : ProbInput
            Probabilistic input settings.
        copula : ot.Distribution or None, optional
            Copula distribution, by default None.
        leave: bool, optional
            If True, remove the progress bar, by default True

        Returns
        -------
        tuple[PipingSettings, ProbResult]
            Updated settings and results.
        """
        # Bepaal de relevante stochasten subset
        subset_stochasten = {}
        for sname, stochast in prob_input.stochasts.items():
            if sname in self.rel_stochasts.algemeen:
                subset_stochasten[sname] = stochast
            elif sname in getattr(self.rel_stochasts, z_type):
                subset_stochasten[sname] = stochast
            elif (
                sname in self.rel_stochasts.TRWD_4A
                and z_type != "sellmeijer"
                and settings.methode_stijghoogte == "TRWD_4A"
            ):
                subset_stochasten[sname] = stochast

        description = list(subset_stochasten.keys())
        marginals = list(subset_stochasten.values())
        if copula is None:
            copula = ot.IndependentCopula(len(marginals))
        distribution = ot.JointDistribution(marginals, copula)
        distribution.setDescription(description)

        def z(X: np.ndarray) -> np.ndarray:
            # Eén rij per punt, de kolommen in de volgorde van description
            zsettings = settings.copy()
            if X.shape[0] == 1:
                # Eén punt: de z-functie krijgt scalaire parameters
                zsettings.set_params_fromdict(
                    {k: float(v) for k, v in zip(description, X[0], strict=True)}
                )
                return np.atleast_1d(z_func(zsettings))
            zsettings.set_params_fromdict(
                {k: X[:, i] for i, k in enumerate(description)}
            )
            return np.asarray(z_func(zsettings))

        prob_result = reliability_analysis(
            z,
            distribution,
            prob_input.calc_options,
            h=h,
            mechanism=z_type,
            progress=self.progress,
            leave=leave,
            debug=self.debug,
        )
        return settings, prob_result
