"""HPVsim simulation for Tanzania."""
import os
os.environ.update(
    OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
    NUMEXPR_NUM_THREADS='1', MKL_NUM_THREADS='1',
)

import numpy as np
import sciris as sc
import starsim as ss
import hpvsim as hpv
from hpvsim.parameters import NetworkPars

LOCATION = 'tanzania'

# Marital/casual partnership probabilities by age, fitted to 2022 Tanzania DHS.
# Rows: [age bins], [female], [male].

def _to_annual_prob(p, dt=0.25):
    """Convert per-timestep probabilities to annual probabilities."""
    p = np.clip(p, 0, 1 - 1e-10)
    return 1 - (1 - p) ** (1 / dt)


_LAYER_PROBS_CASUAL = np.array([
    [0, 5, 10, 15, 20, 25, 30, 35,
     40, 45, 50, 55, 60, 65, 70, 75],

    [0, 0, 0.01, 0.05, 0.10, 0.10, 0.10, 0.10,
     0.2, 0.90, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2],

    [0, 0, 0.01, 0.05, 0.10, 0.10, 0.10, 0.10,
     0.2, 0.95, 0.3, 0.3, 0.1, 0.1, 0.05, 0.01]
], dtype=float)


# Convert v2 probabilities to v3 annual probabilities
_LAYER_PROBS_CASUAL_V3 = _LAYER_PROBS_CASUAL.copy()

_LAYER_PROBS_CASUAL_V3[1:, :] = _to_annual_prob(
    _LAYER_PROBS_CASUAL[1:, :],
    dt=0.25
)

np.set_printoptions(precision=8, suppress=True)

print(_LAYER_PROBS_CASUAL_V3)
def _tanzania_layer_probs():
    """Network inputs used for the 2022 Tanzania marriage comparison."""
    ages = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75]

    return dict(
        # fitted to DHS 2022
        marital=np.array([
            ages,
            [0, 0, 0.01, 0.35, 0.4, 0.4, 0.35, 0.2,
             0.2, 0.2, 0.2, 0.19, 0.15, 0.09,
             0.05, 0.01],
            [0, 0, 0.01, 0.15, 0.3, 0.4, 0.4, 0.2,
             0.2, 0.2, 0.2, 0.19, 0.15, 0.09,
             0.05, 0.01],
        ], dtype=float),
        casual=np.array(_LAYER_PROBS_CASUAL_V3, copy=True),

    )


def network_pars():
    """Tanzania network settings; create fresh distributions for each sim."""
    lp = _tanzania_layer_probs()
    pars = dict(
        # Provisional Tanzania sexual-debut distributions.
        debut_f=ss.lognorm_ex(mean=17.36, std=2.44),
        debut_m=ss.lognorm_ex(mean=19.03, std=3.25),
        m_partners_casual = 0.2,
        f_partners_casual = 0.2,
        layer_probs_marital = lp['marital'],
        layer_probs_casual = lp['casual'],
    )
    return pars


def make_sim(pars=None, debug=0, n_agents=None, dt=None, start=None, stop=2100,
             genotypes=None, ms_agent_ratio=100,
             interventions=None, analyzers=None, seed=1, calib=False):
    """Build the Tanzania sim."""
    if n_agents is None:
        n_agents = [10_000, 1_000][debug]
    if dt is None:
        dt = [0.25, 1.0][debug]
    if start is None:
        start = [1960, 1980][debug]
    if genotypes is None:
        genotypes = [16, 18, 'hi5','ohr']
    if calib:
        stop = 2020
    pars = sc.mergedicts(network_pars(), pars)

    sim = hpv.Sim(
        location=LOCATION,
        n_agents=n_agents,
        dt=dt,
        start=start,
        stop=stop,
        genotypes=genotypes,
        ms_agent_ratio=ms_agent_ratio,
        interventions=interventions,
        analyzers=analyzers,
        rand_seed=seed,
        pars=pars,
        verbose=0,
    )
    return sim


def run_sim(pars=None, seed=1, do_save=False, do_shrink=True, **kwargs):
    sim = make_sim(pars=pars, seed=seed, **kwargs)
    sim.label = f'tanzania--{seed}'
    sim.run()
    if do_shrink:
        sim.shrink()
    if do_save:
        sim.save('results/tanzania.sim')
    return sim


if __name__ == '__main__':
    T = sc.timer()
    sim = run_sim(stop=2020)
    sim.plot()
    T.toc('Done')