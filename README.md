# The Economics of Us — simulation code

Replication code for **"The Economics of Us: An Economic, Behavioral, and Game-Theoretic Analysis of Communication in Romantic Relationships"** by Brandon Cho (Rice University, working paper, 2026).

All parameters are illustrative. The simulations show what the model implies under its assumptions, not how real couples behave.

## Files

| File | What it produces | Paper section |
| --- | --- | --- |
| `sim.py` | Ask thresholds (loss aversion, patience), reassurance decay, the inverted-U in talk frequency, the horizon trap, communication traps | 3, 4, 6, 7 |
| `robust.py` | Robustness of the optimal frequency across 40 random parameter draws | 6.2 |
| `convtypes.py` | Reassurance-seeking vs. problem-solving talk | 6.4 |
| `meta.py` | Question types (state, trajectory, repair, preference), ground rules, harsh openings | 8 |
| `sim_v2.py` | Heterogeneous couples with breakups; robustness of the question-type ranking | 6.5, 8.2 |

## Running

Requires Python 3.9+ and NumPy.

```bash
pip install numpy
python3 sim.py
python3 robust.py
python3 convtypes.py
python3 meta.py
python3 sim_v2.py
```

Each script prints its results and most write a `.json` file. Random seeds are fixed, so results reproduce exactly. `sim_v2.py` takes about a minute.

## Model in brief

Couples are simulated week by week for two years. Three state variables drive satisfaction:

- **Problems (P):** arrive at random, fade slowly, and are resolved by talks.
- **Fatigue (F):** each talk tires the listener; past their tolerance, fatigue hurts.
- **Uncertainty (U):** the initiator's doubt grows over time and is reduced by talks, less so when reassurance becomes routine.

Full specification: Appendix B of the paper.

## Citation

Cho, B. (2026). *The Economics of Us: An Economic, Behavioral, and Game-Theoretic Analysis of Communication in Romantic Relationships.* Working paper, Rice University.

## AI disclosure

The author used Claude (Anthropic) to assist with drafting, literature search, and writing this code.
