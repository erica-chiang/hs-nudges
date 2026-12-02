# Personalized recommendation and matching pipeline

This code accompanies the paper 
> Personalized Recommendations Without Inducing Congestion: Mitigating Disparities in the NYC High School Match. Erica Chiang, Kenny Peng, Rebecca Lichtenstein, Brielle McDaniel, Kristen O'Neil, Deja Thomas, Lianna Wright, Jon Kleinberg, Eva Tardos, Nikhil Garg.

This repository uses student data and nudge-eligible inventories to compute safe
program-level nudge capacities and allocate recommendations. It further simulates adoption
and matching with the given recommendations, and provides code for generating the 
paper's main figures and tables.

## Setup

From the [code_to_share directory](./), run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`
instead. The necessary packages are listed in [requirements.txt](./requirements.txt).

The size of the optimization problem also requires a Gurobi license. You can 
generate and install a license here: [https://www.gurobi.com/academics](https://www.gurobi.com/academics)

## Run the notebooks

1. Open [`pipeline.ipynb`](./pipeline.ipynb) and run its cells in order.
   - The first section computes nudge capacities for adoption rates 0.2, 0.5,
     and 1.0, starting from the supplied seeds and adjusting capacities by one.
     It uses an 80–90% target range for high-offer-likelihood acceptance. This
     stage took about a day to run on our machines: it repeatedly solves nudge 
     allocation and simulates match outcomes.
   - Progress is written under [outputs/nudge_capacities/](./outputs/nudge_capacities/) as
     `outputs/nudge_capacities/nudge_capacities_80_90_{rate}_checkpoint.csv`.
     The last column contains the latest nudge capacity vector. The non-checkpoint
     file with the same prefix is written after each complete pass through the
     programs; wait for the full capacity cell to finish before using it. 
   - The second section allocates recommendations with `all_eligible` (Naive),
     `optimize_linear` (Capacitated), and `optimize_sqrt` (Balanced Capacitated),
     approaches, then simulates adoption and matching. By default it runs five trials 
     for each method and adoption rate. Recommendation-only files and files with
     simulated matches are written under [outputs/recommendations/](./outputs/recommendations/).
   - Files used by the plotting notebook follow the pattern
     `recommendation_data_w_matches_{min}_{max}_{rate}_{method}_{trial}.csv`.
2. Open [`generate_plots.ipynb`](./generate_plots.ipynb) and run its cells in
   order. It reads the recommendation + match files and writes figures as PDFs
   and tables as CSVs under [outputs/figures/](./outputs/figures/). Its default paths expect the
   80–90% capacity files, all three adoption rates and methods, and five trials.
   If you change these settings in the pipeline, update the plotting notebook's
   paths and `num_trials` to match. 

## Inputs

[`inputs/`](./inputs/) includes five calibrated synthetic default datasets:

| File | Purpose | Details |
| --- | --- | --- |
| [synthetic_student_inventories.csv](./inputs/synthetic_student_inventories.csv) | Student data, one row per student | Contains student ID, pre-nudge application profiles, nudge-eligible program inventories, and historical matches | 
| [synthetic_offer_likelihood_matrix.csv](./inputs/synthetic_offer_likelihood_matrix.csv) | Student-by-program offer-likelihood predictions | Predictions stored as `HIGH_PROB`, `MEDIUM_PROB`, and `LOW_PROB` |
| [synthetic_seatgroups.csv](./inputs/synthetic_seatgroups.csv) | Program seat groups and seat targets | `program_code`, `seat_group`, `seat_group_target`, and `grade_level` for every program participating in the match |
| [synthetic_seatgroup_rankings.pkl](./inputs/synthetic_seatgroup_rankings.pkl) | Student priority order for each seat group | Dictionary mapping each `<program_code>-<seat_group>` to student IDs ordered from highest to lowest program priority |
| [synthetic_seed_nudge_capacities.csv](./inputs/synthetic_seed_nudge_capacities.csv) | Starting capacity for each program and adoption rate | |

The included files contain no real student records; they are calibrated synthetic datasets. 

[`inputs/plot_assets/`](./inputs/plot_assets/) contains geographic shapefiles
and Bronx Latin metadata used for the maps. The supplied program identifiers and
student records are synthetic; Bronx Latin's metadata identifies the real school.

---

Email [esc99@cornell.edu](mailto:esc99@cornell.edu) if you have any questions or issues!
