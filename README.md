# Solar wind anomaly detection (OMNI2 hourly, 2015-01-01 to 2026-11-23)
https://science-project-jq9m8hucxzwbcqssjtnogv.streamlit.app/

## Layout
- code/solar_wind_anomaly.py    full pipeline: load -> preprocess -> EDA -> statistical + Isolation Forest + LOF -> catalogue
                                -> Dst, baseline and Richardson & Cane validation -> sensitivity sweep
- code/app.py                   optional Streamlit viewer
- data/processed_solar_wind.csv cleaned hourly dataset
- data/icme_catalogue_RC.csv    Richardson & Cane near-Earth ICME list, 2015-2026 (disturbance, icme_start, icme_end, UTC),
                                transcribed from https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm (revised 2026-07-23).
                                Complete only up to that date, so validation scores use data up to 2026-07-23.
- results/flags.csv             per-hour flags and scores for every detector
- results/anomaly_catalogue.csv intervals for all four methods
- results/method_comparison.csv, sensitivity_sweep.csv, type_validation.csv
- figures/                      EDA plots and top-5 event plots

## Reproduce
Put the 12 omni2_YYYY_dat.txt files, data/icme_catalogue_RC.csv and (optionally) baseline_catalogue*.csv in one folder:
    python code/solar_wind_anomaly.py <data_dir> <out_dir>
Needs numpy, pandas, scikit-learn, matplotlib. Runtime about 1 minute.

## App
    cd code && pip install streamlit plotly && streamlit run app.py


Live app: https://science-project-jq9m8hucxzwbcqssjtnogv.streamlit.app/
