import itertools, os

import pandas as pd


# run_fn(cfg) -> (row dict, fitted model). Skips the configurations already in the CSV,
# so an interrupted search resumes where it stopped. Returns ALL rows of the CSV.
# With save_fn(row, model), the model is saved only when the metric improves
# (runs already in the CSV count too, so a resume does not overwrite a better model).
# NOTE: avoid None in a grid (it becomes NaN in the CSV and the run would be repeated).
def grid_search(run_fn, grid, csv_path, save_fn=None, metric="val_acc"):
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    rows = (pd.read_csv(csv_path, float_precision="round_trip").to_dict("records")
            if os.path.exists(csv_path) else [])
    done = {tuple(r.get(k) for k in grid) for r in rows}
    best = max((r[metric] for r in rows), default=float("-inf"))

    for vals in itertools.product(*grid.values()):
        if vals in done:
            continue
        cfg = dict(zip(grid.keys(), vals))
        row, model = run_fn(cfg)
        rows.append(row)
        done.add(vals)
        pd.DataFrame(rows).to_csv(csv_path, index=False)   # saved after every run
        if save_fn and row[metric] > best:
            best = row[metric]
            save_fn(row, model)
        print(row)
    return pd.DataFrame(rows)


# Best row of the results table (default metric is validation accuracy)
# optionally restricted (e.g. wd=0.0)
def best_row(df, metric="val_acc", **where):
    d = df
    for k, v in where.items():
        d = d[d[k] == v]
    return d.loc[d[metric].idxmax()]

