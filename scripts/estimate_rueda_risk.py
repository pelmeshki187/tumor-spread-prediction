from contextlib import closing
import sqlite3

import pandas as pd
from sksurv.nonparametric import cumulative_incidence_competing_risks

from prepare_rueda import HORIZON_DAYS, ROOT


EVENT_CODES = {
    "censored": 0,
    "distant": 1,
    "death": 2,
}


def main() -> None:
    db_path = ROOT / "data" / "derived" / "rueda" / "rueda.sqlite3"

    with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)) as connection:
        outcomes = pd.read_sql_query(
            "SELECT time_days, outcome FROM outcomes_after_local",
            connection,
        )

    event_codes = outcomes["outcome"].map(EVENT_CODES)
    times, probabilities, confidence_intervals = cumulative_incidence_competing_risks(
        event_codes.to_numpy(),
        outcomes["time_days"].to_numpy(),
        conf_level=0.95,
        conf_type="log-log",
    )

    distant_code = EVENT_CODES["distant"]
    horizon_index = times.searchsorted(HORIZON_DAYS, side="right") - 1

    risk_at_horizon = probabilities[distant_code, horizon_index]
    lower, upper = confidence_intervals[distant_code, :, horizon_index]

    print(f"Историй после локорегионарного рецидива: {len(outcomes)}")
    print(f"Трёхлетний риск отдалённого рецидива: {risk_at_horizon:.2%}")
    print(f"95%-й доверительный интервал: от {lower:.2%} до {upper:.2%}")

if __name__ == "__main__":
    main()