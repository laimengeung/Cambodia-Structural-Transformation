"""Shift-share decomposition of Cambodia's labour productivity growth.

Output per worker is P = sum_i s_i * p_i  (s = share of jobs, p = output per worker in sector i).
Between a start year (0) and an end year (1):

  P1 - P0 = sum p-change * s0            within:  sectors getting better on their own
          + sum s-change * p0            static:  workers moving to sectors that were more productive
          + sum s-change * p-change      dynamic: workers moving to sectors whose productivity was growing

"Moving" = static + dynamic. The midpoint version splits the dynamic part evenly between the two and is
kept as a check, because the choice of weights is a convention.

Run after clean.py:  python src/shift_share.py
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "processed"

PERIODS = {
    "ILOSTAT": [(1994, 2018), (1994, 2004), (2004, 2011), (2011, 2018), (2018, 2025), (1994, 2025)],
    "ETD": [(1994, 2018), (1994, 2004), (2004, 2011), (2011, 2018)],
    "WDI output + ETD jobs": [(1994, 2018), (1994, 2004), (2004, 2011), (2011, 2018)],
}


def decompose(value_added, employment, start, end):
    """Sector contributions to growth in output per worker, in % of the start-year level.

    Sector rows of static/dynamic are measured against the economy average, so a sector counts as a gain
    only when workers move into an above-average sector (or out of a below-average one). This does not
    change the totals, because job shares always sum to 1.
    """
    s0, s1 = (employment.loc[y] / employment.loc[y].sum() for y in (start, end))
    p0, p1 = (value_added.loc[y] / employment.loc[y] for y in (start, end))
    P0, P1 = (s0 * p0).sum(), (s1 * p1).sum()
    ds, dp = s1 - s0, p1 - p0
    out = pd.DataFrame({
        "within": s0 * dp,
        "static": ds * (p0 - P0),
        "dynamic": ds * (dp - (P1 - P0)),
        "within_mid": (s0 + s1) / 2 * dp,
        "moving_mid": ds * ((p0 + p1) / 2 - (P0 + P1) / 2),
    }) / P0 * 100
    growth = (P1 / P0 - 1) * 100
    for parts in (["within", "static", "dynamic"], ["within_mid", "moving_mid"]):
        gap = out[parts].to_numpy().sum() - growth
        if abs(gap) > 1e-6:
            raise ValueError(f"parts miss total growth by {gap}")
    return out, growth


def summarise(value_added, employment, start, end):
    parts, growth = decompose(value_added, employment, start, end)
    t = parts.sum()
    moving = t.static + t.dynamic
    return {
        "start": start, "end": end, "growth_pct": growth,
        "growth_per_year": ((1 + growth / 100) ** (1 / (end - start)) - 1) * 100,
        "within": t.within, "static": t.static, "dynamic": t.dynamic, "moving": moving,
        "moving_share": moving / growth * 100, "moving_share_mid": t.moving_mid / growth * 100,
    }


def wide(df, source):
    d = df[df.source == source]
    return tuple(d.pivot(index="year", columns="sector", values=v) for v in ("value_added", "employment"))


def main():
    three, six = pd.read_csv(OUT / "cambodia_sectors.csv"), pd.read_csv(OUT / "cambodia_sectors6.csv")
    summary, by_sector, grid = [], [], []

    for source, periods in PERIODS.items():
        va, emp = wide(three, source)
        for a, b in periods:
            summary.append({"source": source, "sectors": 3, **summarise(va, emp, a, b)})
            parts, _ = decompose(va, emp, a, b)
            by_sector.append(parts.reset_index().assign(source=source, sectors=3, start=a, end=b))
        # every start/end pair at least 4 years apart: shows how much the answer depends on the dates chosen
        for a in va.index:
            for b in va.index[va.index >= a + 4]:
                grid.append({"source": source, **summarise(va, emp, a, b)})

    va, emp = wide(six, "ETD")
    for a, b in PERIODS["ETD"]:
        summary.append({"source": "ETD", "sectors": 6, **summarise(va, emp, a, b)})
        parts, _ = decompose(va, emp, a, b)
        by_sector.append(parts.reset_index().assign(source="ETD", sectors=6, start=a, end=b))

    results = {"shift_share_summary": pd.DataFrame(summary), "shift_share_by_sector": pd.concat(by_sector),
               "shift_share_all_dates": pd.DataFrame(grid)}
    for name, t in results.items():
        t.to_csv(OUT / f"{name}.csv", index=False)
    print(results["shift_share_summary"].round(1).to_string(index=False))
    return results


if __name__ == "__main__":
    main()
