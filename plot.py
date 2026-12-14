import pandas as pd
import matplotlib.pyplot as plt
from adjustText import adjust_text
from utils import DATA_DIR, CHARTS_DIR

def plot_change():
    change = pd.read_csv(DATA_DIR / "change.csv")
    events = pd.read_csv(DATA_DIR / "events.csv")
    change["date"] = pd.to_datetime(change["date"])
    events["date"] = pd.to_datetime(events["date"])
    events = events.merge(change, on="date", how="left")
    bars = plt.bar(change["date"],change["frac_changed"], width=28)
    plt.xlabel("Date")
    plt.ylabel("Share of statement changed (0–1)")
    plt.title("Share of change in FOMC statements over time")

    top_value = change['frac_changed'].max()
    plt.xlim(right=change["date"].max() + pd.Timedelta(days=180))
    plt.ylim(0, top_value * 1.25)
    plt.gcf().autofmt_xdate()

    label_obj = []
    for row in events.itertuples():
        label_obj.append(plt.text(row.date,row.frac_changed,row.label,fontsize=8, ha="right", va="bottom"))

    adjust_text(
        label_obj,
        objects=bars,
        only_move={"text": "x-y+", "static": "x-y+", "explode": "x-y+", "pull": "x-y+"},
        min_arrow_len=0, 
        arrowprops=dict(arrowstyle="-", color="black", lw=0.5)
    )

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.savefig(CHARTS_DIR / "fomc_change.png", dpi=300, bbox_inches="tight")

    plt.show()

if __name__ == "__main__":
    plot_change()
    


