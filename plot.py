import pandas as pd
import matplotlib.pyplot as plt
from adjustText import adjust_text
from utils import DATA_DIR, CHARTS_DIR

def load_events():
    events = pd.read_csv(DATA_DIR / "events.csv")
    events["date"] = pd.to_datetime(events["date"])
    return events

def plot_tone():
    events = load_events()
    tone_roberta = pd.read_csv(DATA_DIR / "tone_roberta.csv")
    tone_haiku = pd.read_csv(DATA_DIR / "tone_haiku.csv")
    tone_roberta["date"] = pd.to_datetime(tone_roberta["date"])
    tone_haiku["date"] = pd.to_datetime(tone_haiku["date"])
    assert len(tone_roberta["date"])==48
    assert tone_roberta["date"].equals(tone_haiku["date"]), "RoBERTa and Haiku tone files have different dates"

    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    ax.plot(tone_roberta["date"], tone_roberta["avg_tone"], color="red", linewidth=1.5, marker="o", markersize=3, label="RoBERTa Avg Tone")
    ax.plot(tone_haiku["date"], tone_haiku["avg_tone"], color="blue", linewidth=1.5, marker="o", markersize=3, label="Claude Haiku Avg Tone")
    ax.axhline(y=0, color='grey', linestyle='--', linewidth=1)
    for row in events.itertuples():
        ax.axvline(x=row.date, color='grey', linestyle='--', linewidth=1.5)
        ax.text(
            x=row.date,
            y=0.40,                              
            s=row.label,
            rotation=90,
            va='top',                            
            ha='right',                          
            color='black',
            transform=ax.get_xaxis_transform()   
        )
    ax.set_ylim(-0.7, 0.7)
    ax.set_ylabel('Average Tone (hawkish +, dovish -)', fontsize=10)
    ax.set_title("Average Tone per Statement from 2021 - 2026", fontsize=12, fontweight='bold')
    ax.legend(loc="upper left")
    plt.savefig(CHARTS_DIR / "fomc_tone.png", dpi=300, bbox_inches="tight")
    plt.show()



def plot_change():
    change = pd.read_csv(DATA_DIR / "change.csv")
    events = load_events()
    change["date"] = pd.to_datetime(change["date"])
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
    #plot_change()
    plot_tone()


