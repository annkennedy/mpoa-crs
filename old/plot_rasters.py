import pandas as pd
import matplotlib.pyplot as plt

body = pd.read_csv("body_restrained_spikes.csv")
ctrl = pd.read_csv("control_spikes.csv")

fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

for ax, df, title in [
    (axes[0], ctrl, "Control"),
    (axes[1], body, "Body Restrained"),
]:
    for unit in sorted(df["unit"].unique()):
        times = df.loc[df["unit"] == unit, "time_s"]
        ax.eventplot(times, lineoffsets=unit, linelengths=0.7, colors="k", linewidths=0.6)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_yticks(sorted(df["unit"].unique()))
    ax.set_ylabel("Unit")

fig.tight_layout()
fig.savefig("spike_rasters.png", dpi=200)
print("Saved spike_rasters.png")
