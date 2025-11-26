import json
import pandas as pd
import matplotlib.pyplot as plt

# Path to your JSON log file
json_path = "/home/mohammad-m/TTT/Task_D_TTT/ACM/Data/rewards_steps08.json"

# Read all JSON lines (each line is a JSON record)
records = []
with open(json_path, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            records.append(json.loads(line))

# Convert to a DataFrame
df = pd.DataFrame(records)
window_size = 50  # smooth over 10 steps (tune as needed)
df_sampled = df.iloc[::window_size]
df["reward_smooth"] = df["reward"].rolling(window=window_size, min_periods=1).mean()
# df_sampled = df_sampled[df_sampled["step"] <= 2500]

# Inspect what columns you have
print(df.columns)
print(df.head())

# Plot reward vs step
plt.figure(figsize=(8, 5))
# plt.plot(df["step"], df["reward"], color="lightgray", alpha=0.6, label="Raw Reward")
plt.plot(df["step"], df["reward_smooth"], color="blue", linewidth=1, label=f"Smoothed (window={window_size})")



json_path = "/home/mohammad-m/TTT/Task_D_TTT/ACM/Data/rewards_steps_FMMM.json"

# Read all JSON lines (each line is a JSON record)
records = []
with open(json_path, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            records.append(json.loads(line))

# Convert to a DataFrame
df = pd.DataFrame(records)
window_size = 50  # smooth over 10 steps (tune as needed)
df_sampled = df.iloc[::window_size]
df["reward_smooth"] = df["reward"].rolling(window=window_size, min_periods=1).mean()
# df_sampled = df_sampled[df_sampled["step"] <= 2500]

# Inspect what columns you have
print(df.columns)
print(df.head())

plt.plot(df["step"], df["reward_smooth"], color="red", linewidth=1, label=f"Smoothed (window={window_size})")


plt.xlabel("Step")
plt.ylabel("Reward")
plt.title("Reward per Training Step")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.tight_layout()

plt.savefig("reward_curve.png", dpi=300)
plt.show()






# import json
# import pandas as pd
# import matplotlib.pyplot as plt

# # Path to your JSON log file
# json_path = "/home/mohammad-m/TTT/Task_D_TTT/output.json"

# # Convert to a DataFrame
# df = pd.read_json(json_path)



# # Plot reward vs step
# plt.figure(figsize=(8, 5))
# plt.plot(df["reward"], linewidth=1.5)
# plt.xlabel("Step")
# plt.ylabel("Reward")
# plt.title("Reward per Training Step")
# plt.grid(True, linestyle="--", alpha=0.6)
# plt.legend()
# plt.tight_layout()

# plt.savefig("reward_curve.png", dpi=300)
# plt.show()














# import json
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt

# # Path to your JSON log file
# json_path = "/home/mohammad-m/TTT/Task_D_TTT/output.json"

# # Convert to a DataFrame
# df = pd.read_json(json_path)

# bins = [num for num in np.arange(0.0,2.5,0.1)]
# labels = [f"[{bins[i]},{bins[i+1]})" for i in range(len(bins)-1)]
# df['reward_bin'] = pd.cut(
#     df['reward'],
#     bins=bins,
#     labels=labels,
#     include_lowest=True,
#     right=False   # ← very important: left-inclusive bins [a, b)
# )

# ordered_bins = df['reward_bin'].cat.categories
# df_sorted = pd.concat([df[df['reward_bin'] == b] for b in ordered_bins])

# # Reset index if you want
# df_sorted = df_sorted.reset_index(drop=True)

# df_sorted.to_json("output.json", orient="records", indent=4)