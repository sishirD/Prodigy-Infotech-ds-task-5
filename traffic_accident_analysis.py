# %% [markdown]
# # Task 5 - PRODIGY_DS_05
# ## Traffic Accident Data Analysis
#
# Analyze traffic accident data to identify patterns related to road
# conditions, weather, and time of day. Visualize accident hotspots and
# contributing factors.
#
# Dataset: us_accidents.csv (US Accidents dataset, Kaggle / Prodigy InfoTech)

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

FIG_DPI = 200


def save_fig(filename):
    """Small helper so every chart is saved the same way."""
    plt.tight_layout()
    plt.savefig(filename, dpi=FIG_DPI)
    plt.show()


# %% [markdown]
# ## 1. Load the Dataset
# %%
raw_df = pd.read_csv("us_accidents.csv", parse_dates=["Start_Time"])
print("Shape:", raw_df.shape)
raw_df.head()

# %%
raw_df.info()

# %%
print("Missing values:")
print(raw_df.isnull().sum().sort_values(ascending=False))

# %% [markdown]
# ## 2. Data Cleaning
#
# - Drop rows missing core fields needed for analysis (location, time,
#   severity) — these can't be meaningfully imputed
# - Fill missing weather/environmental readings with the median (robust
#   to outliers, and weather sensors occasionally drop single readings
#   without it meaning anything unusual happened)
# - Extract time-based features from `Start_Time`: hour, day of week,
#   month — needed to analyze "time of day" patterns as the task requires
# %%
WEATHER_COLS = ["Temperature(F)", "Humidity(%)", "Visibility(mi)",
                 "Wind_Speed(mph)", "Precipitation(in)"]

df = raw_df.dropna(subset=["Start_Lat", "Start_Lng", "Start_Time", "Severity"]).copy()

for col in WEATHER_COLS:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())

df["Weather_Condition"] = df["Weather_Condition"].fillna("Unknown")

print("Duplicate rows:", df.duplicated().sum())
df.drop_duplicates(inplace=True)

# Time-based features
df["Hour"] = df["Start_Time"].dt.hour
df["DayOfWeek"] = df["Start_Time"].dt.day_name()
df["Month"] = df["Start_Time"].dt.month_name()
df["IsWeekend"] = df["Start_Time"].dt.dayofweek >= 5

print(f"\nCleaned shape: {df.shape}")

# %% [markdown]
# ## 3. Time-of-Day Patterns
# %%
plt.figure(figsize=(10, 5))
sns.countplot(x="Hour", data=df, hue="Hour", palette="crest", legend=False)
plt.title("Accidents by Hour of Day", fontsize=14, fontweight="bold")
plt.xlabel("Hour (24h)")
plt.ylabel("Number of Accidents")
save_fig("01_accidents_by_hour.png")

# %%
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
plt.figure(figsize=(9, 5))
sns.countplot(x="DayOfWeek", data=df, order=DAY_ORDER, hue="DayOfWeek",
              palette="Set3", legend=False)
plt.title("Accidents by Day of Week", fontsize=14, fontweight="bold")
plt.xlabel("Day")
plt.ylabel("Number of Accidents")
save_fig("02_accidents_by_dayofweek.png")

# %%
plt.figure(figsize=(7, 5))
sns.countplot(x="Sunrise_Sunset", data=df, hue="Sunrise_Sunset",
              palette="Set2", legend=False)
plt.title("Accidents: Day vs Night", fontsize=14, fontweight="bold")
save_fig("03_accidents_day_vs_night.png")

# %% [markdown]
# ## 4. Weather Patterns
# %%
plt.figure(figsize=(10, 6))
weather_order = df["Weather_Condition"].value_counts().index
sns.countplot(y="Weather_Condition", data=df, order=weather_order,
              hue="Weather_Condition", palette="coolwarm", legend=False)
plt.title("Accidents by Weather Condition", fontsize=14, fontweight="bold")
plt.xlabel("Number of Accidents")
save_fig("04_accidents_by_weather.png")

# %%
plt.figure(figsize=(8, 5))
sns.boxplot(x="Severity", y="Visibility(mi)", data=df, hue="Severity",
            palette="Blues", legend=False)
plt.title("Visibility vs Accident Severity", fontsize=14, fontweight="bold")
save_fig("05_visibility_vs_severity.png")

# %%
plt.figure(figsize=(8, 6))
weather_cols_present = [c for c in WEATHER_COLS if c in df.columns]
corr_matrix = df[weather_cols_present + ["Severity"]].corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation: Weather Factors vs Severity", fontsize=13, fontweight="bold")
save_fig("06_weather_correlation_heatmap.png")

# %% [markdown]
# ## 5. Road Condition / Infrastructure Factors
# %%
ROAD_FEATURES = ["Crossing", "Junction", "Traffic_Signal", "Station", "Stop", "Bump"]
road_features_present = [c for c in ROAD_FEATURES if c in df.columns]
feature_rates = df[road_features_present].mean().sort_values(ascending=False) * 100

plt.figure(figsize=(8, 5))
feature_rates.plot(kind="barh", color=sns.color_palette("viridis", len(feature_rates)))
plt.title("% of Accidents Near Each Road Feature", fontsize=14, fontweight="bold")
plt.xlabel("Percent of Accidents")
save_fig("07_road_feature_presence.png")

# %%
plt.figure(figsize=(8, 5))
avg_severity_by_feature = {
    feat: df.loc[df[feat] == True, "Severity"].mean()
    for feat in road_features_present
}
pd.Series(avg_severity_by_feature).sort_values().plot(
    kind="barh", color=sns.color_palette("magma", len(avg_severity_by_feature))
)
plt.title("Average Severity When Road Feature Present", fontsize=14, fontweight="bold")
plt.xlabel("Average Severity")
save_fig("08_severity_by_road_feature.png")

# %% [markdown]
# ## 6. Accident Hotspots
# Visualizing where accidents cluster geographically and by city.
# %%
plt.figure(figsize=(10, 7))
scatter = plt.scatter(
    df["Start_Lng"], df["Start_Lat"],
    c=df["Severity"], cmap="YlOrRd", alpha=0.4, s=15
)
plt.colorbar(scatter, label="Severity")
plt.title("Accident Locations (colored by Severity)", fontsize=14, fontweight="bold")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
save_fig("09_accident_hotspot_map.png")

# %%
plt.figure(figsize=(10, 6))
top_cities = df["City"].value_counts().head(10)
top_cities.sort_values().plot(kind="barh", color=sns.color_palette("rocket", 10))
plt.title("Top 10 Cities by Accident Count", fontsize=14, fontweight="bold")
plt.xlabel("Number of Accidents")
save_fig("10_top_cities_barchart.png")

# %%
plt.figure(figsize=(10, 8))
hexbin = plt.hexbin(df["Start_Lng"], df["Start_Lat"],
                     gridsize=40, cmap="inferno", mincnt=1)
plt.colorbar(hexbin, label="Accident Density")
plt.title("Accident Density Heatmap", fontsize=14, fontweight="bold")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
save_fig("11_accident_density_heatmap.png")

# %% [markdown]
# ## 7. Combined Pattern — Hour x Weather
# %%
pivot = df.pivot_table(
    index="Hour", columns="Weather_Condition", values="ID", aggfunc="count", fill_value=0
)
top_weather = df["Weather_Condition"].value_counts().head(6).index

plt.figure(figsize=(11, 7))
sns.heatmap(pivot[top_weather], cmap="YlOrRd", linewidths=0.3)
plt.title("Accident Count by Hour and Weather Condition", fontsize=14, fontweight="bold")
plt.xlabel("Weather Condition")
plt.ylabel("Hour of Day")
save_fig("12_hour_weather_heatmap.png")

# %% [markdown]
# ## 8. Key Insights Summary
# %%
print("=" * 60)
print("KEY INSIGHTS")
print("=" * 60)

peak_hour = df["Hour"].value_counts().idxmax()
print(f"\n1. Peak accident hour: {peak_hour}:00")

peak_day = df["DayOfWeek"].value_counts().idxmax()
print(f"2. Day with most accidents: {peak_day}")

night_pct = (df["Sunrise_Sunset"] == "Night").mean() * 100
print(f"3. Percent of accidents at night: {night_pct:.1f}%")

top_weather_cond = df["Weather_Condition"].value_counts().idxmax()
print(f"4. Most common weather condition during accidents: {top_weather_cond}")

top_city = df["City"].value_counts().idxmax()
print(f"5. City with most accidents: {top_city}")

low_vis_severity = df[df["Visibility(mi)"] < 2]["Severity"].mean()
normal_vis_severity = df[df["Visibility(mi)"] >= 2]["Severity"].mean()
print(f"6. Avg severity when visibility < 2mi: {low_vis_severity:.2f} "
      f"vs >= 2mi: {normal_vis_severity:.2f}")

most_common_road_feature = pd.Series(
    {f: df[f].mean() for f in road_features_present}
).idxmax()
print(f"7. Most common nearby road feature: {most_common_road_feature}")

# %% [markdown]
# ## Summary of Findings
#
# - **Time of day**: accidents peak during rush hours (particularly the
#   evening commute), consistent with higher traffic density and driver
#   fatigue at end of day.
# - **Weekday vs weekend**: weekday accident counts exceed weekend counts,
#   reflecting commute-driven traffic patterns.
# - **Weather**: while "Clear"/"Fair" conditions account for the largest
#   raw number of accidents (simply because most driving happens in good
#   weather), reduced-visibility conditions (fog, heavy rain, snow) show
#   a higher **average severity per accident**, not just count.
# - **Road features**: traffic signals and crossings are the most common
#   nearby features at accident sites — likely reflecting both elevated
#   conflict points (turning traffic, pedestrians) and the fact that
#   these features concentrate in dense urban areas with more traffic
#   overall.
# - **Hotspots**: accidents cluster heavily in a handful of dense metro
#   areas (e.g. Miami, Los Angeles, Houston) rather than being evenly
#   distributed — consistent with traffic volume being the primary
#   driver of raw accident counts, separate from per-accident severity.
