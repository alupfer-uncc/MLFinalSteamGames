import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# ─────────────────────────────────────────────
#  Load & Clean
# ─────────────────────────────────────────────
df = pd.read_csv('./SteamDataset/games.csv')

# Parse "Estimated owners" range (e.g. "20000 - 50000") → numeric midpoint
def parse_owners(s):
    if pd.isna(s):
        return np.nan
    parts = str(s).replace(',', '').split(' - ')
    try:
        nums = [int(p) for p in parts]
        return sum(nums) / len(nums)
    except ValueError:
        return np.nan

df['avg_owners'] = df['Estimated owners'].apply(parse_owners)

# Release year
df['release_year'] = pd.to_datetime(df['Release date'], errors='coerce').dt.year

# Review ratio (positivity rate)
df['total_reviews'] = df['Positive'] + df['Negative']
df['review_ratio'] = df['Positive'] / df['total_reviews'].replace(0, np.nan)

# Filter to games with meaningful data
analysis_df = df[
    (df['avg_owners'] > 0) &
    (df['Peak CCU'] > 0) &
    (df['Price'] >= 0) &
    (df['total_reviews'] >= 10)
].copy()

# Log-transform heavily skewed columns for better visualisation
analysis_df['log_owners'] = np.log10(analysis_df['avg_owners'])
analysis_df['log_peak_ccu'] = np.log10(analysis_df['Peak CCU'])
analysis_df['log_reviews'] = np.log10(analysis_df['total_reviews'])

print(f"Rows in filtered dataset: {len(analysis_df):,}")

# ─────────────────────────────────────────────
#  Shared style
# ─────────────────────────────────────────────
sns.set_theme(style='darkgrid', palette='muted')
ALPHA = 0.35
S = 10  # marker size

# ══════════════════════════════════════════════
#  PLOT 1 – Peak CCU vs Estimated Owners
#  Shows whether concurrent-player peaks align
#  with overall install base.
# ══════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(analysis_df['log_owners'], analysis_df['log_peak_ccu'],
           alpha=ALPHA, s=S, color='steelblue', edgecolors='none')

# Trend line
m, b = np.polyfit(analysis_df['log_owners'], analysis_df['log_peak_ccu'], 1)
x_line = np.linspace(analysis_df['log_owners'].min(), analysis_df['log_owners'].max(), 200)
ax.plot(x_line, m * x_line + b, color='tomato', linewidth=1.8, label=f'Trend (slope={m:.2f})')

ax.set_xlabel('Estimated Owners (log_(10))', fontsize=12)
ax.set_ylabel('Peak CCU (log_(10))', fontsize=12)
ax.set_title('Peak CCU vs Estimated Owners\n(log–log scale)', fontsize=13, fontweight='bold')
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'10^{v:.0f}'))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'10^{v:.0f}'))
ax.legend()
plt.tight_layout()
plt.savefig('plot1_peak_ccu_vs_owners.png', dpi=150)
plt.show()

# ══════════════════════════════════════════════
#  PLOT 2 – Review Ratio vs Estimated Owners
#  Does a larger player base correlate with
#  higher or lower positivity?
# ══════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 6))
sc = ax.scatter(analysis_df['log_owners'], analysis_df['review_ratio'],
                alpha=ALPHA, s=S, c=analysis_df['log_peak_ccu'],
                cmap='RdYlGn', edgecolors='none')
cb = plt.colorbar(sc, ax=ax)
cb.set_label('Peak CCU (log_(10))', fontsize=10)

ax.set_xlabel('Estimated Owners (log_(10))', fontsize=12)
ax.set_ylabel('Positive Review Ratio', fontsize=12)
ax.set_title('Review Positivity vs Estimated Owners\n(colour = Peak CCU)', fontsize=13, fontweight='bold')
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'10^{v:.0f}'))
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
plt.tight_layout()
plt.savefig('plot2_review_ratio_vs_owners.png', dpi=150)
plt.show()

# ══════════════════════════════════════════════
#  PLOT 3 – Price vs Estimated Owners (scatter)
#  Classic question: do cheaper games sell more?
# ══════════════════════════════════════════════
price_df = analysis_df[analysis_df['Price'] <= 70].copy()

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(price_df['Price'], price_df['log_owners'],
           alpha=ALPHA, s=S, color='mediumseagreen', edgecolors='none')

m2, b2 = np.polyfit(price_df['Price'], price_df['log_owners'], 1)
x2 = np.linspace(0, 70, 200)
ax.plot(x2, m2 * x2 + b2, color='tomato', linewidth=1.8, label=f'Trend (slope={m2:.4f})')

ax.set_xlabel('Price (USD)', fontsize=12)
ax.set_ylabel('Estimated Owners (log_(10))', fontsize=12)
ax.set_title('Estimated Owners vs Price\n(games ≤ $70)', fontsize=13, fontweight='bold')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'10^{v:.0f}'))
ax.legend()
plt.tight_layout()
plt.savefig('plot3_owners_vs_price.png', dpi=150)
plt.show()

# ══════════════════════════════════════════════
#  PLOT 4 – Owners by Price Tier (boxplot)
#  Bucket games into free / budget / mid / premium
#  and compare their owner distributions.
# ══════════════════════════════════════════════
def price_tier(p):
    if p == 0:
        return 'Free'
    elif p < 10:
        return 'Budget\n(<$10)'
    elif p < 20:
        return 'Mid-range\n($10–$20)'
    elif p < 40:
        return 'Premium\n($20–$40)'
    else:
        return 'Deluxe\n(>$40)'

tier_order = ['Free', 'Budget\n(<$10)', 'Mid-range\n($10–$20)', 'Premium\n($20–$40)', 'Deluxe\n(>$40)']
price_df2 = analysis_df.copy()
price_df2['price_tier'] = price_df2['Price'].apply(price_tier)

fig, ax = plt.subplots(figsize=(9, 6))
sns.boxplot(data=price_df2, x='price_tier', y='log_owners', order=tier_order,
            palette='Set2', linewidth=1.2, fliersize=2, ax=ax)
ax.set_xlabel('Price Tier', fontsize=12)
ax.set_ylabel('Estimated Owners (log_(10))', fontsize=12)
ax.set_title('Estimated Owners Distribution by Price Tier', fontsize=13, fontweight='bold')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'10^{v:.0f}'))
plt.tight_layout()
plt.savefig('plot4_owners_by_price_tier.png', dpi=150)
plt.show()

# ══════════════════════════════════════════════
#  PLOT 5 – Average Playtime vs Estimated Owners
#  Engagement (playtime) as a proxy for success.
# ══════════════════════════════════════════════
play_df = analysis_df[analysis_df['Average playtime forever'] > 0].copy()
play_df['log_playtime'] = np.log10(play_df['Average playtime forever'])

fig, ax = plt.subplots(figsize=(8, 6))
sc2 = ax.scatter(play_df['log_playtime'], play_df['log_owners'],
                 alpha=ALPHA, s=S, c=play_df['review_ratio'],
                 cmap='RdYlGn', vmin=0, vmax=1, edgecolors='none')
cb2 = plt.colorbar(sc2, ax=ax)
cb2.set_label('Positive Review Ratio', fontsize=10)

m3, b3 = np.polyfit(play_df['log_playtime'], play_df['log_owners'], 1)
x3 = np.linspace(play_df['log_playtime'].min(), play_df['log_playtime'].max(), 200)
ax.plot(x3, m3 * x3 + b3, color='navy', linewidth=1.8, label=f'Trend (slope={m3:.2f})')

ax.set_xlabel('Avg Playtime – All Time (log_(10) minutes)', fontsize=12)
ax.set_ylabel('Estimated Owners (log_(10))', fontsize=12)
ax.set_title('Estimated Owners vs Average Playtime\n(colour = review positivity)', fontsize=13, fontweight='bold')
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'10^{v:.0f}'))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'10^{v:.0f}'))
ax.legend()
plt.tight_layout()
plt.savefig('plot5_owners_vs_playtime.png', dpi=150)
plt.show()

# ══════════════════════════════════════════════
#  PLOT 6 – Peak CCU by Release Year (boxplot)
#  How has player engagement evolved over time?
# ══════════════════════════════════════════════
year_df = analysis_df[
    (analysis_df['release_year'] >= 2010) &
    (analysis_df['release_year'] <= 2023)
].copy()

fig, ax = plt.subplots(figsize=(12, 6))
sns.boxplot(data=year_df, x='release_year', y='log_peak_ccu',
            palette='coolwarm', linewidth=1.0, fliersize=1.5, ax=ax)
ax.set_xlabel('Release Year', fontsize=12)
ax.set_ylabel('Peak CCU (log_(10))', fontsize=12)
ax.set_title('Peak CCU Distribution by Release Year', fontsize=13, fontweight='bold')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'10^{v:.0f}'))
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('plot6_peak_ccu_by_year.png', dpi=150)
plt.show()

# ══════════════════════════════════════════════
#  PLOT 7 – Achievements vs Estimated Owners
#  Do games with more achievements attract more players?
# ══════════════════════════════════════════════
ach_df = analysis_df[analysis_df['Achievements'] > 0].copy()
ach_df['log_achievements'] = np.log10(ach_df['Achievements'])

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(ach_df['log_achievements'], ach_df['log_owners'],
           alpha=ALPHA, s=S, color='mediumpurple', edgecolors='none')

m4, b4 = np.polyfit(ach_df['log_achievements'], ach_df['log_owners'], 1)
x4 = np.linspace(ach_df['log_achievements'].min(), ach_df['log_achievements'].max(), 200)
ax.plot(x4, m4 * x4 + b4, color='tomato', linewidth=1.8, label=f'Trend (slope={m4:.2f})')

ax.set_xlabel('Number of Achievements (log_(10))', fontsize=12)
ax.set_ylabel('Estimated Owners (log_(10))', fontsize=12)
ax.set_title('Estimated Owners vs Number of Achievements', fontsize=13, fontweight='bold')
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'10^{v:.0f}'))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'10^{v:.0f}'))
ax.legend()
plt.tight_layout()
plt.savefig('plot7_owners_vs_achievements.png', dpi=150)
plt.show()

print("All plots saved.")