import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.model_selection import train_test_split


# ─────────────────────────────────────────────
#  Load & Clean
# ─────────────────────────────────────────────
# The CSV has a header typo ('DiscountDLC count') that shifts columns.
# We define them explicitly to ensure 'Positive', 'Peak CCU', etc. map correctly.
cols = [
    'AppID', 'Name', 'Release date', 'Estimated owners', 'Peak CCU', 
    'Required age', 'Price', 'Discount', 'DLC count', 'About the game', 
    'Supported languages', 'Full audio languages', 'Reviews', 'Header image', 
    'Website', 'Support url', 'Support email', 'Windows', 'Mac', 'Linux', 
    'Metacritic score', 'Metacritic url', 'User score', 'Positive', 'Negative', 
    'Score rank', 'Achievements', 'Recommendations', 'Notes', 
    'Average playtime forever', 'Average playtime two weeks', 
    'Median playtime forever', 'Median playtime two weeks', 
    'Developers', 'Publishers', 'Categories', 'Genres', 'Tags', 
    'Screenshots', 'Movies'
]

df = pd.read_csv('./SteamDataset/games.csv', names=cols, skiprows=1, low_memory=False)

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

# Review ratio (positivity rate)
df['total_reviews'] = (df['Positive'] + df['Negative']).fillna(0)
df['review_ratio'] = df['Positive'] / df['total_reviews'].replace(0, np.nan)

# Filter to games with meaningful data
# Note: Allowing Peak CCU >= 0 now that mapping is fixed preserves ~18k rows
analysis_df = df[
    (df['avg_owners'] > 0) &
    (df['Peak CCU'] >= 0) & 
    (df['Price'] >= 0) &
    (df['total_reviews'] >= 10)
].copy()

# Log-transform heavily skewed columns for better visualisation
analysis_df['log_owners'] = np.log10(analysis_df['avg_owners'])
analysis_df['log_peak_ccu'] = np.log10(analysis_df['Peak CCU'] + 1) # +1 to handle 0s
analysis_df['log_reviews'] = np.log10(analysis_df['total_reviews'])


# ─────────────────────────────────────────────
#  Feature Engineering for ML
# ─────────────────────────────────────────────
# Log-transform more variables needed for modelling
analysis_df['log_reviews'] = np.log1p(analysis_df['total_reviews'])
analysis_df['log_achievements'] = np.log1p(analysis_df['Achievements'])
analysis_df['log_playtime'] = np.log1p(analysis_df['Average playtime forever'])

# Convert 'Genre', 'Tags', 'Developer', 'Publisher' → numeric vectors
# Combine multi-valued columns into single semicolon-separated strings
for col in ['Genre', 'Tags', 'Developer', 'Publisher']:
    if col in analysis_df.columns:
        analysis_df[f'_{col}'] = analysis_df[col].fillna('').astype(str).str.replace(';', ',')


# ─────────────────────────────────────────────
#  Price tiers
# ─────────────────────────────────────────────
def price_tier(p):
    if pd.isna(p):
        return 'Unknown'
    if p == 0:
        return 'Free'
    if p <= 5:
        return 'Budget (<$5)'
    if p <= 20:
        return 'Mid-range ($5-20)'
    if p <= 60:
        return 'Premium ($20-60)'
    return 'High-end (>$60)'

analysis_df['price_tier'] = analysis_df['Price'].apply(price_tier)

# ─────────────────────────────────────────────
#  Success Labeling
# ─────────────────────────────────────────────
# Success = Ownership exceeds the 75th percentile within its price tier
thresholds = analysis_df.groupby('price_tier')['avg_owners'].quantile(0.75)
print("\nSuccess Thresholds (75th percentile) per Price Tier:")
print(thresholds)

analysis_df['is_successful'] = analysis_df.apply(
    lambda row: 1 if row['avg_owners'] > thresholds[row['price_tier']] else 0,
    axis=1
)

print("\nSuccess Label Distribution:")
print(analysis_df['is_successful'].value_counts(normalize=True))

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ─────────────────────────────────────────────
#  Create numeric feature matrix
# ─────────────────────────────────────────────
FEATURES = [
    'log_peak_ccu', 'log_reviews', 'log_achievements',
    'log_playtime', 'Price', 'review_ratio'
]

# Select columns that exist
features = [f for f in FEATURES if f in analysis_df.columns]

# Prepare X and y
X = analysis_df[features].fillna(0)  # Handle any unexpected NaNs
y = analysis_df['is_successful']

# Split data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features (Crucial for Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

# ══════════════════════════════════════════════
#  Logistic Regression
# ══════════════════════════════════════════════
print("\n--- Logistic Regression ---")
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_train_scaled, y_train)
lr_preds = lr_model.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, lr_preds))
print("\nClassification Report:")
print(classification_report(y_test, lr_preds))

# ══════════════════════════════════════════════
#  Random Forest
# ══════════════════════════════════════════════
print("\n--- Random Forest ---")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train) # RF handles non-scaled data fine
rf_preds = rf_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, rf_preds))
print("\nClassification Report:")
print(classification_report(y_test, rf_preds))

# Feature Importance from Random Forest
importances = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=False)
print("\nRandom Forest Feature Importance:")
print(importances)
