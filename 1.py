import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# PHASE 1: LOAD & CLEAN POPULATION DATA (The Denominator)
# ---------------------------------------------------------
# Load the file
df_pop = pd.read_csv('estat_migr_pop1ctz.tsv', sep='\t')

# Split the messy first column
first_col = df_pop.columns[0]
new_cols = first_col.split(',')
df_pop[new_cols] = df_pop[first_col].str.split(',', expand=True)
df_pop = df_pop.rename(columns={new_cols[-1]: 'geo'}).drop(columns=[first_col])
df_pop.columns = df_pop.columns.str.strip()

# Filter: We use 'TOTAL' (All people) and 'NAT' (Nationals)
# We use 'sex' == 'T' to include both males and females automatically
df_pop = df_pop[
    (df_pop['citizen'].isin(['TOTAL', 'NAT'])) &
    (df_pop['age'] == 'TOTAL') &
    (df_pop['sex'] == 'T') & 
    (df_pop['unit'] == 'NR')
]

# Melt to Long Format (Year as a column)
id_vars = [c for c in ['freq', 'citizen', 'age', 'unit', 'sex', 'geo'] if c in df_pop.columns]
val_vars = [c for c in df_pop.columns if c not in id_vars]
df_pop_long = df_pop.melt(id_vars=id_vars, value_vars=val_vars, var_name='year', value_name='count')

# Clean numeric values (remove Eurostat flags like 'b', 'p')
df_pop_long['count'] = pd.to_numeric(
    df_pop_long['count'].astype(str).str.replace(r'[^\d\.]', '', regex=True), 
    errors='coerce'
)
df_pop_long['year'] = df_pop_long['year'].astype(str).str.strip()

# Pivot to calculate Foreigners (Total - Nationals)
df_pop_wide = df_pop_long.pivot_table(index=['geo', 'year'], columns='citizen', values='count').reset_index()

# CALCULATION 1: Foreign Population
df_pop_wide['FOR'] = df_pop_wide['TOTAL'] - df_pop_wide['NAT']

# CALCULATION 2: Percentage of Foreigners (for the Scatter Plot context)
df_pop_wide['foreigner_pct'] = (df_pop_wide['FOR'] / df_pop_wide['TOTAL']) * 100

# Prepare for Merge
df_pop_for_merge = df_pop_wide.melt(
    id_vars=['geo', 'year', 'foreigner_pct'], 
    value_vars=['NAT', 'FOR'], 
    var_name='citizen', 
    value_name='pop_count'
)

# ---------------------------------------------------------
# PHASE 2: LOAD & CLEAN PRISONER DATA (The Numerator)
# ---------------------------------------------------------
df_pris = pd.read_csv('estat_crim_pris_ctz.tsv', sep='\t')

# Split the messy first column
first_col = df_pris.columns[0]
new_cols = first_col.split(',')
df_pris[new_cols] = df_pris[first_col].str.split(',', expand=True)
df_pris = df_pris.rename(columns={new_cols[-1]: 'geo'}).drop(columns=[first_col])
df_pris.columns = df_pris.columns.str.strip()

# Filter: Raw counts (NR) for Foreigners (FOR) and Nationals (NAT)
df_pris = df_pris[(df_pris['citizen'].isin(['FOR', 'NAT'])) & (df_pris['unit'] == 'NR')]

# Melt to Long Format
id_vars = [c for c in ['freq', 'citizen', 'unit', 'geo'] if c in df_pris.columns]
val_vars = [c for c in df_pris.columns if c not in id_vars]
df_pris_long = df_pris.melt(id_vars=id_vars, value_vars=val_vars, var_name='year', value_name='count')

# Clean numeric values
df_pris_long['count'] = pd.to_numeric(
    df_pris_long['count'].astype(str).str.replace(r'[^\d\.]', '', regex=True), 
    errors='coerce'
)
df_pris_long['year'] = df_pris_long['year'].astype(str).str.strip()
df_pris_final = df_pris_long[['geo', 'year', 'citizen', 'count']].rename(columns={'count': 'pris_count'})

# ---------------------------------------------------------
# PHASE 3: MERGE & ANALYZE
# ---------------------------------------------------------
df_final = pd.merge(df_pris_final, df_pop_for_merge, on=['geo', 'year', 'citizen'], how='inner')

# CALCULATION 3: Incarceration Rate (Probability per 100k)
df_final['incarceration_rate'] = (df_final['pris_count'] / df_final['pop_count']) * 100000

# Pivot for comparison
df_analysis = df_final.pivot_table(
    index=['geo', 'year', 'foreigner_pct'], 
    columns='citizen', 
    values='incarceration_rate'
).reset_index()

# CALCULATION 4: The Ratio (Relative Likelihood)
# Rate Foreigners / Rate Nationals
df_analysis['ratio'] = df_analysis['FOR'] / df_analysis['NAT']

# Data Quality: Drop missing values/infinities
df_clean = df_analysis.replace([float('inf'), -float('inf')], pd.NA).dropna()

# Filter for recent years (2015-2023)
df_clean['year'] = df_clean['year'].astype(int)
df_recent = df_clean[df_clean['year'] >= 2015]

# Save Data
df_recent.to_csv('final_ratio_data.csv', index=False)

# ---------------------------------------------------------
# PHASE 4: VISUALIZE (Neutral Terminology)
# ---------------------------------------------------------
sns.set_style("whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(24, 7))

# 1. Bar Chart: Ranking (Who has the highest ratio?)
# Using 2021 as the reference year
df_2021 = df_recent[df_recent['year'] == 2021].sort_values('ratio', ascending=False).head(10)

# FIX: Added hue='geo' and legend=False to silence the warning
sns.barplot(data=df_2021, x='geo', y='ratio', hue='geo', palette='Reds_r', legend=False, ax=axes[0])

axes[0].set_title('Top 10 Countries: Relative Likelihood of Incarceration (2021)', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Ratio (Foreign Rate / National Rate)')
axes[0].axhline(1, color='black', linestyle='--')
axes[0].text(0, 1.1, 'Equal Likelihood (1.0)', color='black', fontsize=10)

# 2. Line Chart: Timeline (Is the ratio changing?)
selected_countries = ['AT', 'DE', 'IT', 'ES', 'GR'] # Austria, Germany, Italy, Spain, Greece
df_trend = df_recent[df_recent['geo'].isin(selected_countries)]

sns.lineplot(data=df_trend, x='year', y='ratio', hue='geo', marker='o', ax=axes[1])
axes[1].set_title('Incarceration Ratio Trends (2015-2023)', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Ratio')
axes[1].legend(title='Country')

# 3. Scatter Plot: Context (Does population size matter?)
df_corr = df_recent[df_recent['year'] == 2021]

sns.scatterplot(
    data=df_corr, x='foreigner_pct', y='ratio', 
    size='FOR', sizes=(50, 400), hue='geo', legend=False, ax=axes[2]
)
# Add a neutral trend line
sns.regplot(
    data=df_corr, x='foreigner_pct', y='ratio', 
    scatter=False, ax=axes[2], color='gray', line_kws={'linestyle':'--'}
)

axes[2].set_title('Ratio vs. Foreign Population Share (2021)', fontsize=14, fontweight='bold')
axes[2].set_xlabel('Percentage of Foreigners in Population (%)')
axes[2].set_ylabel('Incarceration Ratio')

plt.tight_layout()
plt.savefig('final_project_visualizations.png')
print("Processing complete. Visualizations saved as 'final_project_visualizations.png'.")
print("Cleaned data saved as 'final_ratio_data.csv'.")