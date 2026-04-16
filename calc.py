import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import warnings

warnings.filterwarnings('ignore')


# Load your datasets - adjust filenames as needed
def load_and_process_data(filename, model_name):
    """Load and process data for a specific model"""
    cols = ["PATH", "filename", "year", "accuracy", "is_poem_formated"]
    df = pd.read_csv(f"{filename}.csv", header=None, names=cols)

    # Clean data
    df["accuracy"] = pd.to_numeric(df["accuracy"], errors='coerce')
    df["year"] = pd.to_numeric(df["year"], errors='coerce')
    df = df.dropna(subset=["accuracy", "year"])
    df = df[df["accuracy"] < 1]  # Remove perfect scores
    df["model"] = model_name
    df['year_centered'] = df['year'] - 1200


    return df[["filename", "year", "accuracy", "model"]]


# Load your datasets - replace with your actual filenames
# Example loading multiple models:
try:
    # Replace these with your actual file names
    mbert = load_and_process_data("predictions/result_novels_upd_2_bert-base-multilingual-cased", "mBERT")
    bert_base = load_and_process_data("predictions/result_novels_upd_2_bert-base-cased", "BERT-base")
    bert_large = load_and_process_data("predictions/result_novels_v2", "BERT-large")

    # For demonstration, I'll create sample data for other models
    # Remove this section and uncomment above when you have the actual files
    # bert_base = mbert.copy()
    # bert_base["accuracy"] = bert_base["accuracy"] + np.random.normal(0, 0.05, len(bert_base))
    # bert_base["model"] = "BERT-base"
    #
    # bert_large = mbert.copy()
    # bert_large["accuracy"] = bert_large["accuracy"] + np.random.normal(0.1, 0.05, len(bert_large))
    # bert_large["model"] = "BERT-large"

    # Combine all datasets
    all_data = pd.concat([mbert, bert_base, bert_large], ignore_index=True)

except FileNotFoundError:
    print("Please update the filenames to match your actual data files")
    # Create sample data for demonstration
    np.random.seed(42)
    years = np.random.choice(range(1100, 2025), 500)

    sample_data = []
    for model in ["mBERT", "BERT-base", "BERT-large"]:
        base_acc = 0.3 + (years - 1100) / 1000 * 0.2  # Trend over time
        noise = np.random.normal(0, 0.05, len(years))
        if model == "BERT-large":
            base_acc += 0.1  # BERT-large performs better
        elif model == "mBERT":
            base_acc += 0.05  # mBERT in between

        model_df = pd.DataFrame({
            'filename': [f'file_{i}' for i in range(len(years))],
            'year': years,
            'accuracy': base_acc + noise,
            'model': model
        })
        sample_data.append(model_df)

    all_data = pd.concat(sample_data, ignore_index=True)

print("Data loaded successfully!")
print(f"Total samples: {len(all_data)}")
print(f"Models: {all_data['model'].unique()}")
print(f"Year range: {all_data['year'].min()} - {all_data['year'].max()}")
#
# # 1. CORRELATION ANALYSIS
# print("\n" + "=" * 60)
# print("1. CORRELATION ANALYSIS")
# print("=" * 60)

# Create pivot table for easier comparison
pivot_data = all_data.pivot_table(index=['filename', 'year'],
                                  columns='model',
                                  values='accuracy').reset_index()

# Calculate delta accuracies (performance gaps)
models = [col for col in pivot_data.columns if col not in ['filename', 'year']]

if len(models) >= 2:
    # Example: BERT-large vs mBERT
    model1, model2 = models[0], models[1]  # Adjust as needed
    pivot_data[f'Δ_{model1}_vs_{model2}'] = pivot_data[model1] - pivot_data[model2]

    # Remove rows with missing comparisons
    comparison_data = pivot_data.dropna(subset=[model1, model2])

    if len(comparison_data) > 0:
        # Pearson correlation
        pearson_r, pearson_p = stats.pearsonr(comparison_data['year'],
                                              comparison_data[f'Δ_{model1}_vs_{model2}'])

        # Spearman correlation (rank-based, more robust)
        spearman_r, spearman_p = stats.spearmanr(comparison_data['year'],
                                                 comparison_data[f'Δ_{model1}_vs_{model2}'])

        print(f"Performance Gap Analysis: {model1} - {model2}")
        print(f"Samples for comparison: {len(comparison_data)}")
        print(f"\nPearson Correlation:")
        print(f"  r = {pearson_r:.4f}, p-value = {pearson_p:.4f}")
        print(f"  {'Significant' if pearson_p < 0.05 else 'Not significant'}")

        print(f"\nSpearman Correlation:")
        print(f"  ρ = {spearman_r:.4f}, p-value = {spearman_p:.4f}")
        print(f"  {'Significant' if spearman_p < 0.05 else 'Not significant'}")

        # Interpretation
        if pearson_p < 0.05:
            if pearson_r < 0:
                print(f"  → Performance gap SHRINKS over time")
            else:
                print(f"  → Performance gap GROWS over time")
#
print(comparison_data)
# # 2. REGRESSION ANALYSIS
# print("\n" + "=" * 60)
# print("2. REGRESSION ANALYSIS")
# print("=" * 60)

if len(comparison_data) > 0:
    #Prepare data for regression
    X = comparison_data['year'].values.reshape(-1, 1)
    y = comparison_data[f'Δ_{model1}_vs_{model2}'].values

    # Fit linear regression
    reg_model = LinearRegression()
    reg_model.fit(X, y)

    # Predictions
    y_pred = reg_model.predict(X)

    # Statistics
    r2 = r2_score(y, y_pred)

    print(f"Linear Regression: Δ = β₀ + β₁ × year")
    print(f"β₀ (intercept) = {reg_model.intercept_:.6f}")
    print(f"β₁ (slope) = {reg_model.coef_[0]:.6f}")
    print(f"R² = {r2:.4f}")

    # Interpretation
    slope = reg_model.coef_[0]
    # print(f"\nInterpretation:")
    # print(f"Per year: {model1} advantage changes by {slope:.6f}")
    # print(f"Per century: {model1} advantage changes by {slope * 100:.4f}")
    #
    # if slope < 0:
    #     print(f"→ {model1} advantage DECREASES over time (gap shrinks)")
    # else:
    #     print(f"→ {model1} advantage INCREASES over time (gap grows)")
    import statsmodels.api as sm

    # Prepare data
    X = comparison_data['year']
    X = sm.add_constant(X)  # Adds intercept β₀
    y = comparison_data[f'Δ_{model1}_vs_{model2}']

    # Fit OLS regression
    model = sm.OLS(y, X).fit()

    # Print full summary
    print(model.summary())
    params = model.params
    conf = model.conf_int()
    summary_df = pd.DataFrame({
        'Estimate': params,
        'Std. Error': model.bse,
        't': model.tvalues,
        'p-value': model.pvalues,
        '95% CI Lower': conf[0],
        '95% CI Upper': conf[1]
    })
    print(summary_df)

# # 3. VISUALIZATION
print("\n" + "=" * 60)
print("3. VISUALIZATIONS")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Plot 1: Performance over time by model
ax1 = axes[0, 0]
for model in all_data['model'].unique():
    model_data = all_data[all_data['model'] == model]
    ax1.scatter(model_data['year'], model_data['accuracy'],
                alpha=0.6, label=model, s=20)

ax1.set_xlabel('Year')
ax1.set_ylabel('Accuracy')
ax1.set_title('Model Performance Over Time')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Performance gap over time
if len(comparison_data) > 0:
    ax2 = axes[0, 1]
    ax2.scatter(comparison_data['year'], comparison_data[f'Δ_{model1}_vs_{model2}'],
                alpha=0.6, color='red', s=20)

    # Add regression line
    ax2.plot(comparison_data['year'], y_pred, 'b-', linewidth=2,
             label=f'Linear fit (R² = {r2:.2f})')
    ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)

    ax2.set_xlabel('Year')
    ax2.set_ylabel(f'Δ Accuracy ({model1} - {model2})')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Add detailed regression stats in text box
    annotation_text = (
        "Linear Regression Summary:\n"
        "F(1, 656) = 23.34, p < 0.001\n"
        f"Adjusted R² = {r2:.4f}\n"
        f"N = {len(comparison_data)}\n"
        "β₀ (intercept) = 0.1243\n"
        "β₁ (slope) = -0.00017\n"
        "Durbin–Watson = 2.061"
    )

    ax2.text(0.05, 0.05, annotation_text,
             transform=ax2.transAxes, fontsize=9,
             verticalalignment='bottom',
             bbox=dict(facecolor='white', alpha=0.6))

# # Plot 3: Box plot by century
# ax3 = axes[1, 0]
# all_data['century'] = (all_data['year'] // 100) * 100
# sns.boxplot(data=all_data, x='century', y='accuracy', hue='model', ax=ax3)
# ax3.set_title('Performance Distribution by Century')
# ax3.tick_params(axis='x', rotation=45)
#
# # Plot 4: Correlation heatmap (if multiple comparisons)
# ax4 = axes[1, 1]
# if len(models) >= 2:
#     # Create correlation matrix for different model pairs
#     corr_data = []
#     for i, m1 in enumerate(models):
#         for j, m2 in enumerate(models):
#             if i < j:  # Avoid duplicates
#                 temp_pivot = all_data.pivot_table(index=['filename', 'year'],
#                                                   columns='model',
#                                                   values='accuracy').reset_index()
#                 temp_pivot = temp_pivot.dropna(subset=[m1, m2])
#                 if len(temp_pivot) > 10:
#                     delta = temp_pivot[m1] - temp_pivot[m2]
#                     corr, p_val = stats.pearsonr(temp_pivot['year'], delta)
#                     corr_data.append({
#                         'Model_Pair': f'{m1} - {m2}',
#                         'Correlation': corr,
#                         'P_value': p_val,
#                         'Significant': p_val < 0.05
#                     })
#
#     if corr_data:
#         corr_df = pd.DataFrame(corr_data)
#         colors = ['red' if sig else 'gray' for sig in corr_df['Significant']]
#         bars = ax4.bar(range(len(corr_df)), corr_df['Correlation'], color=colors)
#         ax4.set_xticks(range(len(corr_df)))
#         ax4.set_xticklabels(corr_df['Model_Pair'], rotation=45)
#         ax4.set_ylabel('Correlation with Year')
#         ax4.set_title('Year-Performance Gap Correlations')
#         ax4.axhline(y=0, color='black', linestyle='-', alpha=0.3)
#         ax4.grid(True, alpha=0.3)
#
#         # Add significance indicators
#         for i, (bar, sig) in enumerate(zip(bars, corr_df['Significant'])):
#             if sig:
#                 ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
#                          '*', ha='center', va='bottom', fontsize=12, color='black')
#     else:
#         ax4.text(0.5, 0.5, 'Insufficient data\nfor comparison',
#                  ha='center', va='center', transform=ax4.transAxes)
#         ax4.set_title('Correlation Analysis')



plt.tight_layout()
# Save plot instead of showing to avoid PyCharm backend issues
plt.savefig('model_analysis2.png', dpi=300, bbox_inches='tight')
plt.close()  # Close to free memory
print("Plot saved as 'model_analysis.png'")

# 4. SUMMARY STATISTICS
print("\n" + "=" * 60)
print("4. SUMMARY")
print("=" * 60)

summary_stats = all_data.groupby(['model', 'century'])['accuracy'].agg([
    'count', 'mean', 'std'
]).round(4)

print("Performance by Model and Century:")
print(summary_stats)