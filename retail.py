import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

path = r"C:\Users\galal\Desktop\data analysis\Internship\Eleevo\tasks\3 Retail UCI\online_retail_II.csv"
df = pd.read_csv(path)
# Select and drop missing IDs
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
# The most recent date in your dataset
snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)
df['TotalAmount'] = df['Quantity'] * df['Price']

rfm = df.groupby('Customer ID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days,  # Recency
    'Invoice': 'nunique',  # Frequency
    'TotalAmount': 'sum'  # Monetary
}).reset_index()
rfm.rename(columns={
    'InvoiceDate': 'Recency',
    'Invoice': 'Frequency',
    'TotalAmount': 'Monetary'
}, inplace=True)
# Recency — lower is better, so reverse scoring
rfm['R_Score'] = pd.qcut(rfm['Recency'], 5, labels=[5, 4, 3, 2, 1])

# Frequency — higher is better
rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5])

# Monetary — higher is better
rfm['M_Score'] = pd.qcut(rfm['Monetary'], 5, labels=[1, 2, 3, 4, 5])

rfm['RFM_Score'] = (
        rfm['R_Score'].astype(int) +
        rfm['F_Score'].astype(int) +
        rfm['M_Score'].astype(int)
)


def segment_customer(df):
    if df['RFM_Score'] >= 13:
        return 'Champion'
    elif df['RFM_Score'] >= 10:
        return 'Loyal Customer'
    elif df['RFM_Score'] >= 8:
        return 'Potential Loyalist'
    elif df['RFM_Score'] >= 5:
        return 'At Risk'
    else:
        return 'inactive'


rfm['Segment'] = rfm.apply(segment_customer, axis=1)
rfm.to_csv('rfm_scored.csv', index=False)

# Count customers per segment
segment_counts = rfm['Segment'].value_counts()

# Plot
plt.figure(figsize=(8, 5))
segment_counts.plot(kind='bar', color='skyblue')
plt.title('Customer Distribution by RFM Segment')
plt.xlabel('RFM Segment')
plt.ylabel('Number of Customers')
plt.xticks(rotation=45)
plt.show()

# Example pivot table for visualization

# Make sure only numeric columns are included

# Convert M_Score to numeric only (forces invalid values to NaN)
rfm['M_Score'] = pd.to_numeric(rfm['M_Score'], errors='coerce')

# Now safely create pivot table
rfm_pivot = rfm.pivot_table(
    index='F_Score',
    columns='R_Score',
    values='M_Score',
    aggfunc='mean'
)
# Plot heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(rfm_pivot, cmap='YlGnBu', annot=True, fmt=".1f")
plt.title('RFM Heatmap (Monetary Score by Frequency & Recency)')
plt.xlabel('Recency Score')
plt.ylabel('Frequency Score')
plt.show()


avg_value = rfm.groupby('Segment')['Monetary'].mean().sort_values(ascending=False)

plt.figure(figsize=(8, 5))
avg_value.plot(kind='bar', color='lightgreen')
plt.title('Average Monetary Value by RFM Segment')
plt.xlabel('Segment')
plt.ylabel('Average Spending')
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(8, 6))
sns.scatterplot(x='Recency', y='Frequency', hue='Segment', data=rfm, palette='viridis')
plt.title('Customer Segmentation: Recency vs Frequency')
plt.xlabel('Recency (days since last purchase)')
plt.ylabel('Frequency (# of purchases)')
plt.legend(title='Segment')
plt.show()
