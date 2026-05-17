"""
CSW Africa Research: Complete Code for All Tables and Figures
==============================================================
Title: Unveiling Research Trends and Thematic Shifts in Commercial Sex Work 
       Literature in Africa — A Text Mining and Machine Learning Approach

Author: Youssouf Bouzir
Date: May 2026

This script reproduces all 2 tables and 12 figures from the research paper.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
import warnings
from collections import Counter
warnings.filterwarnings('ignore')

# NLP and ML imports
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from wordcloud import WordCloud
from textblob import TextBlob
import networkx as nx

# Download required NLTK data
for corpus in ['punkt', 'stopwords', 'wordnet', 'omw-1.4', 'punkt_tab']:
    nltk.download(corpus, quiet=True)

# Create output directories
os.makedirs('figures', exist_ok=True)
os.makedirs('tables', exist_ok=True)

print("=" * 70)
print("CSW AFRICA TEXT MINING: REPRODUCIBLE RESEARCH CODE")
print("=" * 70)

# ============================================================================
# SECTION 1: DATA LOADING AND PREPROCESSING
# ============================================================================
print("\n[1/14] Loading and preprocessing data...")

# Load dataset (assumes file is in current directory)
df = pd.read_csv('pubmed_sexwork_africa2.csv')
df = df.dropna(subset=['Pub_Year'])
df['Pub_Year'] = df['Pub_Year'].astype(int)
df['Abstract'] = df['Abstract'].fillna('')
df['Title'] = df['Title'].fillna('')
df['text_combined'] = df['Title'] + ' ' + df['Abstract']

# Define stop words
stop_words = set(stopwords.words('english'))
extra_stops = {
    'sex', 'worker', 'workers', 'female', 'study', 'results', 'data', 'work',
    'among', 'associated', 'women', 'hiv', 'africa', 'african', 'sub', 'saharan',
    'background', 'method', 'methods', 'conclusion', 'conclusions', 'objective',
    'objectives', 'result', 'finding', 'findings', 'participant', 'participants',
    'used', 'using', 'based', 'conducted', 'p', 'ci', 'aor', 'fsw', 'vs', 'may',
    'also', 'high', 'higher', 'low', 'lower', 'however', 'thus', 'therefore',
    'although', 'within', 'between', 'across', 'including', 'included', 'reported',
    'report', 'showed', 'assessed', 'analysis', 'analyses', 'model', 'models',
    'use', 'uses', 'significant', 'significantly', 'increased', 'decreased',
    'compared', 'related', 'number', 'rate', 'rates', 'risk', 'health',
    'infection', 'prevalence', 'intervention', 'population', 'prevention'
}
stop_words.update(extra_stops)

# Preprocessing function
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = word_tokenize(text)
    return [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words and len(t) > 2]

df['tokens_str'] = df['text_combined'].apply(preprocess_text).apply(lambda x: ' '.join(x))

print(f"✓ Loaded {len(df)} publications spanning {df['Pub_Year'].min()}-{df['Pub_Year'].max()}")

# ============================================================================
# TABLE 1: DATASET SUMMARY METRICS
# ============================================================================
print("\n[2/14] Generating Table 1: Dataset Summary Metrics...")

all_authors = df['Authors'].fillna('').str.split(';|,').explode().str.strip()
all_authors = all_authors[all_authors != '']

metrics = {
    "Metric": [
        "Total Publications",
        "Year Span",
        "Unique Journals",
        "Most Active Journal",
        "Unique Authors",
        "Most Prolific Author",
        "Records with Abstracts",
        "Peak Period (2020-2025) Publications"
    ],
    "Value": [
        len(df),
        f"{df['Pub_Year'].min()} – {df['Pub_Year'].max()}",
        df['Journal'].nunique(),
        f"{df['Journal'].value_counts().index[0]} ({df['Journal'].value_counts().iloc[0]} pubs)",
        all_authors.nunique(),
        f"{all_authors.value_counts().index[0]} ({all_authors.value_counts().iloc[0]} pubs)",
        f"{(df['Abstract'] != '').sum()} ({((df['Abstract'] != '').sum()/len(df)*100):.1f}%)",
        len(df[df['Pub_Year'] >= 2020])
    ]
}

summary_df = pd.DataFrame(metrics)
summary_df.to_csv('tables/table1_dataset_summary.csv', index=False)
print("✓ Table 1 saved to tables/table1_dataset_summary.csv")

# ============================================================================
# FIGURE 1: ANNUAL PUBLICATION TRENDS AND DECADAL GROWTH
# ============================================================================
print("\n[3/14] Generating Figure 1: Publication Trends...")

year_counts = df['Pub_Year'].value_counts().sort_index()

bins = [1975, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2026]
labels = ['1975-79', '1980-84', '1985-89', '1990-94', '1995-99',
          '2000-04', '2005-09', '2010-14', '2015-19', '2020-25']
df['decade_bin'] = pd.cut(df['Pub_Year'], bins=bins, labels=labels, right=False)
decade_counts = df['decade_bin'].value_counts().sort_index()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Annual line chart
axes[0].fill_between(year_counts.index, year_counts.values, alpha=0.35, color='steelblue')
axes[0].plot(year_counts.index, year_counts.values, color='steelblue', linewidth=2, marker='o', markersize=3)
axes[0].set_title('Annual Publication Output (1977–2025)', fontweight='bold')
axes[0].set_xlabel('Year')
axes[0].set_ylabel('Number of Publications')
axes[0].axvline(x=2000, color='gray', linestyle='--', alpha=0.5, label='Year 2000')
axes[0].axvline(x=2010, color='coral', linestyle='--', alpha=0.5, label='Year 2010')
axes[0].legend(fontsize=8)
axes[0].grid(axis='y', alpha=0.3)

# Decadal bar chart
colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(decade_counts)))
bars = axes[1].bar(range(len(decade_counts)), decade_counts.values, color=colors, edgecolor='white', linewidth=0.8)
axes[1].set_xticks(range(len(decade_counts)))
axes[1].set_xticklabels(labels, rotation=35, ha='right')
axes[1].set_title('Publication Volume by Period', fontweight='bold')
axes[1].set_ylabel('Number of Publications')
for bar, val in zip(bars, decade_counts.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 str(val), ha='center', va='bottom', fontsize=8)
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('figures/fig1_publication_trends.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 1 saved to figures/fig1_publication_trends.png")

# ============================================================================
# FIGURE 2: TOP 10 JOURNALS
# ============================================================================
print("\n[4/14] Generating Figure 2: Top 10 Journals...")

journal_counts = df['Journal'].value_counts()
top_10_journals = journal_counts.head(10)
total_pubs = len(df)

plt.figure(figsize=(10, 4))
ax = sns.barplot(x=top_10_journals.values, y=top_10_journals.index, palette='viridis')
for i, p in enumerate(ax.patches):
    width = p.get_width()
    pct = (width / total_pubs) * 100
    ax.text(width + 0.5, p.get_y() + p.get_height()/2, 
            f'{int(width)} ({pct:.1f}%)', va='center')
plt.xlabel('Number of Publications')
plt.ylabel('Journal')
plt.xlim(0, top_10_journals.max() + 5)
plt.tight_layout()
plt.savefig('figures/fig2_top10_journals.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 2 saved to figures/fig2_top10_journals.png")

# ============================================================================
# SECTION 2: LDA TOPIC MODELING (8 TOPICS)
# ============================================================================
print("\n[5/14] Training LDA model (8 topics)...")

cv = CountVectorizer(max_df=0.90, min_df=3, max_features=1500, ngram_range=(1, 2))
dtm = cv.fit_transform(df['tokens_str'])
feature_names = cv.get_feature_names_out()

lda_model = LatentDirichletAllocation(n_components=8, random_state=42, max_iter=30, learning_method='online')
doc_topic_matrix = lda_model.fit_transform(dtm)
df['dominant_topic'] = doc_topic_matrix.argmax(axis=1)

print("✓ LDA model trained successfully")

# ============================================================================
# TABLE 2: THEMATIC DISTRIBUTION AND PREVALENCE
# ============================================================================
print("\n[6/14] Generating Table 2: Thematic Distribution...")

topic_labels = {
    0: 'T1: HIV & Drugs',
    1: 'T2: Violence, Mental Health & Substance Use',
    2: 'T3: Income/Behavior',
    3: 'T4: Social Services',
    4: 'T5: Transactional Sex',
    5: 'T6: Policy and Rights-based Research',
    6: 'T7: Biomedical PrEP Prevention',
    7: 'T8: Epidemiology'
}

topic_counts = df['dominant_topic'].value_counts(normalize=True).sort_index() * 100

topic_table = pd.DataFrame({
    'Topic ID': [f'T{i+1}' for i in range(8)],
    'Thematic Label': [topic_labels[i].split(': ')[1] for i in range(8)],
    'Prevalence (%)': [f"{topic_counts[i]:.1f}" for i in range(8)]
})

topic_table.to_csv('tables/table2_thematic_distribution.csv', index=False)
print("✓ Table 2 saved to tables/table2_thematic_distribution.csv")

# ============================================================================
# FIGURE 3: GEOGRAPHIC DISTRIBUTION (PIE CHART)
# ============================================================================
print("\n[7/14] Generating Figure 3: Geographic Distribution...")

# Extract geographic regions from abstracts/titles (simplified approach)
geo_keywords = {
    'Southern Africa': ['south africa', 'zimbabwe', 'botswana', 'lesotho', 'swaziland', 'eswatini', 'namibia'],
    'East Africa': ['kenya', 'uganda', 'tanzania', 'rwanda', 'burundi', 'ethiopia'],
    'West Africa': ['nigeria', 'ghana', 'senegal', 'benin', 'ivory coast', 'mali'],
    'North Africa': ['egypt', 'morocco', 'tunisia', 'algeria'],
    'Central Africa': ['drc', 'congo', 'cameroon', 'chad'],
    'Multi-regional': []  # Will assign later
}

def classify_region(text):
    text = str(text).lower()
    for region, keywords in geo_keywords.items():
        if any(kw in text for kw in keywords):
            return region
    return 'Multi-regional'

df['region'] = df['text_combined'].apply(classify_region)
region_counts = df['region'].value_counts()

plt.figure(figsize=(8, 8))
colors = sns.color_palette('Set2', len(region_counts))
plt.pie(region_counts.values, labels=region_counts.index, autopct='%1.1f%%',
        startangle=90, colors=colors, textprops={'fontsize': 11})
plt.title('Geographic Distribution of CSW Research\nacross African Sub-regions', 
          fontweight='bold', fontsize=14, pad=20)
plt.tight_layout()
plt.savefig('figures/fig3_geographic_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 3 saved to figures/fig3_geographic_distribution.png")

# ============================================================================
# FIGURE 4: LDA TOPIC HEATMAP AND DISTRIBUTION
# ============================================================================
print("\n[8/14] Generating Figure 4: LDA Topic Heatmap...")

n_top_words = 10
top_terms_data = []
for i, topic in enumerate(lda_model.components_):
    top_indices = topic.argsort()[-n_top_words - 1:-1]
    for idx in top_indices:
        top_terms_data.append({
            'Topic': f'Topic {i+1}',
            'Term': feature_names[idx],
            'Weight': topic[idx]
        })

terms_df = pd.DataFrame(top_terms_data)
pivot_df = terms_df.pivot(index='Term', columns='Topic', values='Weight').fillna(0)

topic_counts_abs = df['dominant_topic'].value_counts().sort_index()
topic_labels_list = [f'Topic {i+1}' for i in range(len(topic_counts_abs))]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8), gridspec_kw={'width_ratios': [1.5, 1]})

# Heatmap
sns.heatmap(pivot_df, annot=True, cmap='YlGnBu', ax=ax1, cbar_kws={'label': 'Term Weight'}, fmt='.1f')
ax1.set_title('Top 10 Terms Heatmap by Topic', fontweight='bold', fontsize=14)
ax1.set_ylabel('Keywords')

# Distribution bar chart
sns.barplot(x=topic_labels_list, y=topic_counts_abs.values, palette='viridis', ax=ax2)
ax2.set_title('Document Distribution per Topic', fontweight='bold', fontsize=14)
ax2.set_ylabel('Number of Publications')
ax2.set_xlabel('LDA Topics')

total = topic_counts_abs.sum()
for i, v in enumerate(topic_counts_abs.values):
    ax2.text(i, v + 2, f'{(v/total*100):.1f}%', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('figures/fig4_lda_heatmap_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 4 saved to figures/fig4_lda_heatmap_distribution.png")

# ============================================================================
# SECTION 3: K-MEANS CLUSTERING AND T-SNE
# ============================================================================
print("\n[9/14] Performing K-Means clustering and t-SNE visualization...")

tfidf_vectorizer = TfidfVectorizer(max_df=0.9, min_df=5, max_features=2000, ngram_range=(1,2))
tfidf_matrix = tfidf_vectorizer.fit_transform(df['tokens_str'])

# Dimensionality reduction for K-Means
svd = TruncatedSVD(n_components=50, random_state=42)
tfidf_reduced = svd.fit_transform(tfidf_matrix)

# K-Means clustering
kmeans = KMeans(n_clusters=6, random_state=42, n_init=10)
df['kmeans_cluster'] = kmeans.fit_predict(tfidf_reduced)

# t-SNE for visualization
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
tsne_coords = tsne.fit_transform(tfidf_reduced)
df['tsne_x'] = tsne_coords[:, 0]
df['tsne_y'] = tsne_coords[:, 1]

# ============================================================================
# FIGURE 5: T-SNE PROJECTION WITH K-MEANS CLUSTERS
# ============================================================================
print("\n[10/14] Generating Figure 5: t-SNE Projection...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# By cluster
scatter1 = ax1.scatter(df['tsne_x'], df['tsne_y'], c=df['kmeans_cluster'], 
                      cmap='tab10', alpha=0.6, s=20)
ax1.set_title('t-SNE Projection by K-Means Cluster', fontweight='bold', fontsize=14)
ax1.set_xlabel('t-SNE Component 1')
ax1.set_ylabel('t-SNE Component 2')
plt.colorbar(scatter1, ax=ax1, label='Cluster')

# By year
scatter2 = ax2.scatter(df['tsne_x'], df['tsne_y'], c=df['Pub_Year'], 
                      cmap='viridis', alpha=0.6, s=20)
ax2.set_title('t-SNE Projection by Publication Year', fontweight='bold', fontsize=14)
ax2.set_xlabel('t-SNE Component 1')
ax2.set_ylabel('t-SNE Component 2')
plt.colorbar(scatter2, ax=ax2, label='Year')

plt.tight_layout()
plt.savefig('figures/fig5_tsne_clusters.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 5 saved to figures/fig5_tsne_clusters.png")

# ============================================================================
# FIGURE 6: DYNAMIC TOPIC EVOLUTION OVER TIME
# ============================================================================
print("\n[11/14] Generating Figure 6: Dynamic Topic Evolution...")

period_bins = [1977, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2026]
period_labels = ['1977-84', '1985-89', '1990-94', '1995-99', '2000-04', 
                 '2005-09', '2010-14', '2015-19', '2020-25']
df['period'] = pd.cut(df['Pub_Year'], bins=period_bins, labels=period_labels, right=False)

topic_trends = df.groupby(['period', 'dominant_topic']).size().unstack(fill_value=0)
topic_trends_pct = topic_trends.div(topic_trends.sum(axis=1), axis=0) * 100

plt.figure(figsize=(14, 7))
plt.stackplot(range(len(period_labels)),
              [topic_trends_pct[i] for i in range(8)],
              labels=[f'Topic {i+1}' for i in range(8)],
              alpha=0.8, colors=plt.cm.tab10(range(8)))
plt.title('Dynamic Evolution of Research Topics Over Time (1977-2025)', fontsize=16, fontweight='bold')
plt.xlabel('Time Period', fontsize=12)
plt.ylabel('Percentage of Publications (%)', fontsize=12)
plt.xticks(range(len(period_labels)), period_labels, rotation=45, ha='right')
plt.legend(loc='upper left', bbox_to_anchor=(1, 1), title='LDA Topics')
plt.ylim(0, 100)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('figures/fig6_dynamic_topics.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 6 saved to figures/fig6_dynamic_topics.png")

# ============================================================================
# FIGURE 7: TOP 10 MOST FREQUENT BIGRAMS
# ============================================================================
print("\n[12/14] Generating Figure 7: Top Bigrams...")

bigram_vectorizer = CountVectorizer(ngram_range=(2, 2), max_features=500)
bigrams = bigram_vectorizer.fit_transform(df['tokens_str'])
bigram_freq = bigrams.sum(axis=0).A1
bigram_names = bigram_vectorizer.get_feature_names_out()
top_bigrams = sorted(zip(bigram_names, bigram_freq), key=lambda x: x[1], reverse=True)[:10]

bigram_df = pd.DataFrame(top_bigrams, columns=['Bigram', 'Frequency'])

plt.figure(figsize=(10, 5))
sns.barplot(data=bigram_df, y='Bigram', x='Frequency', palette='rocket')
plt.title('Top 10 Most Frequent Bigrams in Corpus', fontweight='bold', fontsize=14)
plt.xlabel('Frequency')
plt.tight_layout()
plt.savefig('figures/fig7_top_bigrams.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 7 saved to figures/fig7_top_bigrams.png")

# ============================================================================
# FIGURE 8: ERA-BASED WORD CLOUDS
# ============================================================================
print("\n[13/14] Generating Figure 8: Era-based Word Clouds...")

era_bins = [1977, 1995, 2010, 2026]
era_labels = ['1977-1994\nEarly Era', '1995-2009\nMiddle Era', '2010-2025\nRecent Era']
df['era'] = pd.cut(df['Pub_Year'], bins=era_bins, labels=era_labels, right=False)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, (era, ax) in enumerate(zip(era_labels, axes)):
    text = ' '.join(df[df['era'] == era]['tokens_str'].dropna())
    if text:
        wc = WordCloud(width=600, height=400, background_color='white', 
                      colormap='viridis', prefer_horizontal=0.7).generate(text)
        ax.imshow(wc, interpolation='bilinear')
    ax.set_title(era, fontsize=14, fontweight='bold')
    ax.axis('off')

plt.suptitle('Era-based Word Clouds: Lexical Evolution in CSW Research', 
            fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('figures/fig8_era_wordclouds.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 8 saved to figures/fig8_era_wordclouds.png")

# ============================================================================
# FIGURE 9: SENTIMENT ANALYSIS
# ============================================================================
print("\n[14/14] Generating Figure 9: Sentiment Analysis...")

df['polarity'] = df['text_combined'].apply(lambda x: TextBlob(str(x)[:5000]).sentiment.polarity)
df['subjectivity'] = df['text_combined'].apply(lambda x: TextBlob(str(x)[:5000]).sentiment.subjectivity)

def classify_sentiment(score):
    if score > 0.05:
        return 'Positive'
    elif score < -0.05:
        return 'Negative'
    else:
        return 'Neutral'

df['sentiment_label'] = df['polarity'].apply(classify_sentiment)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Polarity distribution
ax1.hist(df['polarity'], bins=50, color='steelblue', alpha=0.7, edgecolor='black')
ax1.axvline(df['polarity'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["polarity"].mean():.3f}')
ax1.set_title('Sentiment Polarity Distribution', fontweight='bold', fontsize=14)
ax1.set_xlabel('Polarity Score')
ax1.set_ylabel('Frequency')
ax1.legend()
ax1.grid(axis='y', alpha=0.3)

# Sentiment categories
sentiment_counts = df['sentiment_label'].value_counts()
colors_sentiment = {'Positive': '#66c2a5', 'Neutral': '#fc8d62', 'Negative': '#8da0cb'}
ax2.bar(sentiment_counts.index, sentiment_counts.values, 
        color=[colors_sentiment[x] for x in sentiment_counts.index], edgecolor='black')
ax2.set_title('Sentiment Classification', fontweight='bold', fontsize=14)
ax2.set_ylabel('Number of Publications')
for i, (label, val) in enumerate(sentiment_counts.items()):
    pct = (val / len(df)) * 100
    ax2.text(i, val + 5, f'{val}\n({pct:.1f}%)', ha='center', fontweight='bold')
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('figures/fig9_sentiment_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 9 saved to figures/fig9_sentiment_analysis.png")

# ============================================================================
# FIGURE 10: CO-AUTHORSHIP NETWORK (SIMPLIFIED)
# ============================================================================
print("\n[15/14] Generating Figure 10: Co-authorship Network...")

# Build co-authorship network
G = nx.Graph()
for authors_str in df['Authors'].dropna():
    authors = [a.strip() for a in re.split('[;,]', str(authors_str)) if a.strip()]
    for i in range(len(authors)):
        for j in range(i+1, len(authors)):
            if G.has_edge(authors[i], authors[j]):
                G[authors[i]][authors[j]]['weight'] += 1
            else:
                G.add_edge(authors[i], authors[j], weight=1)

# Get largest connected component
if len(G.nodes()) > 0:
    largest_cc = max(nx.connected_components(G), key=len)
    G_viz = G.subgraph(largest_cc).copy()
    
    # Filter to top authors
    degree_dict = dict(G_viz.degree())
    top_authors = sorted(degree_dict.items(), key=lambda x: x[1], reverse=True)[:50]
    G_viz = G_viz.subgraph([a[0] for a in top_authors])
    
    plt.figure(figsize=(14, 10))
    pos = nx.spring_layout(G_viz, k=0.5, iterations=50, seed=42)
    
    node_sizes = [degree_dict.get(node, 1) * 100 for node in G_viz.nodes()]
    node_colors = [degree_dict.get(node, 1) for node in G_viz.nodes()]
    
    nx.draw_networkx_nodes(G_viz, pos, node_size=node_sizes, node_color=node_colors,
                          cmap=plt.cm.plasma, alpha=0.7)
    nx.draw_networkx_edges(G_viz, pos, alpha=0.2, width=0.5)
    
    # Label top 10 authors
    top_10_labels = {a[0]: a[0] for a in top_authors[:10]}
    nx.draw_networkx_labels(G_viz, pos, labels=top_10_labels, font_size=9, font_weight='bold')
    
    plt.title('Co-authorship Network: Top 50 Collaborative Authors', 
             fontweight='bold', fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('figures/fig10_coauthorship_network.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Figure 10 saved to figures/fig10_coauthorship_network.png")
else:
    print("⚠ Skipping Figure 10: Insufficient author data")

# ============================================================================
# FIGURE 11: MULTINOMIAL NAIVE BAYES CLASSIFIER
# ============================================================================
print("\n[16/14] Generating Figure 11: MNB Classifier Confusion Matrix...")

# Prepare data for classification
X = tfidf_matrix
y = df['kmeans_cluster']

# 5-fold cross-validation
mnb = MultinomialNB(alpha=0.1)
cv_scores = cross_val_score(mnb, X, y, cv=5, scoring='accuracy')

# Fit final model for confusion matrix
mnb.fit(X, y)
y_pred = mnb.predict(X)

# Plot confusion matrix
cm = confusion_matrix(y, y_pred)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1, cbar_kws={'label': 'Count'})
ax1.set_title('Confusion Matrix: MNB Classifier', fontweight='bold', fontsize=14)
ax1.set_xlabel('Predicted Cluster')
ax1.set_ylabel('True Cluster')

# CV scores
ax2.bar(range(1, 6), cv_scores, color='steelblue', edgecolor='black')
ax2.axhline(cv_scores.mean(), color='red', linestyle='--', linewidth=2, 
           label=f'Mean: {cv_scores.mean():.4f}')
ax2.set_title('5-Fold Cross-Validation Accuracy', fontweight='bold', fontsize=14)
ax2.set_xlabel('Fold')
ax2.set_ylabel('Accuracy')
ax2.set_ylim(0, 1)
ax2.legend()
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('figures/fig11_mnb_classifier.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"✓ Figure 11 saved | Mean CV Accuracy: {cv_scores.mean():.4f}")

# ============================================================================
# FIGURE 12: TOP TF-IDF FEATURES PER CLUSTER
# ============================================================================
print("\n[17/14] Generating Figure 12: Top TF-IDF Features...")

feature_names_tfidf = tfidf_vectorizer.get_feature_names_out()
n_clusters = 6
n_features = 10

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for cluster_id in range(n_clusters):
    cluster_docs = df[df['kmeans_cluster'] == cluster_id].index
    cluster_tfidf = tfidf_matrix[cluster_docs].mean(axis=0).A1
    
    top_indices = cluster_tfidf.argsort()[-n_features:][::-1]
    top_features = [(feature_names_tfidf[i], cluster_tfidf[i]) for i in top_indices]
    
    features, scores = zip(*top_features)
    
    axes[cluster_id].barh(range(n_features), scores, color=plt.cm.viridis(cluster_id/n_clusters))
    axes[cluster_id].set_yticks(range(n_features))
    axes[cluster_id].set_yticklabels(features)
    axes[cluster_id].invert_yaxis()
    axes[cluster_id].set_title(f'Cluster {cluster_id+1} (n={len(cluster_docs)})', 
                               fontweight='bold', fontsize=12)
    axes[cluster_id].set_xlabel('Mean TF-IDF Score')
    axes[cluster_id].grid(axis='x', alpha=0.3)

plt.suptitle('Top TF-IDF Features Driving Classification per Cluster', 
            fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/fig12_tfidf_features.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Figure 12 saved to figures/fig12_tfidf_features.png")

# ============================================================================
# SUMMARY REPORT
# ============================================================================
print("\n" + "=" * 70)
print("ANALYSIS COMPLETE!")
print("=" * 70)
print(f"\n✓ Generated 2 Tables:")
print("  - tables/table1_dataset_summary.csv")
print("  - tables/table2_thematic_distribution.csv")
print(f"\n✓ Generated 12 Figures:")
for i in range(1, 13):
    print(f"  - figures/fig{i}_*.png")
print("\n" + "=" * 70)
print("All outputs saved successfully!")
print("=" * 70)
