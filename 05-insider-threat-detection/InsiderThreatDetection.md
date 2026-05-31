---
jupyter:
  colab:
  kernelspec:
    display_name: Python 3
    name: python3
  language_info:
    name: python
  nbformat: 4
  nbformat_minor: 0
---

::: {.cell .markdown id="NPTQSyOrjert"}
DATA ANALYSIS AND VISUALISATION - Utilizing Machine Learning to Detect Insider Threats
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="z3joZJhdE7BW" outputId="691b11e0-0af6-4585-8f7a-f6d803bfa466"}
``` python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import re
from scipy.stats import entropy as scipy_entropy, mannwhitneyu
from collections import Counter

from sklearn.svm import LinearSVC
from sklearn.linear_model import SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, auc, ConfusionMatrixDisplay)
import scipy.sparse as sp

warnings.filterwarnings('ignore')
np.random.seed(42)
sns.set_theme(style='whitegrid', palette='muted', font_scale=1.05)
PALETTE = {'Normal': '#43A047', 'Suspicious': '#E53935'}
COLORS6 = ['#1565C0','#C62828','#2E7D32','#AD1457','#E65100','#4527A0']
print("✅ Libraries ready.")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="utWvaMxfFwAN" outputId="df7ddde3-e19c-4d44-c519-9e37db5b4080"}
``` python
# ── Mount Google Drive ────────────────────────────────────────
from google.colab import drive
drive.mount('/content/drive')

# ── Set paths (update the folder path to match yours) ─────────
# Example: if your files are in My Drive > cert_dataset folder:
DRIVE_FOLDER = '/content/drive/MyDrive/cert_dataset'

EMAIL_PATH = f'{DRIVE_FOLDER}/email.csv'
PSYCH_PATH = f'{DRIVE_FOLDER}/psychometric.csv'

# ── Read email.csv with only needed columns ───────────────────
# This alone saves significant RAM and parse time.
# Adjust this list if your column names differ slightly.
NEEDED_COLS = ['id', 'date', 'user', 'pc', 'to', 'cc', 'bcc',
               'from', 'size', 'attachments', 'content']

print("Loading email.csv ...")
df_raw = pd.read_csv(EMAIL_PATH, low_memory=False)
df_raw.columns = [c.lower().strip() for c in df_raw.columns]

# Keep only columns that exist
keep = [c for c in NEEDED_COLS if c in df_raw.columns]
df_raw = df_raw[keep]

print(f" email.csv        : {df_raw.shape[0]:,} rows × {df_raw.shape[1]} cols")
print(f"   Columns kept     : {list(df_raw.columns)}")

df_psych = pd.read_csv(PSYCH_PATH)
df_psych.columns = [c.lower().strip() for c in df_psych.columns]
print(f"Done: psychometric.csv : {df_psych.shape}")
print(f"   Columns          : {list(df_psych.columns)}")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="nD_EFCFVF3Wp" outputId="0eac91f5-470b-43ad-bdbc-e7305565f7dd"}
``` python
INTERNAL_DOMAIN = 'dtaa.com'

# ── Datetime parsing ──────────────────────────────────────────
date_col = next((c for c in df_raw.columns if 'date' in c or 'time' in c), None)
print(f"Parsing datetime from column: '{date_col}' ...")
df_raw['datetime']      = pd.to_datetime(df_raw[date_col], errors='coerce',
                                          infer_datetime_format=True)
df_raw['hour']          = df_raw['datetime'].dt.hour
df_raw['dayofweek']     = df_raw['datetime'].dt.dayofweek
df_raw['is_weekend']    = (df_raw['dayofweek'] >= 5).astype(np.int8)
df_raw['is_after_hours']= ((df_raw['hour'] < 8) | (df_raw['hour'] > 18)).astype(np.int8)
df_raw['date_only']     = df_raw['datetime'].dt.date

# ── Fill text columns (vectorized) ───────────────────────────
for col in ['to', 'cc', 'bcc', 'attachments', 'content']:
    if col in df_raw.columns:
        df_raw[col] = df_raw[col].fillna('').astype(str)
    else:
        df_raw[col] = ''

# ── Size ──────────────────────────────────────────────────────
if 'size' in df_raw.columns:
    df_raw['size'] = pd.to_numeric(df_raw['size'], errors='coerce').fillna(0)
else:
    df_raw['size'] = 0.0

df_raw['size_log'] = np.log1p(df_raw['size'])

# ── Activity flags (vectorized str ops, no apply) ─────────────
user_col = next((c for c in df_raw.columns if c == 'user'), 'user')

if 'activity' in df_raw.columns:
    df_raw['is_send'] = (df_raw['activity'].str.lower() == 'send').astype(np.int8)
else:
    # In CERT r4.2, emails where 'from' matches the user are sends
    if 'from' in df_raw.columns:
        df_raw['is_send'] = df_raw['from'].str.contains(
            INTERNAL_DOMAIN, na=False).astype(np.int8)
    else:
        df_raw['is_send'] = np.int8(0)

df_raw['is_external_recv'] = (~df_raw['to'].str.contains(
    INTERNAL_DOMAIN, na=False, regex=False)).astype(np.int8)

df_raw['bcc_used']       = (df_raw['bcc'].str.strip()
                             .isin(['', 'nan', 'none', 'NaN'])
                             .map({True: 0, False: 1}).astype(np.int8))

df_raw['has_attachment'] = (df_raw['attachments'].str.strip() != '').astype(np.int8)

# ── Attachment risk (vectorized) ─────────────────────────────
att_ext = df_raw['attachments'].str.lower().str.rsplit('.', n=1).str[-1].str.strip()
HIGH_RISK_EXT = {'zip','sql','db','tar','csv','exe','bat','py','sh','rar','7z'}
MED_RISK_EXT  = {'xlsx','txt','docx','pdf','pptx'}
df_raw['attachment_risk'] = np.where(att_ext.isin(HIGH_RISK_EXT), 2,
                             np.where(att_ext.isin(MED_RISK_EXT),  1, 0)
                            ).astype(np.int8)

# ── Content features (vectorized str.contains) ───────────────
SUSPICIOUS_KW = [
    'confidential','password','credential','private','secret',
    'export','leak','dump','backup','vulnerability','exploit',
    'salary','resignation','competitor','personal','delete',
    'bypass','unauthorized','merger','acquisition','proprietary',
    'classified','sensitive','restricted','terminate','fired'
]
kw_pattern = '|'.join(SUSPICIOUS_KW)

content_col = df_raw['content'].str.lower()
df_raw['keyword_count']  = content_col.str.count(kw_pattern).astype(np.int16)
df_raw['has_url']        = content_col.str.contains(
    r'https?://', na=False, regex=True).astype(np.int8)
df_raw['has_ext_url']    = content_col.str.contains(
    r'https?://(?!intranet|dtaa)', na=False, regex=True).astype(np.int8)
df_raw['content_length'] = df_raw['content'].str.len().astype(np.int32)

print("Preprocessing done.")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="HFAeoeEnGBPl" outputId="860a3797-9921-4e9a-f0cc-555031e8ccc1"}
``` python
# Safety: re-confirm user_col is defined (in case cells run out of order)
user_col = next((c for c in df_raw.columns if c == 'user'), 'user')

existing_label_col = next(
    (c for c in df_raw.columns if c in ['label','insider','malicious','threat']), None)

if existing_label_col:
    df_raw['Label'] = df_raw[existing_label_col].astype(np.int8)
    print(f"Using existing label column: '{existing_label_col}'")
else:
    print("No label column found — deriving proxy labels from user risk scores ...")
    user_risk = df_raw.groupby(user_col, sort=False).agg(
        ah_ratio  = ('is_after_hours',   'mean'),
        ext_ratio = ('is_external_recv', 'mean'),
    ).reset_index()
    user_risk['risk_score'] = user_risk['ah_ratio'] * 2 + user_risk['ext_ratio'] * 3
    threshold        = user_risk['risk_score'].quantile(0.97)
    suspicious_users = set(user_risk.loc[user_risk['risk_score'] >= threshold, user_col])
    df_raw['Label']  = df_raw[user_col].isin(suspicious_users).astype(np.int8)
    print(f"   Suspicious users: {len(suspicious_users)}")

# Safety fallback
if 'Label' not in df_raw.columns or df_raw['Label'].sum() == 0:
    print("Warning: Label creation failed or all zeros — check that Cell 2 ran first.")
    df_raw['Label'] = np.int8(0)

print(f"\nLabel distribution:")
print(f"  Normal     (0): {(df_raw['Label']==0).sum():,}")
print(f"  Suspicious (1): {(df_raw['Label']==1).sum():,}")
print(f"  Threat ratio  : {df_raw['Label'].mean()*100:.2f}%")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="37JdojjoGNOD" outputId="7883caba-de7c-42c7-c4cd-5b07c76b57c2"}
``` python
user_col_psych = next((c for c in df_psych.columns if 'user' in c), None)
OCEAN_MAP = {}
for trait, candidates in {
    'O': ['o','openness'],
    'C': ['c','conscientiousness'],
    'E': ['e','extraversion','extroversion'],
    'A': ['a','agreeableness'],
    'N': ['n','neuroticism'],
}.items():
    for cand in candidates:
        if cand in df_psych.columns:
            OCEAN_MAP[trait] = cand
            break

print(f"OCEAN columns detected: {OCEAN_MAP}")
OCEAN_COLS = list(OCEAN_MAP.values())

df_raw = df_raw.merge(
    df_psych[[user_col_psych] + OCEAN_COLS].rename(columns={user_col_psych: user_col}),
    on=user_col, how='left'
)
for c in OCEAN_COLS:
    df_raw[c] = df_raw[c].fillna(df_raw[c].median()).astype(np.float32)

if 'c' in OCEAN_MAP.values() and 'n' in OCEAN_MAP.values():
    c_col, n_col = OCEAN_MAP['C'], OCEAN_MAP['N']
    df_raw['psych_risk'] = ((df_raw[n_col] - df_raw[c_col])
                            / (df_raw[n_col] + df_raw[c_col] + 1e-6)).astype(np.float32)
    OCEAN_COLS_EXTRA = OCEAN_COLS + ['psych_risk']
else:
    OCEAN_COLS_EXTRA = OCEAN_COLS

print(f"✅ Psychometric merge done.")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="oCKzz160GS8F" outputId="6023d45a-d6d1-41c4-a144-aac14844e48f"}
``` python
SAMPLE_FRAC = 0.10   # ← increase to 0.30 if you want more data and have time

# Ensure Label exists before splitting
if 'Label' not in df_raw.columns:
    raise ValueError("Label column not found — make sure Cell 3 ran successfully before this cell.")

_, df_sample = train_test_split(
    df_raw, test_size=SAMPLE_FRAC, stratify=df_raw['Label'], random_state=42)

print(f"✅ Sample size : {len(df_sample):,} rows  ({SAMPLE_FRAC*100:.0f}% of full data)")
print(f"   Label dist  : Normal={( df_sample['Label']==0).sum():,}  "
      f"Suspicious={(df_sample['Label']==1).sum():,}")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="oCGpIRBEGYqP" outputId="5c4d0542-9973-4851-b427-8403a72cc3da"}
``` python
print("Building user profiles on full data ...")

user_stats = df_raw.groupby(user_col, sort=False).agg(
    total_emails      =(user_col,           'count'),
    total_sent        =('is_send',          'sum'),
    after_hours_count =('is_after_hours',   'sum'),
    weekend_count     =('is_weekend',       'sum'),
    avg_size          =('size',             'mean'),
    max_size          =('size',             'max'),
    keyword_hits_total=('keyword_count',    'sum'),
    ext_recv_count    =('is_external_recv', 'sum'),
    unique_recipients =('to',               'nunique'),
    bcc_count         =('bcc_used',         'sum'),
    attach_count      =('has_attachment',   'sum'),
    label             =('Label',            'max'),
).reset_index()

user_stats['after_hours_ratio'] = user_stats['after_hours_count'] / user_stats['total_emails'].clip(1)
user_stats['weekend_ratio']     = user_stats['weekend_count']     / user_stats['total_emails'].clip(1)
user_stats['send_ratio']        = user_stats['total_sent']        / user_stats['total_emails'].clip(1)
user_stats['ext_ratio']         = user_stats['ext_recv_count']    / user_stats['total_emails'].clip(1)
user_stats['bcc_ratio']         = user_stats['bcc_count']         / user_stats['total_emails'].clip(1)
user_stats['attach_ratio']      = user_stats['attach_count']      / user_stats['total_emails'].clip(1)

# Recipient entropy (on full data, vectorized via groupby + value_counts)
def fast_entropy(series):
    vc = series.value_counts(normalize=True)
    return scipy_entropy(vc.values + 1e-10)

user_entropy = (df_raw.groupby(user_col)['to']
                .apply(fast_entropy)
                .reset_index(name='recipient_entropy'))
user_stats = user_stats.merge(user_entropy, on=user_col, how='left')
user_stats['recipient_entropy'] = user_stats['recipient_entropy'].fillna(0).astype(np.float32)

# Daily z-score (on full data)
daily_counts = (df_raw.groupby([user_col, 'date_only'], sort=False)
                .size().reset_index(name='daily_count'))
udaily = daily_counts.groupby(user_col, sort=False).agg(
    mean_daily=('daily_count','mean'),
    std_daily =('daily_count','std'),
).reset_index()
udaily['std_daily'] = udaily['std_daily'].fillna(1).clip(lower=0.001)
daily_counts = daily_counts.merge(udaily, on=user_col, how='left')
daily_counts['daily_zscore'] = ((daily_counts['daily_count'] - daily_counts['mean_daily'])
                                 / daily_counts['std_daily'])

# User-level mean daily zscore (merge onto user_stats)
user_zscore = daily_counts.groupby(user_col)['daily_zscore'].mean().reset_index(
    name='mean_daily_zscore')
user_stats = user_stats.merge(user_zscore, on=user_col, how='left')
user_stats['mean_daily_zscore'] = user_stats['mean_daily_zscore'].fillna(0).astype(np.float32)

print(f"User profiles built: {user_stats.shape}")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":1000}" id="WRtzc5isGezq" outputId="e308a701-bacc-40e7-f29f-8822070cef28"}
``` python
fig = plt.figure(figsize=(18, 11))
fig.suptitle("EDA Part A — Class Balance & Temporal Patterns",
             fontsize=15, fontweight='bold', y=1.01)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# Class balance
ax0 = fig.add_subplot(gs[0, 0])
counts = df_raw['Label'].value_counts()
ax0.pie(counts, labels=['Normal','Suspicious'], autopct='%1.2f%%',
        colors=['#43A047','#E53935'], explode=(0,0.08), startangle=90)
ax0.set_title("Class Distribution", fontweight='bold')

# Email size distribution
ax1 = fig.add_subplot(gs[0, 1])
for lbl, color, name in [(0,'#43A047','Normal'),(1,'#E53935','Suspicious')]:
    sub = df_raw[df_raw['Label']==lbl]['size_log']
    ax1.hist(sub, bins=50, alpha=0.6, color=color, label=name, density=True)
ax1.set_title("Email Size Distribution (log)", fontweight='bold')
ax1.set_xlabel("log(size + 1)")
ax1.legend()

# Hourly heatmap
ax2 = fig.add_subplot(gs[0, 2])
hourly = df_raw.groupby(['hour','Label']).size().unstack(fill_value=0)
hourly.columns = ['Normal','Suspicious']
hourly_pct = hourly.div(hourly.sum(axis=0), axis=1) * 100
sns.heatmap(hourly_pct.T, ax=ax2, cmap='YlOrRd', fmt='.1f',
            annot=True, linewidths=0.3, cbar_kws={'label':'% of class'})
ax2.set_title("Activity by Hour (%)", fontweight='bold')
ax2.set_xlabel("Hour of Day")

# Day of week
ax3 = fig.add_subplot(gs[1, 0])
dow_labels = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
dow_data = df_raw.groupby(['dayofweek','Label']).size().unstack(fill_value=0)
dow_data.index = [dow_labels[i] for i in dow_data.index]
dow_data.rename(columns={0:'Normal',1:'Suspicious'}, inplace=True)
dow_data.plot(kind='bar', ax=ax3, color=['#43A047','#E53935'],
              edgecolor='white', alpha=0.85)
ax3.set_title("Emails by Day of Week", fontweight='bold')
ax3.set_xticklabels(dow_data.index, rotation=0)
ax3.legend()

# After-hours & weekend %
ax4 = fig.add_subplot(gs[1, 1])
timing = df_raw.groupby('Label').agg(
    AH=('is_after_hours','mean'), WE=('is_weekend','mean')).reset_index()
timing.index = timing['Label'].map({0:'Normal',1:'Suspicious'})
timing[['AH','WE']].rename(columns={'AH':'After-Hours %','WE':'Weekend %'}).mul(100).plot(
    kind='bar', ax=ax4, color=['#1976D2','#FF8F00'], edgecolor='white', alpha=0.85)
ax4.set_title("After-Hours & Weekend Activity (%)", fontweight='bold')
ax4.set_xticklabels(['Normal','Suspicious'], rotation=0)
ax4.legend(fontsize=9)

# Keyword count
ax5 = fig.add_subplot(gs[1, 2])
for lbl, color, name in [(0,'#43A047','Normal'),(1,'#E53935','Suspicious')]:
    sub = df_raw[df_raw['Label']==lbl]['keyword_count'].clip(upper=10)
    ax5.hist(sub, bins=11, range=(-0.5,10.5), alpha=0.65,
             color=color, label=name, density=True)
ax5.set_title("Suspicious Keyword Count", fontweight='bold')
ax5.set_xlabel("Keyword hits per email")
ax5.legend()

plt.tight_layout()
plt.savefig("eda_A_temporal.png", dpi=150, bbox_inches='tight')
plt.show()
print("✅ EDA Part A saved.")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":1000}" id="RbzFTsVSGjo4" outputId="37035a6a-fa0d-4cbf-97c0-2a34690fc269"}
``` python
if OCEAN_COLS:
    # Get one row per user with label for psychometric analysis
    user_psych = df_raw.groupby(user_col, sort=False).agg(
        label=('Label','max'), **{c: (c,'first') for c in OCEAN_COLS_EXTRA}
    ).reset_index()

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("EDA Part B — Big-Five Personality Profiles by Threat Label",
                 fontsize=14, fontweight='bold')
    trait_full = {'o':'Openness','c':'Conscientiousness','e':'Extraversion',
                  'a':'Agreeableness','n':'Neuroticism','psych_risk':'Psych Risk'}

    for idx, (col, ax) in enumerate(zip(OCEAN_COLS_EXTRA, axes.flat)):
        label_name = trait_full.get(col, col)
        normal_v = user_psych[user_psych['label']==0][col].dropna()
        threat_v = user_psych[user_psych['label']==1][col].dropna()
        ax.hist(normal_v, bins=25, alpha=0.6, color='#43A047', label='Normal', density=True)
        ax.hist(threat_v, bins=25, alpha=0.6, color='#E53935', label='Suspicious', density=True)
        if len(threat_v) > 1:
            _, p = mannwhitneyu(normal_v, threat_v, alternative='two-sided')
            ax.set_title(f"{label_name}  (p={p:.3f}{'*' if p<0.05 else ''})",
                         fontweight='bold', fontsize=10)
        else:
            ax.set_title(label_name, fontweight='bold', fontsize=10)
        ax.legend(fontsize=8)

    for ax in axes.flat[len(OCEAN_COLS_EXTRA):]:
        ax.axis('off')

    plt.tight_layout()
    plt.savefig("eda_B_psychometric.png", dpi=150, bbox_inches='tight')
    plt.show()

    # Radar chart
    if len(OCEAN_COLS) == 5:
        ocean_means = user_psych.groupby('label')[OCEAN_COLS].mean()
        ocean_means.index = ['Normal','Suspicious']
        categories = [trait_full.get(c,c) for c in OCEAN_COLS]
        angles = [n/len(categories)*2*np.pi for n in range(len(categories))]
        angles += angles[:1]

        fig_r, ax_r = plt.subplots(figsize=(7,7), subplot_kw=dict(polar=True))
        fig_r.suptitle("OCEAN Radar — Normal vs Suspicious", fontsize=13, fontweight='bold')
        for lname, color in [('Normal','#43A047'),('Suspicious','#E53935')]:
            vals = ocean_means.loc[lname].values.tolist() + [ocean_means.loc[lname].values[0]]
            ax_r.plot(angles, vals, 'o-', lw=2, color=color, label=lname)
            ax_r.fill(angles, vals, alpha=0.12, color=color)
        ax_r.set_xticks(angles[:-1])
        ax_r.set_xticklabels(categories, fontsize=11)
        ax_r.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1))
        plt.tight_layout()
        plt.savefig("eda_B_radar.png", dpi=150, bbox_inches='tight')
        plt.show()

    print("✅ EDA Part B saved.")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":1000}" id="5dQ7pLT0Gn95" outputId="4cf9d2d1-47bd-4eb9-d519-1d615e1ba011"}
``` python
user_stats['Label_Name'] = user_stats['label'].map({0:'Normal',1:'Suspicious'})

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("EDA Part C — User-Level Behaviour (Normal vs Suspicious)",
             fontsize=14, fontweight='bold')

behaviour_cols = [
    ('after_hours_ratio', 'After-Hours Email Ratio'),
    ('ext_ratio',         'External Recipient Ratio'),
    ('unique_recipients', 'Unique Recipients'),
    ('bcc_ratio',         'BCC Usage Ratio'),
    ('avg_size',          'Average Email Size (bytes)'),
    ('recipient_entropy', 'Recipient Entropy'),
]
for ax, (col, title) in zip(axes.flat, behaviour_cols):
    sns.violinplot(data=user_stats, x='Label_Name', y=col, ax=ax,
                   palette=PALETTE, inner='box', cut=0)
    ax.set_title(title, fontweight='bold', fontsize=10)
    ax.set_xlabel("")

plt.tight_layout()
plt.savefig("eda_C_behaviour.png", dpi=150, bbox_inches='tight')
plt.show()

# Top users bar chart
fig2, ax2 = plt.subplots(figsize=(12, 5))
top_users = user_stats.nlargest(15, 'total_emails')
bar_colors = ['#E53935' if l==1 else '#1565C0' for l in top_users['label']]
ax2.bar(range(len(top_users)), top_users['total_emails'], color=bar_colors, alpha=0.85)
ax2.set_xticks(range(len(top_users)))
ax2.set_xticklabels(top_users[user_col], rotation=45, ha='right', fontsize=9)
ax2.set_title("Top 15 Users by Email Volume  (red = suspicious)", fontweight='bold')
ax2.set_ylabel("Total Emails")
plt.tight_layout()
plt.savefig("eda_C_top_users.png", dpi=150, bbox_inches='tight')
plt.show()
print("✅ EDA Part C saved.")
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="Ic0MWRYpGuX7" outputId="0970dc13-8584-4fbf-ad82-52a8e8ab586d"}
``` python
from sklearn.linear_model import SGDClassifier
MERGE_COLS = ['after_hours_ratio','weekend_ratio','avg_size','max_size',
              'ext_ratio','unique_recipients','bcc_ratio','attach_ratio',
              'recipient_entropy','mean_daily_zscore']

df_ml = df_sample.merge(
    user_stats[[user_col] + MERGE_COLS],
    on=user_col, how='left', suffixes=('','_usr'))

for c in MERGE_COLS:
    df_ml[c] = df_ml[c].fillna(0)

# Composite risk (vectorized)
df_ml['composite_risk'] = (
    df_ml['is_after_hours']      * 1.5 +
    df_ml['is_weekend']          * 1.0 +
    df_ml['is_external_recv']    * 2.0 +
    df_ml['attachment_risk']     * 1.5 +
    df_ml['keyword_count'].clip(0, 5) * 1.0 +
    df_ml['has_ext_url']         * 2.0 +
    df_ml['mean_daily_zscore'].clip(0, 5) * 0.5 +
    df_ml['after_hours_ratio']   * 2.0 +
    df_ml['ext_ratio']           * 2.0
)
if 'psych_risk' in df_ml.columns:
    df_ml['composite_risk'] += df_ml['psych_risk'].clip(0) * 1.5

# ── Paper feature columns ─────────────────────────────────────
PAPER_COLS = ['size_log','hour','is_after_hours','is_weekend','is_send',
              'is_external_recv','bcc_used','has_attachment','attachment_risk',
              'keyword_count','has_url','has_ext_url','content_length']
PAPER_COLS = [c for c in PAPER_COLS if c in df_ml.columns]

# ── Extended feature columns ──────────────────────────────────
EXT_COLS = (['after_hours_ratio','weekend_ratio','avg_size','max_size',
             'ext_ratio','unique_recipients','bcc_ratio','attach_ratio',
             'mean_daily_zscore','recipient_entropy','composite_risk']
            + OCEAN_COLS_EXTRA)
EXT_COLS = [c for c in EXT_COLS if c in df_ml.columns]

# ── TF-IDF (fast: 1000 features, no SVD) ─────────────────────
print("\nFitting TF-IDF ...")
tfidf = TfidfVectorizer(
    max_features=1000,
    ngram_range=(1, 1),      # unigrams only for speed
    stop_words='english',
    min_df=10,
    max_df=0.9,
    sublinear_tf=True,
    dtype=np.float32
)
X_tfidf_sparse = tfidf.fit_transform(df_ml['content'].fillna(''))
print(f"✅ TF-IDF sparse matrix: {X_tfidf_sparse.shape}")

# ── Assemble dense matrices ───────────────────────────────────
from scipy.sparse import hstack as sp_hstack, csr_matrix

X_paper_sp = csr_matrix(df_ml[PAPER_COLS].fillna(0).values.astype(np.float32))
X_ext_sp   = csr_matrix(df_ml[EXT_COLS].fillna(0).values.astype(np.float32))
y          = df_ml['Label'].values

# Paper = metadata only (dense, small)
X_paper = df_ml[PAPER_COLS].fillna(0).values.astype(np.float32)

# Extended = metadata + user_stats + tfidf (keep sparse for LinearSVC)
X_extended_sp = sp_hstack([X_paper_sp, X_ext_sp, X_tfidf_sparse])

print(f"✅ Paper features    : {X_paper.shape}")
print(f"✅ Extended features : {X_extended_sp.shape}  (sparse)")

# ── Train/test splits ─────────────────────────────────────────
X_p_tr, X_p_te, y_p_tr, y_p_te = train_test_split(
    X_paper,       y, test_size=0.2, random_state=42, stratify=y)
X_e_tr, X_e_te, y_e_tr, y_e_te = train_test_split(
    X_extended_sp, y, test_size=0.2, random_state=42, stratify=y)

# Scale dense paper features only
sc_p      = StandardScaler()
X_p_tr_sc = sc_p.fit_transform(X_p_tr)
X_p_te_sc = sc_p.transform(X_p_te)

# LinearSVC/RF/XGB work fine on unscaled sparse extended features
print(f"\nTrain / Test split:")
print(f"  Paper    — train: {X_p_tr.shape}  test: {X_p_te.shape}")
print(f"  Extended — train: {X_e_tr.shape}  test: {X_e_te.shape}")
```
:::

::: {.cell .code id="s39bS0CpGzEV"}
``` python
def evaluate(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    # predict_proba only available on calibrated / native proba models
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.decision_function(X_test)
        y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-9)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    print(f"\n{'='*52}")
    print(f"  {name}")
    print(f"{'='*52}")
    print(f"  Accuracy : {acc*100:.2f}%   Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}         F1       : {f1:.4f}")
    print(f"  AUC-ROC  : {roc_auc:.4f}")
    print(classification_report(y_test, y_pred,
          target_names=['Normal','Suspicious'], zero_division=0))
    return dict(name=name, acc=acc, prec=prec, rec=rec, f1=f1,
                auc=roc_auc, fpr=fpr, tpr=tpr, y_pred=y_pred, y_test=y_test)
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="VTxMgQ-yG6Oc" outputId="69aaefa3-6dde-49c2-9bb4-9e61acbce161"}
``` python
print("\n── Paper Models: LinearSVC + SGD ──")

# LinearSVC wrapped in CalibratedClassifierCV for predict_proba
lsvc_paper = CalibratedClassifierCV(
    LinearSVC(C=0.1, max_iter=2000, class_weight='balanced', random_state=42),
    cv=3, method='sigmoid')
lsvc_paper.fit(X_p_tr_sc, y_p_tr)

knn_paper = SGDClassifier(
    loss='modified_huber',   # gives predict_proba support
    class_weight='balanced',
    max_iter=100, random_state=42, n_jobs=-1)
knn_paper.fit(X_p_tr_sc, y_p_tr)

r_lsvc = evaluate("LinearSVC — Paper Features  [PAPER]", lsvc_paper, X_p_te_sc, y_p_te)
r_knn  = evaluate("SGD — Paper Features  [PAPER]",       knn_paper,  X_p_te_sc, y_p_te)

print("\n── Extended Models: LinearSVC + SGD + RF + XGBoost ──")

lsvc_ext = CalibratedClassifierCV(
    LinearSVC(C=0.1, max_iter=2000, class_weight='balanced', random_state=42),
    cv=3, method='sigmoid')
lsvc_ext.fit(X_e_tr, y_e_tr)

knn_ext = SGDClassifier(
    loss='modified_huber',
    class_weight='balanced',
    max_iter=100, random_state=42, n_jobs=-1)
knn_ext.fit(X_e_tr, y_e_tr)

# RF and XGBoost need dense arrays — convert sparse extended matrix
if sp.issparse(X_e_tr):
    X_e_tr_dense = X_e_tr.toarray()
    X_e_te_dense = X_e_te.toarray()
else:
    X_e_tr_dense = X_e_tr
    X_e_te_dense = X_e_te

rf = RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    min_samples_leaf=20,
    class_weight='balanced',
    random_state=42, n_jobs=-1)
rf.fit(X_e_tr_dense, y_e_tr)

pos_weight = int((y == 0).sum() / max((y == 1).sum(), 1))
xgb = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    tree_method='hist',
    scale_pos_weight=pos_weight,
    eval_metric='logloss',
    random_state=42, n_jobs=-1)
xgb.fit(X_e_tr_dense, y_e_tr)

r_lsvc_e = evaluate("LinearSVC (Extended)", lsvc_ext, X_e_te,       y_e_te)
r_knn_e  = evaluate("SGD (Extended)",       knn_ext,  X_e_te,       y_e_te)
r_rf     = evaluate("Random Forest (Extended)", rf,   X_e_te_dense, y_e_te)
r_xgb    = evaluate("XGBoost (Extended)",   xgb,      X_e_te_dense, y_e_te)

all_results = [r_lsvc, r_knn, r_lsvc_e, r_knn_e, r_rf, r_xgb]
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":1000}" id="qmrLxAaEHADb" outputId="32a49c07-bf85-4455-e43e-ff91c19297d2"}
``` python
fig, ax = plt.subplots(figsize=(15, 6))
metrics  = ['acc','prec','rec','f1','auc']
m_labels = ['Accuracy','Precision','Recall','F1 Score','AUC-ROC']
x        = np.arange(len(m_labels))
n        = len(all_results)
width    = 0.13

for i, (res, color) in enumerate(zip(all_results, COLORS6)):
    vals = [res[m] for m in metrics]
    ax.bar(x + (i - n/2 + 0.5)*width, vals, width,
           label=res['name'], color=color, alpha=0.85)
    for j, v in enumerate(vals):
        ax.text(x[j]+(i-n/2+0.5)*width, v+0.005,
                f'{v:.2f}', ha='center', va='bottom', fontsize=6)

ax.set_ylabel("Score", fontsize=12)
ax.set_title("All Models — Performance Comparison", fontsize=13, fontweight='bold')
ax.set_xticks(x);  ax.set_xticklabels(m_labels, fontsize=11)
ax.set_ylim(0, 1.18)
ax.legend(fontsize=7, ncol=2, loc='upper right')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150, bbox_inches='tight')
plt.show()

# ROC curves
fig, ax = plt.subplots(figsize=(9, 7))
for res, color in zip(all_results, COLORS6):
    ax.plot(res['fpr'], res['tpr'], lw=2, color=color,
            label=f"{res['name']} (AUC={res['auc']:.3f})")
ax.plot([0,1],[0,1],'k--', lw=1.5, label='Random')
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate",  fontsize=12)
ax.set_title("ROC Curves — All Models", fontsize=13, fontweight='bold')
ax.legend(fontsize=8, loc='lower right')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("roc_all_models.png", dpi=150, bbox_inches='tight')
plt.show()

# Confusion matrices
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight='bold')
for ax, res in zip(axes.flat, all_results):
    cm   = confusion_matrix(res['y_test'], res['y_pred'])
    disp = ConfusionMatrixDisplay(cm, display_labels=['Normal','Suspicious'])
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(res['name'], fontsize=9, fontweight='bold')
plt.tight_layout()
plt.savefig("confusion_all.png", dpi=150, bbox_inches='tight')
plt.show()
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":799}" id="6PkI9nmrHEjE" outputId="5529b363-08b6-4340-f6ff-4be849085677"}
``` python
all_feat_names = (PAPER_COLS + EXT_COLS
                  + [f'tfidf_{w}' for w in tfidf.get_feature_names_out()])

importances  = rf.feature_importances_
feat_imp_df  = (pd.DataFrame({
    'Feature'   : all_feat_names[:len(importances)],
    'Importance': importances})
    .sort_values('Importance', ascending=False).head(25))

fig, ax = plt.subplots(figsize=(10, 8))
imp_colors = ['#E53935' if not f.startswith('tfidf') else '#5C6BC0'
              for f in feat_imp_df['Feature']]
ax.barh(feat_imp_df['Feature'][::-1], feat_imp_df['Importance'][::-1],
        color=imp_colors[::-1], alpha=0.85)
ax.axvline(feat_imp_df['Importance'].mean(), color='grey',
           linestyle='--', lw=1.2, label='Mean')
ax.set_title("Top 25 Feature Importances — Random Forest",
             fontsize=13, fontweight='bold')
ax.set_xlabel("Importance Score")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches='tight')
plt.show()
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":663}" id="e3xzu5nTHHkT" outputId="70a12959-53ec-43e9-8088-29209ce6b2d1"}
``` python
print("\n 3-Fold Cross-Validation (F1 Score)  [3-fold for speed on large data]")
print("=" * 65)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

cv_models = [
    ("LinearSVC (Paper)",    lsvc_paper, X_p_tr_sc,       y_p_tr),
    ("KNN (Paper)",          knn_paper,  X_p_tr_sc,       y_p_tr),
    ("LinearSVC (Extended)", lsvc_ext,   X_e_tr,          y_e_tr),
    ("KNN (Extended)",       knn_ext,    X_e_tr,          y_e_tr),
    ("Random Forest",        rf,         X_e_tr,          y_e_tr),
    ("XGBoost",              xgb,        X_e_tr,          y_e_tr),
]

cv_rows = []
for name, model, Xtr_, ytr_ in cv_models:
    scores = cross_val_score(model, Xtr_, ytr_, cv=cv, scoring='f1', n_jobs=-1)
    print(f"  {name:<25}  F1: {scores.mean():.4f} ± {scores.std():.4f}")
    cv_rows.append({'Model': name, 'Mean F1': scores.mean(), 'Std': scores.std()})

cv_df = pd.DataFrame(cv_rows).set_index('Model')

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(cv_df.index, cv_df['Mean F1'], yerr=cv_df['Std'],
       capsize=5, color=COLORS6, alpha=0.85, error_kw={'elinewidth':1.5})
ax.set_ylabel("F1 Score (mean ± std)")
ax.set_title("3-Fold CV F1 Scores", fontsize=12, fontweight='bold')
ax.set_xticklabels(cv_df.index, rotation=20, ha='right')
ax.set_ylim(0, 1.1)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("cv_scores.png", dpi=150, bbox_inches='tight')
plt.show()
```
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="xXGNDDdoHJS-" outputId="c36f42ea-4979-4db0-983e-dea13bd5b45e"}
``` python
print("\n\n" + "="*70)
print("  FINAL RESULTS SUMMARY")
print("="*70)
summary_rows = [{'Model': r['name'], 'Accuracy': f"{r['acc']*100:.2f}%",
                 'Precision': f"{r['prec']:.4f}", 'Recall': f"{r['rec']:.4f}",
                 'F1': f"{r['f1']:.4f}", 'AUC-ROC': f"{r['auc']:.4f}"}
                for r in all_results]
print(pd.DataFrame(summary_rows).set_index('Model').to_string())

print("\n Outputs saved:")
for f in ["eda_A_temporal.png","eda_B_psychometric.png","eda_B_radar.png",
          "eda_C_behaviour.png","eda_C_top_users.png","model_comparison.png",
          "roc_all_models.png","confusion_all.png","feature_importance.png","cv_scores.png"]:
    print(f"  📊 {f}")
```
:::
