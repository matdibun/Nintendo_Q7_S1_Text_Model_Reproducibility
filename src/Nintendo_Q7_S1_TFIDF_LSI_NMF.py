"""Nintendo IC-PBL: supplementary text modeling on Q7 + S1 (112 strict applications).

Requirements: pip install pandas scikit-learn matplotlib
Run in the folder containing the Q7, S1, and application-audit CSV files:
    python Nintendo_Q7_S1_TFIDF_LSI_NMF.py

The claim-reviewed primary technology labels are INPUTS, not outputs of clustering.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD, NMF

HERE = Path(__file__).resolve().parent
q7 = pd.read_csv(HERE / "nintendo-q7-patent-data.csv")
s1 = pd.read_csv(HERE / "nintendo-s1-patent-data.csv")
audit = pd.read_csv(HERE / "Nintendo_Final_Application_Audit.csv")

# One US application is counted once, including across A1/B2 and Q7/S1 exports.
source = pd.concat([q7, s1], ignore_index=True)
source["app_id"] = source["Application Number"].astype(str).str.replace(",", "", regex=False).str.strip()
source = source.drop_duplicates("app_id").copy()
audit["app_id"] = audit["US application"].astype(str).str.replace(",", "", regex=False).str.strip()
strict = audit[audit["Strict-map eligibility"] == "YES"].copy()
data = source.merge(strict[["app_id", "Technology category"]], on="app_id", validate="one_to_one")

assert len(q7) == 248 and len(s1) == 63, "Unexpected export sizes"
assert source["app_id"].nunique() == 172, "Expected 172 unique applications"
assert len(data) == 112 and data["app_id"].is_unique, "Expected 112 unique strict applications"
assert data["Title"].notna().all() and data["Abstract"].notna().all(), "Missing title or abstract"

data["text"] = data["Title"] + " " + data["Abstract"]
vectorizer = TfidfVectorizer(stop_words="english", max_features=1000)
X = vectorizer.fit_transform(data["text"])
terms = vectorizer.get_feature_names_out()

# TF-IDF features and four K-means word-similarity groups.
km = KMeans(n_clusters=4, random_state=42, n_init=10)
data["TF-IDF cluster"] = km.fit_predict(X)

# LSI: 20 latent semantic dimensions followed by a second K-means model.
svd = TruncatedSVD(n_components=20, random_state=42)
X_lsi = svd.fit_transform(X)
lsi_km = KMeans(n_clusters=4, random_state=42, n_init=10)
data["LSI cluster"] = lsi_km.fit_predict(X_lsi)

# NMF: five nonnegative topics extracted from the SAME TF-IDF matrix.
nmf = NMF(n_components=5, init="nndsvda", random_state=42, max_iter=1000)
W = nmf.fit_transform(X)  # Patent-by-topic weights (112 x 5).
H = nmf.components_        # Topic-by-term weights (5 x number of TF-IDF features).
data["NMF topic"] = W.argmax(axis=1) + 1

labels = ["Haptic feedback", "Motion / inertial input", "Optical / position input",
          "Load / force input", "Motion + haptic (combined)"]
models = ["TF-IDF cluster", "LSI cluster", "NMF topic"]
for model in models:
    table = pd.crosstab(data[model], data["Technology category"]).reindex(columns=labels, fill_value=0)
    table.to_csv(HERE / f"{model.replace(' ', '_').replace('-', '')}_vs_claim_labels.csv")

# Topic names are interpretive descriptions, NOT verified claim-based labels.
summary = []
for i, topic_weights in enumerate(H):
    top_indices = topic_weights.argsort()[::-1][:8]
    keywords = ", ".join(terms[j] for j in top_indices)
    summary.append({"NMF topic": i + 1, "Patents": int((data["NMF topic"] == i+1).sum()),
                    "Top 8 weighted terms": keywords})
pd.DataFrame(summary).to_csv(HERE / "NMF_top_terms_and_sizes.csv", index=False)

data[["app_id", "Title", "Technology category", "TF-IDF cluster", "LSI cluster", "NMF topic"]].to_csv(
    HERE / "Q7_S1_112_text_model_memberships.csv", index=False
)

# Figure S1: the three exploratory models, compared against claim-reviewed categories.
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), gridspec_kw={"wspace": 0.26})
plot_titles = ["TF-IDF + K-means (k=4)", "LSI + K-means (k=4)", "NMF topics (k=5)"]
legend_handles = None
for axis, model, plot_title in zip(axes, models, plot_titles):
    counts = pd.crosstab(data[model], data["Technology category"]).reindex(columns=labels, fill_value=0)
    counts.index = [f"C{i}" for i in counts.index] if model != "NMF topic" else [f"T{i}" for i in counts.index]
    ax = counts.plot(kind="barh", stacked=True, width=0.70, ax=axis, legend=False)
    axis.invert_yaxis()
    axis.set_title(plot_title, fontsize=13, weight="bold", pad=6)
    axis.set_ylabel("")
    axis.set_xlabel("Applications", fontsize=10)
    axis.tick_params(axis="both", labelsize=10)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="x", alpha=0.13)
    axis.set_axisbelow(True)
    axis.set_xlim(0, 66)
    for bar, total in zip(axis.containers[0], counts.sum(axis=1)):
        axis.annotate(str(total), (float(total) + 1, bar.get_y() + 0.35),
                      ha="left", va="center", fontsize=10)
    if legend_handles is None:
        legend_handles = [c.patches[0] for c in axis.containers]
fig.legend(legend_handles, labels, loc="lower center", ncol=3, frameon=False,
           fontsize=9.2, bbox_to_anchor=(0.5, -0.003), handlelength=1.4, columnspacing=1.1)
fig.subplots_adjust(bottom=0.27, top=0.87, left=0.055, right=0.985)
fig.savefig(HERE / "Figure_S1_TFIDF_LSI_NMF_Q7_S1.png", dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)

print("Source rows:", len(q7), "+", len(s1), "=", len(q7)+len(s1))
print("Unique US applications:", source["app_id"].nunique())
print("Claim-reviewed strict set:", len(data))
print("TF-IDF matrix:", X.shape)
print("LSI explained variance (20 components):", round(svd.explained_variance_ratio_.sum(), 4))
print("NMF reconstruction error:", round(nmf.reconstruction_err_, 4))
for model in models:
    print(model, "sizes:", data[model].value_counts().sort_index().to_dict())
print("NMF topic words:")
for row in summary:
    print("  T", row["NMF topic"], "n=", row["Patents"], ": ", row["Top 8 weighted terms"], sep="")
