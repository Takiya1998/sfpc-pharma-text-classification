
"""
Objectif : Avec le modèle BiLSTM + Attention: Détection des cas graves à partir des commentaires pharmaceutiques (Question1)
"""

import os, re, json, math, random, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import scipy.stats as st
import plotly.express as px

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report
)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# ================================================================
# 0. Configuration
# ================================================================
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================================================================
# 1. Lecture du dataset et nettoyage
# ================================================================
df = pd.read_csv("C:/Users/palom/OneDrive/Documents/data_defi3.csv", sep=";", encoding="utf-8", on_bad_lines="skip")
df["Libellé.Prescription"] = df["Libellé.Prescription"].fillna("").astype(str)
df["Avis.Pharmaceutique"] = df["Avis.Pharmaceutique"].fillna("").astype(str)
df["texte"] = df["Libellé.Prescription"] + " " + df["Avis.Pharmaceutique"]

def clean_text(txt):
    txt = txt.lower()
    txt = re.sub(r"[àáâãäå]", "a", txt)
    txt = re.sub(r"[èéêë]", "e", txt)
    txt = re.sub(r"[ìíîï]", "i", txt)
    txt = re.sub(r"[òóôõö]", "o", txt)
    txt = re.sub(r"[ùúûü]", "u", txt)
    txt = re.sub(r"ç", "c", txt)
    txt = re.sub(r"[^a-z0-9µ%/\. ]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt

df["texte_clean"] = df["texte"].apply(clean_text)

# Cible : Grave = 1 si PLT ∈ {4,5,6.3,6.4}
df["PLT"] = df["PLT"].astype(str).str.replace(",", ".").str.strip()
df["grave"] = df["PLT"].apply(lambda x: 1 if x in ["4", "5", "6.3", "6.4"] else 0)

# ================================================================
# 2. Lexique pharmaceutique
# ================================================================
if not os.path.exists("lexique_pharma_enrichi.csv"):
    print("Lexique absent — création d’un lexique minimal intégré.")
    lexique = pd.DataFrame({
        "Substance": ["heparine", "warfarine", "amoxicilline", "morphine", "paracetamol", "ibuprofene"],
        "Code_ATC": ["B01AB01", "B01AA03", "J01CA04", "N02AA01", "N02BE01", "M01AE01"],
        "Risque": [3,3,2,3,1,1],
        "Source": "offline"
    })
else:
    lexique = pd.read_csv("lexique_pharma_enrichi.csv")

def extraire_molecule(texte):
    texte = texte.lower()
    texte = re.sub(r"\b\d+(\.\d+)?(mg|ml|µg|mcg|g|ui|%)?\b", " ", texte)
    texte = re.sub(r"[^a-zàâçéèêëîïôûùüÿñæœ\s]", " ", texte)
    texte = re.sub(r"\s+", " ", texte)
    return texte.strip()

mol_dataset = pd.DataFrame({
    "Substance": df["Libellé.Prescription"].apply(extraire_molecule).unique(),
    "Source": "dataset_defi3",
    "Code_ATC": None,
    "Risque": 1
})

lex_full = pd.concat([lexique, mol_dataset], ignore_index=True).drop_duplicates(subset=["Substance"])
lex_terms = set(lex_full["Substance"].str.lower().tolist())
print(f"Lexique pharmaceutique complet : {len(lex_full)} entrées")

# ================================================================
# 3. Tokenisation + Marquage PHARMA + DOSE
# ================================================================
def word_tokenize(txt):
    toks = re.findall(r"[a-z0-9µ%\.]+", txt)
    toks_marked = []
    for t in toks:
        if any(t in s for s in lex_terms):
            toks_marked.append(t + "_PHARMA")
        elif re.match(r"^\d+(\.\d+)?(mg|g|ml|µg|mcg|ui|%)$", t):
            toks_marked.append(t + "_DOSE")
        else:
            toks_marked.append(t)
    return toks_marked

df["tokens"] = df["texte_clean"].apply(word_tokenize)

print("\nExemple de tokenisation enrichie :")
print(df["tokens"].iloc[0][:20])

# ================================================================
# 4. Vocabulaire et encodage
# ================================================================
counter = Counter()
for toks in df["tokens"]:
    counter.update(toks)

stoi = {"<pad>":0, "<unk>":1}
for tok, freq in counter.most_common():
    if freq >= 2 and tok not in stoi:
        stoi[tok] = len(stoi)
itos = {i:s for s,i in stoi.items()}

MAX_LEN = int(np.percentile([len(x) for x in df["tokens"]], 95))

def encode_tokens(tokens):
    ids = [stoi.get(t,1) for t in tokens[:MAX_LEN]]
    if len(ids) < MAX_LEN:
        ids += [0]*(MAX_LEN-len(ids))
    return np.array(ids, dtype=np.int64)

X = np.stack(df["tokens"].apply(encode_tokens))
y = df["grave"].values

# ================================================================
# 1.b Statistiques descriptives : cas graves vs non graves
# ================================================================
n_total = len(df)
n_grave = df["grave"].sum()
n_non_grave = n_total - n_grave
pct_grave = (n_grave / n_total) * 100
pct_non_grave = (n_non_grave / n_total) * 100

print("=== Statistiques sur la variable cible ===")
print(f"Total des commentaires : {n_total}")
print(f"Cas graves       : {n_grave} ({pct_grave:.2f}%)")
print(f"Cas non graves   : {n_non_grave} ({pct_non_grave:.2f}%)\n")


# ================================================================
# 5. Dataset / DataLoader
# ================================================================
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

class PharmaDataset(Dataset):
    def __init__(self, X, y): self.X, self.y = X, y
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        return torch.tensor(self.X[i]), torch.tensor(self.y[i])

train_loader = DataLoader(PharmaDataset(X_train, y_train), batch_size=64, shuffle=True)
val_loader = DataLoader(PharmaDataset(X_val, y_val), batch_size=64)

# ================================================================
# 6. Modèle BiLSTM + Attention
# ================================================================
class BiLSTMAttn(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, hidden=128, dropout=0.5):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(hidden*2, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden*2, 2)
    def forward(self, x):
        x = self.emb(x)
        h, _ = self.lstm(x)
        w = self.attn(h).squeeze(-1)
        a = torch.softmax(w, dim=1).unsqueeze(-1)
        z = (h*a).sum(dim=1)
        z = self.dropout(z)
        return self.fc(z)

model = BiLSTMAttn(len(stoi)).to(device)

# ================================================================
# 7. Entraînement avec Early Stopping
# ================================================================
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
criterion = nn.CrossEntropyLoss()
best_f1, patience, wait = 0, 3, 0

train_losses, val_losses = [], []

for epoch in range(20):
    model.train()
    total_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    train_losses.append(total_loss / len(train_loader))

    model.eval()
    preds, probs, val_loss = [], [], 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            val_loss += loss.item()
            prob = torch.softmax(logits, dim=1)[:,1]
            preds.append(prob.cpu().numpy())
    val_losses.append(val_loss / len(val_loader))

    y_prob = np.concatenate(preds)
    y_pred = (y_prob > 0.5).astype(int)
    f1 = f1_score(y_val, y_pred)
    print(f"[Epoch {epoch+1}] Loss={train_losses[-1]:.4f} | Val_Loss={val_losses[-1]:.4f} | F1={f1:.3f}")

    if f1 > best_f1:
        best_f1, wait = f1, 0
        torch.save(model.state_dict(), "best_bilstm.pt")
    else:
        wait += 1
        if wait >= patience:
            print("Early stopping déclenché.")
            break

# ================================================================
# 8. Évaluation finale
# ================================================================
model.load_state_dict(torch.load("best_bilstm.pt"))
model.eval()

probs, preds = [], []
with torch.no_grad():
    for xb, yb in val_loader:
        xb = xb.to(device)
        p = torch.softmax(model(xb), dim=1)[:,1]
        probs.append(p.cpu().numpy())
probs = np.concatenate(probs)
preds = (probs > 0.5).astype(int)

f1 = f1_score(y_val, preds)
prec = precision_score(y_val, preds)
rec = recall_score(y_val, preds)
acc = accuracy_score(y_val, preds)
print(f"\nRésultats : F1={f1:.3f} | Precision={prec:.3f} | Recall={rec:.3f} | Acc={acc:.3f}")
print("\nRapport détaillé :\n")
print(classification_report(y_val, preds, target_names=["Non grave","Grave"]))

# ================================================================
# 9. Visualisations principales
# ================================================================
plt.figure(figsize=(6,4))
plt.plot(train_losses, label="Train")
plt.plot(val_losses, label="Validation")
plt.title("Courbes de loss — BiLSTM + Attention + DOSE")
plt.legend(); plt.tight_layout(); plt.show()

cm = confusion_matrix(y_val, preds)
ConfusionMatrixDisplay(cm, display_labels=["Non grave","Grave"]).plot(cmap="Blues")
plt.title("Matrice de confusion – Validation"); plt.tight_layout(); plt.show()

embeds = model.emb(torch.tensor(X_val[:1000])).detach().cpu().numpy().mean(axis=1)
pca = PCA(n_components=2).fit_transform(embeds)
tsne = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(embeds)

fig, axs = plt.subplots(1,2,figsize=(12,5))
axs[0].scatter(pca[:,0], pca[:,1], c=y_val[:1000], cmap="coolwarm", s=10)
axs[0].set_title("Projection PCA (1000 échantillons)")
axs[1].scatter(tsne[:,0], tsne[:,1], c=y_val[:1000], cmap="coolwarm", s=10)
axs[1].set_title("Projection t-SNE (1000 échantillons)")
plt.tight_layout(); plt.show()

# ================================================================
# 10. Volcano plot interactif : molécules & dosages discriminants
# ================================================================
print("\nAnalyse différentielle des tokens (_PHARMA / _DOSE)...")

rows = []
n1, n0 = df["grave"].sum(), len(df) - df["grave"].sum()
for tok in counter.keys():
    g1 = df.loc[df["grave"]==1, "tokens"].apply(lambda toks: tok in toks).sum()
    g0 = df.loc[df["grave"]==0, "tokens"].apply(lambda toks: tok in toks).sum()
    table = np.array([[g1 + 1, n1 - g1 + 1],
                      [g0 + 1, n0 - g0 + 1]])
    _, p = st.fisher_exact(table, alternative='two-sided')
    odds = (g1 / (n1 - g1 + 1e-9)) / (g0 / (n0 - g0 + 1e-9))
    rows.append({
        "token": tok,
        "odds": odds,
        "log2OR": np.log2(odds + 1e-9),
        "pval": p,
        "neglog10p": -np.log10(p + 1e-9),
        "type": "_PHARMA" if "_PHARMA" in tok else "_DOSE" if "_DOSE" in tok else "autre"
    })

volcano_df = pd.DataFrame(rows)
volcano_df = volcano_df.replace([np.inf, -np.inf], np.nan).dropna(subset=["log2OR"])
volcano_df = volcano_df.sort_values("neglog10p", ascending=False)

fig = px.scatter(
    volcano_df, x="log2OR", y="neglog10p", color="type",
    hover_data=["token", "odds", "pval"],
    title="Volcano plot — Tokens discriminants (PHARMA & DOSE)",
    color_discrete_map={"_PHARMA": "blue", "_DOSE": "red", "autre": "gray"}
)
fig.add_hline(y=1.3, line_dash="dot", line_color="black")
fig.add_vline(x=0, line_dash="dot", line_color="black")
fig.update_traces(marker=dict(size=8, opacity=0.7))
fig.update_layout(width=900, height=600)
fig.show()

top_volcano = volcano_df.query("neglog10p>1.3").sort_values("log2OR", ascending=False)
top_volcano.to_csv("top_tokens_volcano.csv", index=False, encoding="utf-8")
print(f"Volcano plot généré — {len(top_volcano)} tokens significatifs sauvegardés dans top_tokens_volcano.csv")

# ================================================================
# 11. Extraction des 10 tokens les plus discriminants
# ================================================================
top10 = top_volcano.query("type != 'autre'").head(10)
print("\nTop 10 tokens discriminants (_PHARMA / _DOSE) :\n")
print(top10[["token", "type", "log2OR", "pval"]].to_string(index=False))
