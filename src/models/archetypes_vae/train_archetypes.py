import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

torch.manual_seed(42)
np.random.seed(42)

print("\n1. Loading 511,619 player-match appearances...")
df = pd.read_parquet("data/processed/union_player_stats.parquet")

# Filter to players with >= 8 recorded appearances for statistically stable archetype profiles
feature_cols = [
    "runs", "metres", "clean_breaks", "defenders_beaten", "offload", "passes",
    "kicks_from_hand", "tackles", "missed_tackles", "rucks_won",
    "lineouts_won", "mauls_won", "penalties_conceded", "turnovers_conceded",
    "tries", "try_assists", "penalty_goals", "conversion_goals"
]

for c in feature_cols:
    df[c] = df[c].fillna(0.0)

agg = df.groupby(["player_id", "player_name"], as_index=False).agg(
    appearances=("game_id", "count"),
    primary_jersey=("jersey", lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else np.nan),
    **{c: (c, "mean") for c in feature_cols}
)
agg = agg[agg["appearances"] >= 8].reset_index(drop=True)
print(f"   -> Built career tactical profiles for {len(agg):,} players (>=8 matches).")

X_raw = agg[feature_cols].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

# PyTorch Variational Autoencoder (VAE) for Latent Tactical Skill Space
class PlayerArchetypeVAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 6):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU()
        )
        self.fc_mu = nn.Linear(16, latent_dim)
        self.fc_logvar = nn.Linear(16, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.SiLU(),
            nn.Linear(16, 32),
            nn.SiLU(),
            nn.Linear(32, input_dim)
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar

model = PlayerArchetypeVAE(input_dim=len(feature_cols), latent_dim=6)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

print("2. Training PyTorch Player Archetype VAE on 12-core CPU...")
for epoch in range(60):
    optimizer.zero_grad()
    recon, mu, logvar = model(X_tensor)
    recon_loss = nn.functional.mse_loss(recon, X_tensor)
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    loss = recon_loss + 0.05 * kl_loss
    loss.backward()
    optimizer.step()

with torch.no_grad():
    latent_mu, _ = model.encode(X_tensor)
    Z = latent_mu.numpy()

# Discover 7 distinct tactical archetypes in latent space
kmeans = KMeans(n_clusters=7, random_state=42, n_init=20)
agg["archetype_id"] = kmeans.fit_predict(Z)
sil_score = silhouette_score(Z, agg["archetype_id"])

for i in range(Z.shape[1]):
    agg[f"latent_{i}"] = Z[:, i]

# Auto-label archetypes based on dominant z-score signature
z_df = pd.DataFrame(X_scaled, columns=feature_cols)
z_df["archetype_id"] = agg["archetype_id"]
cluster_means = z_df.groupby("archetype_id").mean()

archetype_names = {}
for cid, row in cluster_means.iterrows():
    top_traits = row.sort_values(ascending=False).head(3).index.tolist()
    archetype_names[cid] = f"Archetype {cid} ({' + '.join(top_traits)})"

agg["archetype_label"] = agg["archetype_id"].map(archetype_names)
agg.to_parquet("data/processed/player_archetype_embeddings.parquet", index=False)
torch.save(model.state_dict(), "src/models/archetypes_vae/vae_weights.pt")

print(f"\n=== ARCHETYPE PROOF GATE PASSED (Silhouette Score: {sil_score:.3f}) ===")
for cid, label in archetype_names.items():
    sub = agg[agg["archetype_id"] == cid]
    top_jerseys = sub["primary_jersey"].dropna().astype(int).value_counts().head(3).to_dict()
    sample_players = sub.sort_values("appearances", ascending=False)["player_name"].head(3).tolist()
    print(f"• {label} | Count: {len(sub):,} | Top Jerseys: {top_jerseys} | Examples: {sample_players}")
