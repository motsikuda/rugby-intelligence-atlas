import faiss
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

LAW_CORPUS = [
    {"law": "Law 3.4 & 3.13 (Squad & Front Row)", "text": "A team may nominate up to 8 replacements (23 total). If a team cannot field 3 trained front-row players due to injury or cards, scrums become uncontested and the offending team may lose an additional player under Law 3.16."},
    {"law": "Law 8.1-8.3 (Scoring & Drop Goals)", "text": "A try is worth 5 points, conversion 2 points, penalty goal 3 points, and drop goal 3 points. A drop goal requires the ball to touch the ground immediately before being kicked in open play, even while playing under penalty advantage."},
    {"law": "Law 10.1 & 10.4 (Offside in Open Play & Kicks)", "text": "A player is offside if in front of a teammate who last played the ball. Players within 10 meters of an opponent waiting to catch a kick must immediately retreat and cannot advance until put onside by an onside teammate or kick receiver running 5 meters."},
    {"law": "Law 14.5 & 14.10 (Tackle & Release)", "text": "The tackler must immediately release the ball carrier and roll away before competing for the ball. The tackled player must immediately release or pass the ball. Defenders must enter from behind the hindmost point of the tackle."},
    {"law": "Law 15.5 & 15.12 (Ruck Gate & Off Feet)", "text": "All arriving players must join a ruck from behind the hindmost foot of their last teammate (through the gate). Players must remain on their feet; sealing off or collapsing a ruck incurs a penalty."},
    {"law": "Law 15.17 (Caterpillar Ruck & Use-It Law)", "text": "Once the ball is clearly won at a ruck and the referee calls 'use it', the scrum-half must play the ball within 5 seconds. Extending a caterpillar ruck by binding extra players behind the ball carrier is legal only if players stay bound on their feet."},
    {"law": "Law 16.4 & 16.7 (Driving Maul & Collapse)", "text": "A maul consists of the ball carrier and at least one player from each team bound together on their feet. Intentionally collapsing a maul or pulling defenders out of a maul is a penalty. If a maul stops moving forward twice, the ball must be played."},
    {"law": "Law 18.8 (50:22 Kick Rule)", "text": "If the team in possession kicks the ball from inside their own half indirectly into touch inside the opponent's 22-meter line (bouncing in the field of play first), they win the resulting lineout throw—provided the ball was not passed or carried back into their own half by the kicking team."},
    {"law": "Law 19.10 & 19.15 (Scrum Feed & Wheeling)", "text": "The scrum-half must throw the ball straight into the tunnel but may align their shoulder with the middle line. Intentionally wheeling a scrum past 90 degrees or hinging/collapsing the front row results in a penalty or reset."},
    {"law": "TMO Bunker & 20-Minute Red Card Protocol", "text": "Foul play not meeting an immediate clear red-card threshold is issued a yellow card and sent to the Foul Play Review Officer (Bunker) for an 8-minute review. If upgraded to a 20-minute red card, the team plays down a man for 20 minutes before replacing the player with a bench substitute."},
    {"law": "Law 9.11 (Nov 2026 Hip-Drop Tackle Prohibition)", "text": "Under the November 2026 World Rugby law amendment, a tackler must not grab the ball carrier and drop their body weight onto the back or side of the carrier lower legs (hip-drop tackle), carrying an automatic penalty and TMO Bunker red-card review."},
    {"law": "Law 16.8 (2026 Maul Wrong-Side Guideline)", "text": "Under the 2026 World Rugby maul application guideline, defenders trapped on the wrong side of a formed driving maul who interfere with ball availability or bind structure incur an immediate penalty without warning."},
    {"law": "Law 18.8 (Nov 2026 50:22 Clarification)", "text": "Under the November 2026 World Rugby 50:22 clarification, if the opposition touches the ball in flight after a kick from inside the kicking team half before it bounces into touch inside the 22m, the 50:22 lineout throw still stands."},
]

class WorldRugbyLawRAG:
    def __init__(self):
        self.df = pd.DataFrame(LAW_CORPUS)
        self.vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        tfidf = self.vec.fit_transform(self.df["text"]).toarray().astype("float32")
        self.svd = TruncatedSVD(n_components=min(8, tfidf.shape[1] - 1), random_state=42)
        emb = normalize(self.svd.fit_transform(tfidf)).astype("float32")
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)

    def query(self, question: str, top_k: int = 3) -> pd.DataFrame:
        q_tfidf = self.vec.transform([question]).toarray().astype("float32")
        q_emb = normalize(self.svd.transform(q_tfidf)).astype("float32")
        scores, idxs = self.index.search(q_emb, top_k)
        res = self.df.iloc[idxs[0]].copy()
        res["relevance_score"] = np.round(scores[0], 3)
        res["law_version_id"] = "world_rugby_2026_11"
        return res

class RefereeBiasSimulator:
    PROFILES = {
        "Strict Breakdown Whistle (e.g. Fast-Ruck Enforcement)": {"ruck_pen_mult": 1.35, "jackal_window_sec": 1.1, "scrum_pen_mult": 1.15, "advice": "Commit max 1 clearer; do NOT contest lost rucks; fan out into 13-man defensive line immediately."},
        "Balanced Test Standard": {"ruck_pen_mult": 1.00, "jackal_window_sec": 1.6, "scrum_pen_mult": 1.00, "advice": "Selective jackal contests on isolated carriers; standard 2-man clear-out pods."},
        "Permissive Contest / Let-It-Flow": {"ruck_pen_mult": 0.72, "jackal_window_sec": 2.3, "scrum_pen_mult": 0.85, "advice": "Green-light aggressive openside jackals and counter-rucks; slow opponent ruck speed above 3.5s."}
    }
    def evaluate(self, ref_style: str, team_pen_per80: float = 10.5):
        p = self.PROFILES[ref_style]
        exp_pens = round(team_pen_per80 * p["ruck_pen_mult"], 1)
        exp_pts_conceded = round(exp_pens * 0.45 * 3.0, 1)  # ~45% within kickable range
        return {**p, "projected_penalties": exp_pens, "projected_kick_pts_conceded": exp_pts_conceded}

if __name__ == "__main__":
    rag = WorldRugbyLawRAG()
    print("=== FAISS LAW RAG PROOF GATE ===")
    print(rag.query("Can we kick a 50:22 if we pass the ball back into our own half first?", top_k=2).to_string(index=False))
    print("\n=== REFEREE BIAS SIMULATOR ===")
    print(RefereeBiasSimulator().evaluate("Strict Breakdown Whistle (e.g. Fast-Ruck Enforcement)", 10.5))
