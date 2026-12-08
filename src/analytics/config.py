from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

# Paleta preto & verde (mesma identidade do dashboard Power BI)
C = dict(bg="#0A0A0A", card="#141414", grid="#242424", text="#F2F2F2", muted="#9A9A9A",
         green="#00E676", cyan="#22D3EE", amber="#FBBF24", purple="#A78BFA", red="#F87171", dgreen="#00A152")
SEQ = [C["green"], C["cyan"], C["amber"], C["purple"], C["red"], C["dgreen"]]
SEED = 42
