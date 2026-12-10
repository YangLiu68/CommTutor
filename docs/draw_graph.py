"""Draw the prerequisite graph of the concept notes, one column per depth (python docs/draw_graph.py)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from commtutor.graph import ConceptGraph  # noqa: E402
from commtutor.kb import load_notes       # noqa: E402

GROUPS = {
    "Wireless basics": ["wireless-channel", "path-loss", "fading", "noise-snr", "interference-sinr", "shannon-capacity",
                        "csi", "power-control", "wmmse", "fairness-jain", "mimo-beamforming"],
    "Physical-layer security": ["physical-layer-security", "wiretap-channel", "eavesdropper", "secrecy-rate", "outage",
                                "artificial-noise-jamming", "cooperative-pls"],
    "RL and multi-agent RL": ["reinforcement-learning", "mdp-pomdp", "policy-gradient-ppo", "actor-critic-ctde",
                              "multi-agent-rl", "learned-communication", "attention-transformer", "reward-design",
                              "llm-reward-design", "evaluation-seeds"],
    "Thesis research": ["commformer-pls", "term-calibration", "link-budget-lambda-comm", "caliper",
                        "random-search-baselines"],
}
COLORS = ["#2a6fdb", "#d1495b", "#2e9e6b", "#8a5cc2"]
INK, MUTED, EDGE = "#1d2330", "#5d6675", "#b9c0cc"

SHORT = {"wireless-channel": "Wireless channel", "path-loss": "Path loss", "fading": "Fading", "noise-snr": "Noise, SNR",
         "interference-sinr": "Interference, SINR", "shannon-capacity": "Shannon capacity", "csi": "CSI",
         "power-control": "Power control", "wmmse": "WMMSE", "fairness-jain": "Jain fairness",
         "mimo-beamforming": "MIMO, beamforming", "physical-layer-security": "Physical-layer security",
         "wiretap-channel": "Wiretap channel", "eavesdropper": "Eavesdropper", "secrecy-rate": "Secrecy rate",
         "outage": "Secrecy outage", "artificial-noise-jamming": "Artificial noise", "cooperative-pls": "Cooperative PLS",
         "reinforcement-learning": "RL", "mdp-pomdp": "MDP, Dec-POMDP", "policy-gradient-ppo": "PPO, GAE",
         "actor-critic-ctde": "Actor-critic, CTDE", "multi-agent-rl": "Multi-agent RL",
         "learned-communication": "Learned communication", "attention-transformer": "Attention",
         "reward-design": "Reward design", "llm-reward-design": "LLM reward design", "evaluation-seeds": "Seeds, CIs",
         "commformer-pls": "CommFormer-PLS", "term-calibration": "Term calibration",
         "link-budget-lambda-comm": "Link budget (λ_comm)", "caliper": "CALIPER", "random-search-baselines": "URS, CRS"}

# build the graph from the notes; every concept must belong to one of the groups above
g = ConceptGraph(load_notes())
group_of = {k: i for i, (_, ks) in enumerate(GROUPS.items()) for k in ks}
missing = set(g.notes) - set(group_of)
assert not missing, missing
# one horizontal band per group, one column per depth, nodes of the same band and depth stacked
cells = {}
for k in g.notes:
    cells.setdefault((group_of[k], g.depth[k]), []).append(k)
band_h = [max(len(v) for (gi, _), v in cells.items() if gi == b) for b in range(len(GROUPS))]
top = [sum(band_h[:b]) + 0.9 * b for b in range(len(GROUPS))]
pos = {}
for (b, d), ks in cells.items():
    for j, k in enumerate(sorted(ks)):
        pos[k] = (d * 2.0, -(top[b] + j + (band_h[b] - len(ks)) / 2))

# draw the boxes and render them once, so the arrows (prerequisite -> concept) can attach to their edges
fig, ax = plt.subplots(figsize=(18, 7.5), dpi=150)
art = {}
for k, (x, y) in pos.items():
    art[k] = ax.text(x, y, SHORT[k], ha="center", va="center", fontsize=9, color=INK, zorder=3,
                     bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=COLORS[group_of[k]], lw=2))
fig.canvas.draw()
for k, ps in g.prereqs.items():
    for p in ps:
        ax.annotate("", xy=(0, 0.5), xycoords=art[k], xytext=(1, 0.5), textcoords=art[p], zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1, shrinkA=4, shrinkB=4,
                                    connectionstyle="arc3,rad=0.08"))
# legend with one colored square per group, then fit the axes to the nodes and save
for i, name in enumerate(GROUPS):
    ax.plot([], [], "s", color=COLORS[i], label=name, markersize=9)
ax.legend(loc="upper left", frameon=False, fontsize=10, ncol=4, bbox_to_anchor=(0, 1.04))
xs = [x for x, _ in pos.values()]; ys = [y for _, y in pos.values()]
ax.set_xlim(min(xs) - 0.9, max(xs) + 0.9)
ax.set_ylim(min(ys) - 0.7, max(ys) + 0.7)
ax.axis("off")
fig.tight_layout()
out = ROOT / "docs" / "concept_graph.png"
fig.savefig(out, facecolor="white")
print("saved", out, f"{len(g.notes)} concepts, {sum(map(len, g.prereqs.values()))} prerequisite edges")
