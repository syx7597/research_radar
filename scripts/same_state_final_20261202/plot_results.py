"""Export a scientific comparison figure from independently verified results."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path("results/agent_feedback/rebuild_20261130_v2/same_state_final_20261202_v3")
OUT = Path("reports/same_state_results_20261205")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
review = json.loads((ROOT / "parent_result_review.json").read_text())
if review.get("status") != "passed" or review["summary_sha256"] != sha(ROOT / "analysis/summary.json"):
    raise ValueError("Complete independently verified results required")
if OUT.exists(): raise FileExistsError("Keep the previous figure release")
OUT.mkdir(parents=True)
font = font_manager.FontProperties(fname=font_manager.findfont(font_manager.FontProperties(family="PingFang SC"), fallback_to_default=False))
plt.rcParams.update({"font.family": font.get_name(), "font.size": 10, "axes.unicode_minus": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1, 1.3]})
mean = review["mean_accuracy_percent"]
for offset, group, color, label in [(-.18, "A", "#87929d", "普通续训 A"), (.18, "C", "#176c8e", "恢复续训 C")]:
    values = [mean[c][group] for c in ("clean", "divergent")]
    bars = axes[0].bar([offset, 1+offset], values, .34, color=color, label=label)
    axes[0].bar_label(bars, labels=[f"{x:.2f}%" for x in values], padding=4, fontsize=10)
axes[0].set(xticks=[0,1], xticklabels=["正常历史 N", "偏离历史 D"], ylim=(0,100), ylabel="平均正确率（%）")
axes[0].legend(frameon=False, loc="upper right")
axes[0].set_title("相同历史下的接续表现", pad=12)
names = ["divergent_C_minus_A", "clean_C_minus_A", "difference_of_differences"]
labels = ["偏离条件 C−A", "正常条件 C−A", "偏离增量 − 正常增量"]
for y, name in enumerate(names):
    row = review["contrasts"][name]; point = row["delta_pp"]; low, high = row["ci95_pp"]
    axes[1].errorbar(point, y, xerr=[[point-low],[high-point]], fmt="o", color="#176c8e", capsize=4, linewidth=1.8)
    axes[1].annotate(f"{point:+.2f}", (point,y), xytext=(0,9), textcoords="offset points", ha="center", color="#174d65")
axes[1].set(yticks=range(3), yticklabels=labels, xlim=(0,45), ylim=(2.5,-.55), xlabel="准确率增量（百分点）")
axes[1].axvline(0, color="#9ca3af", linewidth=.8)
axes[1].set_title("配对增量及95%区间", pad=12)
for ax in axes:
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y" if ax is axes[0] else "x", alpha=.2); ax.set_axisbelow(True)
fig.suptitle("固定357题同状态评价", fontsize=14, y=.99)
fig.text(.5,.01,"两个续训种子共享初始模型与语料；区间按题联合保留两种子及N/D条件重采样。",ha="center",fontsize=9,color="#555555")
fig.tight_layout(rect=(0,.07,1,.94))
outputs=[]
for extension in ("png","pdf","svg"):
    path=OUT / ("same_state_recovery."+extension); fig.savefig(path,dpi=300,bbox_inches="tight")
    if extension == "svg": path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    outputs.append(path)
plt.close(fig)
(OUT / "plot_manifest.json").write_text(json.dumps({"date":"2026-12-05","scope":"357 constructible failed-I questions; distinct from the 2000-question full QA evaluation", "inputs_sha256":{str(ROOT / n):sha(ROOT / n) for n in ("parent_result_review.json","analysis/summary.json")},"plotter_sha256":sha(__file__),"outputs_sha256":{str(p):sha(p) for p in outputs}},indent=2)+"\n")
print(json.dumps({"status":"created","figures":[str(p) for p in outputs]}))
