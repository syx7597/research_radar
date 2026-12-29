# E 两种子失败轨迹的离线构造复核

**运行门槛**　须等待服务器完整重放、计分、回传，并先用 `ace_full_analysis/analyze.py` 独立验收，得到新导出中的 `summary.json`。从该报告核对完整状态、校准值和输入身份后，才允许打开 E 运行目录。脚本不处理正在生成的输出，不连接服务器。

脚本运行时只需要 Python 3.10 或更高版本、原项目与本地已安装的官方执行器。推荐使用同上次主实验一致的 Python 3.12.8。原项目需含此前四臂冻结记录、基准知识库和代码。输入路径配置为项目根目录、完整回传目录、已通过独立验收的汇总文件、分析脚本和未使用的导出目录。

```sh
PYTHONHASHSEED=20261003 python3 -B -S supplement.py \
  --root "$PROJECT" --run "$MIRROR" \
  --review "$FULL_EXPORT/summary.json" \
  --analyzer "$ANALYZER_DIR/analyze.py" \
  --out "$DAG_EXPORT"
```

不要加 `-I`、`-E` 或 `-O`。前两项使 Python 忽略固定哈希种子，后一项禁用旧独立复算器的断言。只允许单进程依次处理两臂。导出目录应位于项目和回传快照之外。

`REPORT.md` 和 `counts.csv` 提供六臂按位置分开的结果，`summary.json` 记录严格与敏感性分析、六臂共同失败交集及输入身份，`states_E.jsonl` 仅存匿名构造记录。完整核对成功时汇总的 status 才为 verified。脚本沿用原构造和独立嵌套表达式核对逻辑，不运行模型。跨轨迹对比只检验构造目标的调用数与预算覆盖，详见 `PROTOCOL.md`。

合成门槛测试可用 `python3 -B -S -m unittest -v test_supplement` 单独执行，不读取实验预测。

## 本轮执行归档

正式运行已完成，汇总见 [SUMMARY.md](SUMMARY.md)。本轮执行后另以 `audit.py` 对本地非异常文字的首次差异作了单独核对，并对序列化后的全部 E 统计再次校验。核查未重选案例或调整分母。此步骤依赖已通过的完整问答和图法结果。

```sh
PYTHONHASHSEED=20261003 python3 -B -S audit.py \
  --root "$PROJECT" --run "$MIRROR" \
  --review "$FULL_EXPORT/summary.json" \
  --analyzer "$ANALYZER_DIR/analyze.py" \
  --analysis "$DAG_EXPORT" --out "$DAG_EXPORT/cross_platform_audit.json"
```

快照核验需要与本轮相同的分析器文件。主脚本与附加核查脚本均从原项目的 `results/agent_feedback/ace_20261212_v1/dag/` 载入旧四臂封存记录及独立复算源文件，未复制原始预测或知识库。实测未改写原始运行目录和原项目。
