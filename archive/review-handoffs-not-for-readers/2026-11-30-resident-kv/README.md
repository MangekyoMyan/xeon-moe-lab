# ホストRAMに残した完全KVからの再開

[実測報告](RESULTS_JA.md) に確保できたスロットと実際の処理済み位置、ディスク側を一時退避した復元、プロセス終了後の常駐検査をまとめた。[専用CLIのソースと使い方](../../../current/experiments/state-branches/README.md) から実装を確認できる。

[検算用ZIP](https://codeload.github.com/MangekyoMyan/xeon-moe-lab/zip/refs/heads/handoff-resident-kv-20261130) の replay.py で、合成試験の生記録・全語彙FP32行・プランナーの再現と回帰試験を照合できる。
