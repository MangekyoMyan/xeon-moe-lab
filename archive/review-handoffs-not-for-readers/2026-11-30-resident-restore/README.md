# 常駐画像の復元と長文伸長

[日本語の実測報告](RESULTS_JA.md) に、最後の常駐コピーの保護、同一32K画像のwarm/cold比較、65,536トークンへの伸長と再開をまとめた。[専用CLI](../../../current/experiments/state-branches/README.md) に操作例がある。

[検算用ZIP](https://codeload.github.com/MangekyoMyan/xeon-moe-lab/zip/refs/heads/handoff-resident-restore-20261130) を展開し、`python3 -B replay.py` を実行すると、各段階の集計、保存点・再入力件数、全語彙FP32行の対応、解除時の障害ケースとCLIの回帰を再検算できる。
