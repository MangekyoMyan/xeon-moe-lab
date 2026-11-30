# 実機の常駐KVと入力処理を測る

[実測報告](https://github.com/MangekyoMyan/xeon-moe-lab/blob/64e26e139fa31148d3a87cd03b819e585edfe20f/archive/review-handoffs-not-for-readers/2026-12-01-restore-prefill/RESULTS_JA.md)・[前回の固定配布](https://github.com/MangekyoMyan/xeon-moe-lab/tree/7d98eb4999bbcbfb25dba8d93d3792beabeadb96)。ソース、差分、時系列と合成入力に対する全語彙スコアを収録した。実機のKV画像とモデル重みはサーバーにある。

LinuxのPython 3.11以降で、展開したディレクトリから次を実行する。

```bash
python3 -B replay.py
```

編集用の圧縮prefixと3つの末尾を照合し、共通位置と再入力数も検算する。

hardware/ は専用実機の過去の計測条件を記録したもの。検算には上のコマンドを使う。
