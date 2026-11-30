# x9ramの常駐KVの実機検証

RESULTS_JA.md から、100万枠で実際に評価したトークン数、GPU作業領域の確保に失敗した設定、RAMからの直接復元と全ページの検査を確認できる。実行環境はLinux、単一スロット、合成台帳。

展開した場所で以下を実行する。

```bash
python3 -B replay.py
```

モデルやGPUをロードせずに、測定ファイルのSHA-256、復元前後のバッチ・実ID・全語彙行、各段階の再利用数とメモリ記録を照合し、旧autoの2件の入力を修正版で再実行する。CPU上の回帰試験にはUnixソケットを使う。evidence/ に元の数値があり、hardware/ の試験器はx9ram専用。ホストRAMにpinしたKV本体とディスクの控えはサーバー側に保持している。

[GitHubの実測報告](https://github.com/MangekyoMyan/xeon-moe-lab/blob/5421d55dcade7edd18011062cf5f6cc82f24780b/archive/review-handoffs-not-for-readers/2026-11-30-resident-kv/RESULTS_JA.md)・[現在のCLI](https://github.com/MangekyoMyan/xeon-moe-lab/blob/5421d55dcade7edd18011062cf5f6cc82f24780b/current/experiments/state-branches/README.md)
