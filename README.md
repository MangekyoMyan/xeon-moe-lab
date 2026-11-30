# Resident KVの解除保護と65,536トークンの実機検証

日本語の測定報告は RESULTS_JA.md。モデルに依存しない再計算は、LinuxのPython 3.11以降で以下を実行する。

```bash
python3 -B replay.py
```

evidence/ に、初回・反復別の実際の復元receipt、ファイルごとのmincoreとI/Oカウンター、8,192トークンごとの進捗、実機確認のFP32全語彙行とハッシュがある。source/ は独立CLI、hardware/ はx9ram専用の試験器。元の実行には専用環境と、以前の実験で永続化した同一の合成台帳が必要である。常駐KVの完全画像はx9ramで保持している。

[GitHubの実測報告](https://github.com/MangekyoMyan/xeon-moe-lab/blob/afb1e9a93d1a46fe0b065631f15f32a7237b0722/archive/review-handoffs-not-for-readers/2026-11-30-resident-restore/RESULTS_JA.md)・[コードと操作手順](https://github.com/MangekyoMyan/xeon-moe-lab/blob/afb1e9a93d1a46fe0b065631f15f32a7237b0722/current/experiments/state-branches/README.md)
