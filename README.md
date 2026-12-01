# 隣接2群のexpert重み再利用を実測する

98,304位置の保存点から採取した2×128トークンの第7層について、群ごとに処理する方式と、射影ごとに重みを両群で再利用する方式を比較した。[日本語レポートと図](RESULTS_JA.md)・[記録形式](FORMAT_JA.md)

展開したディレクトリで次を実行すると、LinuxのPython 3.11以降・標準ライブラリだけで再検算できる。

```bash
python3 -B replay.py
```

2群の代表出力・実モデル参照、順序付きルート、係数、GPU活動・割当と解放の生記録、ホスト壁時計、前回レビューの比較対象と判定が入っている。1,024 IDの再採取と新しい二群FFN比較はx9ramで実行した。図を再生成する場合はMatplotlibを使う。

hardware/ は元のx9ramで使った版のコードとビルド条件。実機のディレクトリ配置は、Python計測器を実験ルート、C++とレシピをその配下のinstrument/に置く。既存の正規CLI、保存点、同じモデルとランタイム、SDKを使う専用手順であり、同梱データの再集計は上のreplay.pyで完結する。

実装はllama.cpp/ggml、NVIDIA CUDA/CUPTI、既存のx9ram保存・保護機構と前回の第7層局所ランナーを利用した。GPT Proによる外部レビューの独立集計を提供者経由で受領し、前回の固定データから再現した。今回の方式と転送/メモリの時系列は、新たな実機測定である。[謝辞](ACKNOWLEDGMENTS.md)・[第三者ソフトウェア](THIRD_PARTY_NOTICES.md)

[GitHubの固定レポート](https://github.com/MangekyoMyan/xeon-moe-lab/blob/63db4e632fdcaf2d806133e8465562fdbaa50e7d/archive/review-handoffs-not-for-readers/2026-12-01-paired-expert-reuse/RESULTS_JA.md)
