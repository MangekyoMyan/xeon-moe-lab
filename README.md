# 第7層の選択expert転送と共有expertの並行計算

同じ量子化重み・実入力・順序付きルートを使い、直列と別ストリームを比較した。実GPU上の交差、出力全要素、全FFNの壁時計、8群の実ルートから求めた隣接再利用候補量を収録した。[日本語報告と図](RESULTS_JA.md)・[ファイル形式](FORMAT_JA.md)

LinuxのPython 3.11以降で、展開したディレクトリから以下を実行する。

```bash
python3 -B replay.py
```

この検算にはPython標準ライブラリを使用する。通常モデルの起動・GPU・モデル重みの取得は不要。過去の98kトレースについても、必要な生レコードを同梱した。前回データを独立に集計した外部GPT Proレビューのコードは実行前に確認し、その数値を再現して比較した。今回の1層のGPU処理・局所試験・確認計時はx9ramで新たに行った。

hardware/ にはx9ram専用の採取・局所再現・保護監視の手順と、実際にビルドしたCUDA/C++ソースがある。再び実機で測る場合は元のモデル、以前の互換CLI・ランタイム、SDK、対象画像が必要。今回の計測器は先行のllama.cpp/ggml、x9ramのCUPTI収集器と保存機構、NVIDIA CUDA/CUPTIを利用した。図を再生成する場合はMatplotlibを用いる。[謝辞](ACKNOWLEDGMENTS.md)・[第三者ソフトウェア](THIRD_PARTY_NOTICES.md)

[GitHubで読む実測結果](https://github.com/MangekyoMyan/xeon-moe-lab/blob/cb8d936fe58c0589893d04855525d65512893c6d/archive/review-handoffs-not-for-readers/2026-12-01-one-layer-overlap/RESULTS_JA.md)
