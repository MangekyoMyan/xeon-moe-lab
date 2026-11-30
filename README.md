# 98,304の保存点からのGPU時系列

日本語報告に、同じ1,024 IDの通常・トレース各1回、CPUからGPUへ送ったバイト数、全CUDAストリームを横断したコピーと計算の時間、前回のレポートの訂正をまとめた。[実測結果と図](RESULTS_JA.md)・[バイナリ形式](FORMAT_JA.md)

LinuxのPython 3.11以降で、展開したディレクトリから以下を実行すると、全ファイルのSHA-256、全1,400,938件のGPU/API記録と区間の集計、2回の入力、残した全保存点、前回の編集2例を再検算できる。標準ライブラリのみを使用する。x9ramでの時系列単独の再計算は約17秒、プロセス最大常駐量は約450 MiBだった。

```bash
python3 -B replay.py
```

hardware/ は今回の専用プロセス・計測器のソース。実機では、同梱したスクリプトを実験ルートに置き、以前と同じx9ramワークスペース、検証済みのモデル、CUDA/CUPTIと互換なツールチェーンを使用した。CUDA SDKやモデル本体の取得はCPUだけの再検算には不要。図を描き直す場合はMatplotlib 3.11で `python3 plot_timeline.py` を実行する。

エンジンはllama.cpp/ggml、GPU計測はNVIDIA CUDA/CUPTI、描画はMatplotlibを用いた。以前のx9ramのtrace169とwarm-suffix観測器から、活動種別・タイムスタンプと本来のllama.cpp境界を照合する手順を引き継いだ。[謝辞](ACKNOWLEDGMENTS.md)・[第三者ソフトウェア](THIRD_PARTY_NOTICES.md)

[GitHubで読む実測報告](https://github.com/MangekyoMyan/xeon-moe-lab/blob/d2f8486a69a4f22e421611202bf72e08642158d9/archive/review-handoffs-not-for-readers/2026-12-01-96k-prefill-trace/RESULTS_JA.md)
