# どの記録で何を検算できるか

- `evidence/layer/routes.json` の `ordered[g][t*6+k]` は128トークンの群g、群内のトークンt、経路中の順位kに対応するexpert ID。8群分を収録した。群0の実ルータ係数は `ffn_moe_weights_scaled-7.bin` で、リトルエンディアンFP32、次元とバイトstrideは `receipt.json` にある。
- `evidence/layer/ranges.json` の1行は実機が発行した1回の選択重み転送。GGUF shard内のsource_offset、射影テンソル先頭からのoffset、末尾余白を含むbytesがある。`evidence/model-layer.json` のGGUFデータ開始位置とstrideで照合する。group 0にはコピー先のバッファ識別番号と相対位置もある。`graphs.json` と `dag.json` は当該層の実グラフ、消費順とメモリ配置の記録。
- `evidence/layer/*.bin` は群0の観測付きモデルから採取した入力・選択側の値・共有活性化・合流出力。`evidence/timed/*.f32` は別プロセスで元の量子化重みを読む局所ランナーの代表出力。数値の全要素比較は `layer_metrics.py` のexact_checksで再計算する。計時各回の全バイト比較結果はmeasurements.jsonに収録した。
- `evidence/timed/measurements.json` はトレースなしの最初の64試行。`evidence/confirm/measurements.json` は固定シードで順番を混合した128試行（32個の4実行ブロック）。wall_msは最後のGPUイベントが完了したときまで。*.f32の読み戻しはその計時の外で行った。
- `evidence/trace/` は機序確認用4試行、`positive/` は独立コピー＋カーネルの陽性対照。それぞれのactivity.bin.gzは固定長64バイトの `<8I4Q` レコード、start/endはCLOCK_MONOTONICと対応するナノ秒。fieldsはkind, id, device, context, stream, correlation, extra1, extra2, start, end, value, extra64。コピー行のvalueはバイト数、kernelのidはnames.jsonの番号、ホストAPIのextra1/extra2はプロセスとCUPTIのスレッド識別子。CUPTIのスレッド番号をLinux TIDと混同せず、投入窓・API種別・correlationと各転送サイズを照合する。[元の形式の説明](https://github.com/MangekyoMyan/xeon-moe-lab/blob/55a0f7d8b028b62edbbf712daadd9f33330846a7/FORMAT_JA.md)
- `evidence/previous-trace/evidence/` には依存する前回データの生記録と定義を収録した。`old_phase_check.py` はそのデータから投入群・同期順・実採取と一致するサイズ列を独立に再計算する。外部レビューのスクリプトの識別情報とバイト一致の検査結果は `review-receipt.json`、数値は `review-values.json` にある。
