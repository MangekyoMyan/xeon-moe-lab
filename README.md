# DeepSeek 第8層の転送境界修正版を同じビルドで比較する

結果、測定の対象、保存・復帰の検証範囲は[日本語レポート](RESULTS_JA.md)と[実験条件](DESIGN_JA.md)にまとめた。各種の時計、CUPTIレコード、保存画像の照合記録は[データの読み方](FORMAT_JA.md)を参照。

ZIPを展開し、Python 3.11以降と標準ライブラリで実行する。

```bash
python3 -B offline.py
```

合成トークンから得た数値出力を `numeric/` に内容のSHAごとに収録した。試行と数値の対応は `evidence/numeric-index.json`。実機でバイト照合した専用KV画像はローカルで保管し、この配布には照合記録を収録した。GPU活動はNVIDIA CUPTI、推論はllama.cpp / ggmlを利用した。[謝辞](ACKNOWLEDGMENTS.md)・[第三者ソフトウェア](THIRD_PARTY_NOTICES.md)
