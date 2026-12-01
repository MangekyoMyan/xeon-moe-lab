# DeepSeekのprefillでCPUグラフ管理領域を使い回す実機試験

Xeon E5-2697 v2を2基とVolta GPUで、第7層が隣接する2群のexpert重みを共用するときのCPU準備時間と要求時間を測った。通常API向けの採用判断、実測値、復元後の出力照合は[日本語レポート](RESULTS_JA.md)にある。

ZIPを展開して次を実行すると、Python 3.11以降の標準ライブラリだけで保存データを再集計できる。

```bash
python3 -B offline.py
```

`hardware/` に実機用のソース、ビルド記録と試験手順、`evidence/` に各要求の個票を収録した。合成入力のlogits、FFN、ルートは `numeric/` に内容のハッシュごとに格納し、個票との対応を `evidence/numeric-index.json` に記録した。保存KVの実体は実機に保管した。[実験条件](DESIGN_JA.md)・[データ形式](FORMAT_JA.md)・[第三者ソフトウェア](THIRD_PARTY_NOTICES.md)・[謝辞](ACKNOWLEDGMENTS.md)

前回のCPU単体測定を展開したディレクトリを `--cpu-bundle` に指定すると、今回の外部レビューの再計算も実行できる。[CPU単体測定の固定版](https://codeload.github.com/MangekyoMyan/xeon-moe-lab/zip/77045d4304947a49ac0fcc62ed68e8dbbc169a54)
