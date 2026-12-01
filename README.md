# 第8層の転送境界修正後のGPUコピー時間

前回の実モデル試験の生ログを使い、第7層の転送省略が全体の待ち時間にどの程度表れたかを再計算した。[日本語レポート](REVIEW_JA.md)

[元の測定データ](https://codeload.github.com/MangekyoMyan/xeon-moe-lab/zip/e8fa3d12a5e10a2fd33856509c34235f0e99516c)を展開し、MANIFEST.jsonがあるディレクトリを渡すと、Python標準ライブラリだけで追加のサイズ別集計と要求時間の内訳を再現できる。

```bash
python3 -B residual_copies.py /path/to/unpacked-bundle --output replay.json
cmp replay.json evidence/residual-copies.json
```

この集計は利用者を通じて受領したGPT Proの外部レビューを起点とした。今回の追加分析は既存の測定記録を使っている。元の実機はDeepSeek-V4.1-Flashの専用テキストスロット、Xeon E5-2697 v2×2、Tesla PG500-216、512 GiB RAM。入力は公開済みの合成トークンである。
