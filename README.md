# DeepSeek 第7層の隣接2群を実モデル内で揃える試験

日本語の結果は [RESULTS_JA.md](RESULTS_JA.md)、履歴の保持方法は [DESIGN_JA.md](DESIGN_JA.md)。Python標準ライブラリだけで、展開先から次を実行できる。

```bash
python3 -B offline.py
```

数値の原本は `numeric/` に内容のSHAごとに圧縮保存した。各試行と絶対位置との対応は `evidence/numeric.json` に記載した。搭載したグラフは llama.cpp / ggml、GPUはNVIDIA CUDAを使用している。モデル入力はすべて実験用の合成トークンである。[謝辞](ACKNOWLEDGMENTS.md)・[第三者ソフトウェア](THIRD_PARTY_NOTICES.md)
