# ペア処理のCPUグラフ管理領域を実測する

Xeon E5-2697 v2で、実際のグラフ管理クラスが確保するCPU領域の費用を測った。[日本語レポート](CPU_RESULTS_JA.md)

展開先でPython 3.11以降と標準ライブラリを使い、保存データを集計し直せる。

```bash
python3 -B offline.py
```

[前回の実機データ](https://codeload.github.com/MangekyoMyan/xeon-moe-lab/zip/ae43cf8a01f5c2e73383123db227847478604ea4)も展開すると、利用者を通じて受領したGPT Proの二つの独立検算を再現できる。

```bash
python3 -B offline.py --base-bundle /path/to/ae43cf8-bundle
```

`hardware/` は実機の構築・計測ソース、`source/` は照合したllama.cppのグラフ実装。この段階で新しく測ったのはCPUの空グラフで、エンジン全体の速度試験は前回の固定版を参照する。[謝辞](ACKNOWLEDGMENTS.md)・[第三者ソフトウェア](THIRD_PARTY_NOTICES.md)
