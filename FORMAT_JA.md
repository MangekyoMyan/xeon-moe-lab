# 記録の読み方

数値のGBとGB/sは10進、MiB・GiBは2進。バイト数の原値をJSONに残した。

| 場所 | 内容 |
|---|---|
| `evidence/group0/`, `group1/` | 群0は前回の固定配布と全ファイルSHAを照合した実機参照、群1は今回の実機参照。合流出力は `ffn_out-7.bin`、選択側は `ffn_moe_out-7.bin`、共有活性は `ffn_swiglu_limited-7.bin`。数値はlittle-endian FP32。形状とバイトstrideはreceipt.jsonにある。 |
| `evidence/fixture-plan.json` | 実IDに基づく三射影の転送範囲。各要素はテンソル先頭からのオフセットと転送バイト数。最後のexpertで終わらない連続範囲には最大512 Bの余白を足す。実機が送った範囲はgroup0とgroup1のranges.jsonで照合できる。 |
| `evidence/timed/` | CUPTIを付けない壁時計の96試行。各試行後に2群のFP32出力全バイトを参照と比較し、その結果を `joined_matches_live` に記録した。代表生ファイルとして各群・各方式の合流出力、A/Bの選択側合算・共有活性化も収録した。 |
| `evidence/trace/` | 実転送と計算順の確認用に3方式を各1回実行した別プロセス。 `measurements.json` の `ops` はホストで投入した範囲と時刻。group=-1のcopyは二群の和集合。GPU上のコピー方向、実バイト数、開始・終了、消費カーネルはactivity.bin.gzの対応する行を使う。 |
| `evidence/memory/` | 別プロセスでCUDAコンテキスト生成直後から記録した割当と解放。memory.jsonの離散サンプルにはcudaMemGetInfoとLinux /procのVmRSS・VmHWMなどが入る。 |
| `evidence/group1/host-route-counts.json` | 各層の既に同期済みのホストIDに対するexpert頻度。completeな37層の条件付き転送候補量を `route-projections.csv` と `multi-layer-estimate.json` で確認できる。 |
| `evidence/previous-local/` | 外部レビューの論点を確かめるための前回のGPU生記録と計時。今回のGPU活動と別に保持する。 |
| `evidence/timing-blocks.csv`, `evidence/gpu-operations.csv` | 個票を集計した比較用の表。群0の完了と両群の完了、ホストとGPUの時計を区別した。 |
| `evidence/final.json` | 通常APIの復帰、既存8保存点と14画像、終了した専用プロセスの保護条件と状態。 |

CUPTIの圧縮バイナリは1行64バイト、Pythonの `struct.iter_unpack("<8I4Q", raw)` で読める。8整数はkind, id, device, context, stream, correlation, extra1, extra2、後半4整数はstart, end, value, extra64。時刻はCLOCK_MONOTONICに対応するns。各runのcomplete.jsonに活動種別、欠落数、行数がある。コピーのidは1=HtoD、2=DtoH、8=DtoD。valueはバイト、extra1はruntime correlation、extra2の上位16ビットが送信元、下位16ビットが宛先のメモリ種別。kernelのidはnames.jsonの番号。APIのidはcallback IDで、extra1はPID、extra2はCUPTIのスレッド識別子。API名称は実SDKのヘッダに照合した。[CUPTI 12.9](https://docs.nvidia.com/cupti/12.9.1/main/main.html)

メモリ専用runはkind=49 (MEMORY2) を記録した。idは1=割当、2=解放、extra1はメモリ種別（3=DEVICE、6=DEVICE_STATIC）、extra2は非同期フラグ、start=endはCUPTIイベント時刻、valueは要求バイト数。extra64はそのプロセス内でのアドレスの匿名識別子。高水位はDEVICEイベントを時刻順に適用して求め、全18割当と18解放を照合した。GPUコンテキスト作成前からのデバイス総量や、モデル全体のピークをこの値から算出することはできない。[NVIDIAの活動レコード定義](https://docs.nvidia.com/cupti/12.9.1/api/structCUpti__ActivityMemory4.html)

配布を展開して `python3 -B replay.py` を実行すると、両群の生出力・入力ID・全GPUコピー・時間集計・高水位・保存状態を再照合できる。ハードウェア用スクリプトはx9ramの元の工程を記録したもの。通常の検算にはGPU、モデル、CUDA SDK、ネットワークは不要。
