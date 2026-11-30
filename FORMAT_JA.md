# 生レコードの読み方

`evidence/activity.bin.gz` を展開すると、1レコード64バイトの固定長データになる。x86-64のリトルエンディアンで、Pythonでは `struct.iter_unpack("<8I4Q", bytes)` に対応する。先頭8値は `kind, id, device, context, stream, correlation, extra1, extra2`、残り4値は `start, end, value, extra64`。時刻はホストの `CLOCK_MONOTONIC` に揃えたナノ秒。GPU側時刻のホスト時計への対応付けはCUPTIが行う。

| 種類 | id | extra1 / extra2 | start / end | value / extra64 |
|---|---|---|---|---|
| カーネル (10) | `trace-names.json` の0始まり添字 | CUDA graph ID / 0 | GPU上の実行区間 | 0 / graph node ID |
| コピー (1) | 方向。1=HtoD、2=DtoH、8=DtoD | runtime correlation ID / 上位16ビットがsrcKind・下位16ビットがdstKind | GPU上のコピー区間 | バイト数 / graph node ID |
| ピアコピー (22) | 方向 | 元 / 先のdevice ID | GPU上のコピー区間 | バイト数 / graph node ID |
| memset (2) | 書込み値 | 0 / 0 | GPU上の処理区間 | バイト数 / graph node ID |
| Driver API (4)、Runtime API (5)、Internal launch API (48) | CUDA callback ID | プロセスID / スレッドID | CPU上のAPI入口・出口 | return value / 0 |
| 同期 (38) | 1=event sync、2=stream wait event、3=stream sync、4=context sync | CUDA event ID / 0 | CUPTIが報告した同期区間 | return value / CUDA event sync ID |
| CUDA event (36) | event ID | 0 / 0 | 両値にdeviceTimestamp | 0 / CUDA event sync ID |

ホストAPI行のdevice/context/streamや対象外のフィールドには、0または符号なし整数の最大値が入る。コピーのsrcKindは1がpageable、2がpinned、dstKindの3はdevice。使用SDKで観測されたcallback IDの名称は `evidence/api-names.json` にある。公式の型定義とビルドに使ったSDKの識別情報も照合できる。[NVIDIA CUPTI 12.9](https://docs.nvidia.com/cupti/12.9.1/main/main.html)・[計測器のビルド記録](hardware/instrument/BUILD.json)

`trace-boundary.json` の `lo,hi` が報告の集計範囲で、半開区間として扱う。デバイス行をこの範囲へ切り詰めてから、全ストリームの同じ種類の活動を結合し、カーネルとコピーの和集合・交差を求める。境界をまたぐコピーがあれば完全に収まったバイト数と別に記録する。今回は該当0件。memsetは4区分と独立に集計する。CPU APIの時間、ネイティブのprefill時計、復元時計、HTTP要求の時計をそれぞれ収録した。

`base-65536.i32le.gz` は合成fixtureの共通先頭、`base-65536-to-98304.i32le.gz` はそこから98,304位置までの追加分。いずれも符号付き32ビットIDのリトルエンディアン列で、各部分の生バイト列を連結して使う。新しい1,024 IDは `input-control.json` と `input-trace.json` の `suffix` にある。過去の編集の3つの末尾は `edit-ids.json` にあり、当時の個票は `old-edit-receipts/` に保存した。これらのデータはすべて evidence/ 配下にある。
