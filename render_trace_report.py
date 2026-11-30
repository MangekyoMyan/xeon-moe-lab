"""Render the operator's report from checked activity and input records."""
from trace_analysis import *

def render():
    s=read(BASE/"SUMMARY.json");t=read(BASE/"TIMELINE.json");sizes=read(BASE/"COPY_SIZES.json")
    f=read(E/"final.json");fix=read(E/"correction.json")
    c,o=s["arms"]["control"],s["arms"]["trace"];d=s["directions"];k=t["kernel_names_by_summed_duration"][0]
    ref="https://github.com/MangekyoMyan/xeon-moe-lab/blob/"+fix["corrected_source"]+"/"
    p=s["percentages"];ns=s["activity_ns"];meta=read(E/"trace-complete.json");boundary=read(E/"trace-boundary.json")
    def sec(value):return value/1e9
    def line_arm(name,v):
        return f"| {name} | {v['reused']:,} / {v['new']:,} | {v['native_ready_s']:.2f} | {v['restore_ms']/1e3:.3f} | {v['native_prompt_ms']/1e3:.3f} | {v['native_tps']:.2f} | {v['rpc_wall_ms']/1e3:.3f} |"
    cat=[]
    for key,ja in (("copy_only","コピーだけ"),("kernel_only","カーネルだけ"),("both","コピーとカーネルの両方"),("neither","どちらも観測されない")):
        cat.append(f"| {ja} | {sec(ns[key]):.3f} | {p[key]:.2f}% |")
    transfer=[]
    for key,ja in (("HtoD","ホスト → GPU"),("DtoH","GPU → ホスト"),("DtoD","GPU → GPU内")):
        a=d[key]
        transfer.append(f"| {ja} | {a['count']:,} | {a['complete_bytes']:,} | {a['complete_bytes']/1e9:.3f} | {sec(a['union_ns']):.3f} |")
    strms=[]
    for name,a in t["streams"].items():
        strms.append(f"| {name} | {a['kernels']:,} | {a['copies']:,} | {a['complete_bytes'].get('HtoD',0)/1e9:.3f} | {sec(a['kernel_union_ns']):.3f} | {sec(a['copy_union_ns']):.3f} |")
    traces=[dict(name=k["name"],seconds=sec(k["union_ns"])) for k in t["kernel_names_by_summed_duration"][:5]]
    apis={a["name"]:a for a in t["api_by_union"]};h=d["HtoD"];first=sizes["all_sizes"][0]
    durations=f["windows"][0]["end"]-f["windows"][0]["start"]
    text=f"""# 98,304トークンの保存点から見たGPU転送と入力処理

同じ保存点から、同じ1,024 IDを通常時とトレース時に1回ずつ評価した。トレースのネイティブ入力処理{sec(s['gpu_span_ns']):.3f}秒のうち、GPUコピーだけが **{sec(ns['copy_only']):.3f}秒（{p['copy_only']:.2f}%）**、CUDAカーネルだけが **{sec(ns['kernel_only']):.3f}秒**を占めた。全ストリームを合わせても、両方の活動が同時だった区間は **{sec(ns['both']):.3f}秒**。ホストからGPUへ送ったバイト数は **{h['complete_bytes']/1e9:.2f} GB**だった。

![1秒ごとのGPU活動の割合と、区間中央の250ミリ秒を拡大したコピー・カーネルの実行時系列](prefill-timeline.png)

上段は1秒ごとの時間割合で、最後の区間だけ短い。下段は全体の中央250 msを取り出し、コピーとカーネルを別々の行に描いた。元の境界はナノ秒単位で保持した。[1秒ごとの値](evidence/timeline-1s.csv)・[集計元のCUPTIレコード](evidence/activity.bin.gz)

## 同じ入力での比較

| 条件 | 再利用 / 新規 ID | モデル準備 秒 | 初回RAM復元 秒 | native prefill 秒 | tok/s | 生成要求全体 秒 |
|---|---:|---:|---:|---:|---:|---:|
{line_arm("通常",c)}
{line_arm("CUPTI付き",o)}

通常は計測ライブラリを挿入せずに実行した。続く計測では新しい専用モデルプロセスを開き、同じ名前付き完全画像をRAMから自動復元した。両回の復元で既知IDの再処理は0。実行条件・テンプレート・エキスパート計画・演算ライブラリが一致し、入力全体のSHA-256は `{s['input_sha256']}`。サーバー内でもトレース回の物理入力1,024 IDと位置を照合した。両回とも1個サンプルし、トークンID {c['returned_id']}、本文「{c['returned_text']}」が得られた。[通常の受領記録](evidence/request-control.json)・[トレース回の受領記録](evidence/request-trace.json)・[物理入力](evidence/trace-boundary.json)

prefillの実測差はトレース回が **{s['traced_minus_control_prompt_ms']/1000:.3f}秒（{s['traced_vs_control_time_percent']:.2f}%）長い**。各1回、通常→トレースの固定順で、専用プロセスは毎回新規。起動準備とKV内容は揃えたが、重みのキャッシュ・GPU内部状態・クロックには試行間の揺れがある。この差は観測器を含む2試行の差として扱う。今回の一致確認は実入力・出力IDまでで、全語彙スコアの比較は前回の状態復元試験で行った。

## GPU上の時間と実バイト数

区間の始点は `llama_process` の実入力の呼び出し直前、終点は最終出力バッチに対して通常のサーバーが呼ぶ `llama_synchronize` が戻った時刻。計時器から同期処理を追加していない。1回の物理呼び出しに1,024 IDが入り、内部では8回のグラフ投入を観測した。CUPTIとホストの時刻を同じ `CLOCK_MONOTONIC` へ揃え、全ストリームの半開区間を結合した。生レコードの開始・終了から独立に集計した値ともナノ秒単位で一致した。

| 全ストリームの状態 | 秒 | 区間の割合 |
|---|---:|---:|
{chr(10).join(cat)}

両方が観測されない {sec(ns['neither']):.3f} 秒には、単独で観測されたmemsetが {t['memset_with_neither_ns']/1e6:.2f} msある。CPU上の準備やGPU投入の間隔なども含み得る。収集した {meta['rows']:,} レコードで、CUPTIの欠落通知、収集バッファ上限超過、デバイス時間の欠測はいずれも0だった。[計測器の受領記録](evidence/trace-complete.json)・[全ストリームの検算](TIMELINE.json)

| GPU上で観測したコピー | レコード数 | 実バイト数 | 10進GB | コピー時間の和集合 秒 |
|---|---:|---:|---:|---:|
{chr(10).join(transfer)}

バイト数はCUPTIの各コピーのサイズを合算した。今回のコピーはすべて集計区間内で開始・完了している。HtoDだけを見ると、コピーが動いていた時間当たり **{s['HtoD_observed_GBps_while_active']:.2f} GB/s**、区間全体当たり **{s['HtoD_observed_GBps_whole_span']:.2f} GB/s**。PCIeリンクの帯域上限やその飽和率の測定には、同じ条件での独立した転送帯域対照が必要になる。CUPTIが固定済みホストメモリと分類した転送元がHtoDの **{s['HtoD_pinned_source_percent']:.4f}%** を占めた。

| デバイス・コンテキスト・ストリーム | カーネル数 | コピー数 | HtoD GB | カーネル 秒 | コピー 秒 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(strms)}

すべてのカーネルとHtoDバイトの **{s['HtoD_bytes_on_main_pct']:.2f}%** がストリーム14にあった。HtoD {h['count']:,}件のすべてでホストの `cudaMemcpyAsync` をcorrelation IDで照合した。ホストAPI開始から対応するデバイスコピー開始までの中央値は {t['host_api_matches']['HtoD']['gpu_start_minus_earliest_matched_host_api_start_ns']['median']/1e6:.2f} ms。CPU上の `cudaMemcpyAsync` の経過区間の和集合は {sec(apis['runtime/cudaMemcpyAsync_v3020']['union_ns']):.2f}秒、`cudaStreamSynchronize` は {sec(apis['runtime/cudaStreamSynchronize_v3020']['union_ns']):.2f}秒あった。これらの時計はGPU活動と重なる。

本番モデルのこの入力区間に記録された同期はストリーム同期{t['events']['syncs']['type_3']:,}件。CUDAイベント記録は0件で、イベントの生産・待機から層間の依存を確定できる資料は得られなかった。事前の小さいGPU試験では2ストリームのイベントと同期、既知のHtoD/DtoHサイズを検出した。観測したコピー専用時間を将来の短縮可能時間へ置き換えるには、依存関係とバッファ寿命を確かめる対照が必要になる。[GPU小試験](evidence/smoke.json)・[CUPTI 12.9公式資料](https://docs.nvidia.com/cupti/12.9.1/main/main.html)

## 何を運んでいるか、どの計算が長いか

実際の7分割GGUFのヘッダから{sizes['eligible_tensors']}個のexpert射影テンソルの幅を取得した。この実装は、隣り合う選択済みexpertをまとめ、終端条件に応じて最大512 Bを足してアップロードする。実機の実装とリンクされたライブラリ、公開ツリーのソースを照合した。HtoDバイトの **{s['HtoD_size_match_percent']:.2f}%** は、この「1個以上の実expert幅の整数倍、またはそれに512 Bを足したサイズ」に合う。512 Bを足したパターンだけでも **{s['HtoD_padded_size_match_percent']:.2f}%**。最多のサイズは {first['copy_bytes']:,} Bで、{first['records']:,}回、計{first['total_bytes']/1e9:.2f} GBだった。[サイズ全件](evidence/copy-sizes.csv)・[実GGUFの寸法](evidence/expert-metadata.json)・[expertをまとめて送る実装]({ref}vendor/llama.cpp/src/llama-context.cpp#L2828)・[CUDAの送信先ストリーム]({ref}current/overlays/ggml/src/ggml-cuda/ggml-cuda.cu#L2731)

expert重みのアップロードが主要な転送候補だと推定できる。生レコードが直接識別するのは方向・サイズ・ストリーム・APIで、個々のテンソル名やexpert番号を突き止めるには、送信元のテンソルとオフセットを対応付ける必要がある。

演算側で最長のカーネルは `flash_attn_ext_f16` の1バリアント。{k['count']:,}回で **{sec(k['union_ns']):.3f}秒**、全カーネル時間の **{s['flash_top_variant_pct_of_kernel']:.1f}%**、入力処理区間の **{s['flash_top_variant_pct_of_span']:.1f}%** を占めた。次点の `dequantize_block_iq3_xxs` は {sec(t['kernel_names_by_summed_duration'][1]['union_ns']):.3f}秒だった。監視のGPU使用率中央値は両回とも100%。利用率の標本と、トレース期間全体にわたる各カーネルの実行時間は取得窓が異なる。[カーネル名別の全件](TIMELINE.json)・[NVIDIAの利用率指標](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

次の比較候補を一つ選ぶなら、ルーティング済みのexpert重みを一層・一バッファに絞り、先に実行できる計算とコピーを別ストリームで重ねる試験。まず多いサイズの送信元・再使用時点を特定し、読み書きが独立した箇所で、コピー完了とバッファ再利用をイベントで管理する。判断には同じ1,024 IDでの要求全体、転送量、重なりと出力の一致を使う。

## 前回の公開報告の訂正

前回の初版個票には、編集した入力のSHA-256、件数、正規化後の共通位置、ルート、時計を収録していた。今回、保持していた合成fixtureと同じテンプレート・トークナイザーから3入力を再構成し、全入力SHAが当時の個票と一致することを確認した。共通の65,536 IDを1回だけ圧縮して収録し、3本の短い末尾を加えた。追補の復元にはトークン化のみを使用した。

| 変更位置 | 公開値から再計算した共通ID数 | 旧ID再処理 | 新規ID |
|---|---:|---:|---:|
| 保存位置 | {s['edit_verification']['edit-at']['common']:,} | 0 | 18 |
| 少し先 | {s['edit_verification']['edit-after']['common']:,} | 53 | 14 |

前回のプロセス最大常駐量の出典も `evidence/proc.jsonl` の `status.VmHWM` へ修正した。GPU計測の予告は、全ストリームの時間的な重なりをまず測るという記述へ改めた。訂正版をGitHubから取り直し、39件のテストと両編集位置の再計算が通った。[訂正版の96kレポート]({fix['report']})・[訂正版ZIP]({fix['zip']})・[再検算に使う末尾の生ID](evidence/edit-ids.json)

## 実機条件と終了時の状態

Xeon E5-2697 v2 ×2、ホスト512 GiB、PG500-216。専用スロット1、コンテキスト枠1,048,576、batch 1,024、ubatch 128、text-only、CPUスレッド24/24、オフロードしきい値128/128、GPU 150 W、ECC有効。GPUメモリ使用量の標本最大は通常{c['peak_sampled_vram_MiB']:,.0f} MiB、トレース{o['peak_sampled_vram_MiB']:,.0f} MiB。今回の長文prefill実測は通常とトレースの2件、合計2,048新規IDである。

通常APIの保守窓は{durations:.1f}秒で閉じた。準備を含む1時間枠の開始から{int(f['normal_return_after_s']//60)}分{f['normal_return_after_s']%60:.0f}秒で元の通常API（24/24・しきい値64/64）が応答し、同じ起動設定と4ライブラリを確認した。8つのRAM保存点、全14ディスク画像、全枝のhead・base・IDが一致し、新規ディスク画像は0。再開する枝は `continue-dec01`、保存点は `prefix-98304` である。[終了時照合](evidence/final.json)

共有資料は `python3 -B replay.py` で検算できる。圧縮した生のGPU活動、カーネル名、実入力、両回の要求と復元の受領記録、編集の補足、計測器のソースとビルド条件を同梱した。
"""
    (BASE/"RESULTS_JA.md").write_text(text)
if __name__=="__main__":render()
