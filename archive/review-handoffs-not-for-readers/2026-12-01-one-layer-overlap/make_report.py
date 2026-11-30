"""Render the Japanese report with runnable links to the underlying evidence."""
from layer_metrics import *
def render():
    s=j(R/'SUMMARY.json');cap=s['capture'];p=j(E/'layer-plan.json');tr=s['trace']['modes'];x=tr['overlap'];c=s['confirmation']['blocks']
    comp=c['native_vs_overlap'];noise=c['same_mode'];matched=c['matched_order']
    f=j(E/'final.json');old=j(E/'submission-check.json');re=s['reuse'];capreq=j(E/'capture-request.json')['answer']
    cu="https://github.com/MangekyoMyan/xeon-moe-lab/blob/d2f8486a69a4f22e421611202bf72e08642158d9/"
    eff=comp['savings_ms']['median']/comp['reference_ms']['median']*100
    def c_row(label,a):
        d=a['savings_ms'];return f"| {label} | {d['n']} | {a['reference_ms']['median']:.3f} | {a['candidate_ms']['median']:.3f} | {d['median']:+.3f} | {d['q1']:+.3f}〜{d['q3']:+.3f} | {d['positive']}/{d['n']} |"
    def trace_row(label,a):
        return f"| {label} | {a['gate_ns']/1e6:.3f} | {a['shared_kernel_ns']/1e6:.3f} | {a['target_overlap_ns']/1e6:.3f} | {a['all_overlapped_ns']/1e6:.3f} |"
    reuse_table='\n'.join(f"| {v['left']}・{v['right']} | {v['unique_left']} / {v['unique_right']} | {v['common']} | {v['union']} | {(v['current_bytes']-v['if_reused_bytes'])/1e9:.3f} |" for v in re['disjoint_pairs'])
    text=f"""# 実測した第7層で、expertの転送と共有expertの計算を重ねる

98,304トークンの保存点から実入力を採取し、最初の128トークンの第7層FFNをGPU上に局所再現した。選択expertのgate重み転送と、同じ入力から実行できる共有expertのgate・up・活性化のGPU実行を **{x['target_overlap_ns']/1e6:.3f} ms** 重ねられた。共有側計算の{x['shared_fraction_overlapped']*100:.1f}%に相当する。一方、1層の合流完了まで約{comp['reference_ms']['median']:.1f} msかかる。単一ストリームとの比較で時間差の中央値は **{comp['savings_ms']['median']:+.3f} ms（約{eff:.2f}%）** で、対照の揺れを超える一貫した短縮は確認できなかった。通常エンジンへの採用は見送った。

![第7層の実転送と共有計算が重なった最初の1 msと、順序を反転しトレースを外した各ブロックの壁時計差](layer-overlap.png)

## 生トレースを読み直して分かったこと

返却されたGPT Proの独立集計スクリプトを確認し、隔離されたPythonで前回の固定データに適用した。出力JSONは添付の集計とバイト一致した。元のZIPの68ファイルのGit blobとCRC、元の公開検算も確認した。さらに今回のコードでホストAPIとGPU行を照合し直した。[再検算結果](evidence/submission-check.json)・[前回の基礎測定](https://github.com/MangekyoMyan/xeon-moe-lab/blob/55a0f7d8b028b62edbbf712daadd9f33330846a7/RESULTS_JA.md)

対象は全281,243カーネルと、実expert幅にサイズが合う64,263件のHtoD。GPU開始順に同じ種類が続く部分を一群にすると、カーネル889群、コピー888群だった。全1,776切替で **前群のGPU終了 → 成功したストリーム同期の復帰 → 次群の最初のホスト投入** の順だった。その同期は次の仕事を投入したCPUスレッドでも確認できた。ホストAPI開始からGPU完了まで延ばした両集合も交差0 ns。どの同期がどのバッファを守ったかは、この時系列だけでは個別に識別できない。

128トークンごとの8回のグラフ投入に分けると、候補コピー群は毎回111群だった。今回第7層でテンソル名まで採取したgate・up・downの送信サイズ列は、前回の各128群の0始まり21・22・23番と**24件すべて**で一致した。gateとupの幅・ルートが同じ場合、サイズ列単独で両者を区別できない。前回のGPU/API記録の欠落通知は0。グラフ更新でコード910が1件、その値を読んだ `cudaGetLastError` が1件あり、前回の要求は完了している。成功したイベント作成APIも18件あった。

## 1層の採取と再現

通常の互換性検証で `prefix-98304` をRAMから復元し、既知IDの再入力0を確認した。前回と同じ入力全体のSHA-256は `{cap['input_sha256']}`。追加1,024 IDを1回だけ評価して、出力はID {capreq['sampled'][0]}、本文「{capreq['content']}」。第7層で8群それぞれについて、現行処理がGPUからホストに読み戻し同期済みの順序付きtop-6 IDをその場で記録した。ルート取得のための追加DtoHは0件。[入力と受領記録](evidence/capture-request.json)・[8群の順序付きID](evidence/layer/routes.json)

最初の128トークンで選択されたexpertは384個中{cap['unique_experts'][0]}個。正規化済みFFN入力、実際のルータ係数とその中間値、選択側の合算、共有側の活性化、最終合流のFP32を採取した。6係数の和は各トークンで{cap['weight_sum_min']:.7f}〜{cap['weight_sum_max']:.7f}。採取対象のテンソル読出しは計{cap['added_tensor_read_bytes']:,} B。この1群では対象テンソルが利用できる時点に評価コールバックを入れたため、採取は性能計時と別に実施した。参照出力はこの観測付き実モデルの値である。[採取テンソル](evidence/layer/receipt.json)・[依存グラフ](evidence/layer/dag.json)

共有重み3本はCUDA0のweightバッファに常駐していた。選択側ではGGUFの実ファイル・オフセット・expert番号の範囲・送り先とカーネルの入力を照合した。第7層・8群の{cap['total_range_records']:,}回の転送で選択されたID集合と実バイトが一致した。実機上のgate/upの転送先は同一位置を順に再使用し、共有側gate出力の範囲がまだ使うtop-k IDの範囲と195,096 B、共有側の活性化出力がFFN入力と1,179,648 B重なる。そのまま前へ移動すれば入力破壊の可能性がある。[実転送範囲](evidence/layer/ranges.json)・[生存範囲と消費順](evidence/layer-plan.json)・[スケジューラの再使用処理]({cu}current/overlays/ggml/src/ggml-backend.cpp#L2095)

## 比較した実装と正しさ

GPUには実GGUFの量子化重みをそのまま用いた。選択側のgate/upはIQ2_S、downはIQ3_XXS。共有側のgate/downはQ6_K、upはQ8_0。既存と同じCUDA・ggmlライブラリで、絶対位置98,304からの128トークン・各6 expertを処理した。計時の始点は入力・ルート・係数・CPU上の固定済み重みが準備できた時点。末尾は選択側と共有側を加算し、GPUの完了を確認した時点。モデルロード、ルータの実行、正しさのための出力読出しは別時計である。

- `native_serial` は元のコピー順を再現する。選択gate転送・計算→up転送・計算・活性化→down転送・重み付き合算→共有gate/up・活性化→共有downと最終加算まで同じ計算ストリームで進める。
- `serial` は最初のgate転送だけ別の投入スレッドとDMAストリームに移し、終了を待って元の順で計算する。
- `early_serial` はgate転送を待ってから共有側の独立部分を先に計算する。
- `overlap` は上と同じ演算順で、専用スレッドがgate転送を投入している間に共有gate/up・活性化を先に投入する。共有downと最後の加算は選択側の合流後に実行する。

先行試行の最後の消費完了をイベントで待ってからDMAを開始し、最初のgate転送をすべて投入して完了イベントを記録した後に、計算ストリームがそのイベントを待つ。後続のup・downへの上書きは消費側と同一ストリームで順序付けた。共有側の早い中間値3本には専用の領域計 **3.375 MiB** を確保した。全方式で同じ物理expertステージ1個を使った（{j(E/'timed/memory.json')['buffers']['expert_staging']:,} B）。AからBへ移る際の全expertバッファ複製は0。全モデルへの統合時に必要になるメモリピークは未測定。GPUには局所FFNだけを載せ、各方式の演算グラフ・テンソルを同じプロセスのウォームアップで準備した。[局所ランナー](hardware/instrument/local.cpp)・[実機の配置記録](evidence/layer/graphs.json)・[CUDAのストリームとイベント](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#asynchronous-concurrent-execution)

合流出力 **655,360個のFP32値** は4方式とも、採取した実モデル参照とバイト一致、不一致0・最大絶対差0だった。選択側合算655,360値、共有側活性化294,912値も同じ結果だった。初期の計時64試行と確認計時128試行の全回で合流出力を実モデルの値と比較した。読み戻しは各計時の後に実施した。公開データでは全モードの代表合流出力を実モデル参照と直接比較できる。[全要素の照合](evidence/timed/quality.json)・[代表出力](evidence/timed/overlap-joined.f32)

## 再現できた並行実行

各方式のトレースは1試行ずつ。全ストリームで結合したGPU区間を使い、一つの記録を二重に足していない。対象コピーはホストの投入窓・投入スレッド・correlation IDで識別し、85件のサイズ列が採取済みgate転送に順序どおり一致することを確認した。共有の7カーネルもCPU投入窓の対応する起動APIから追った。CUPTIのスレッド識別子とLinuxのTIDの対応は、各専用投入区間とAPIで照合した。

| 方式 | gate転送のGPU実行 ms | 共有カーネル ms | この2種類の交差 ms | 全コピーと全カーネルの交差 ms |
|---|---:|---:|---:|---:|
{trace_row('元の順序・単一ストリーム',tr['native_serial'])}
{trace_row('専用DMAで直列',tr['serial'])}
{trace_row('共有を前に移して直列',tr['early_serial'])}
{trace_row('候補・別ストリームで並行',x)}

対象gate重みは{int(x['gate_bytes']):,} B。FFN全体の3射影で用いた重み転送は{int(x['actual_routed_h2d']):,} Bで、末尾の最大512 Bもそのまま含む。CUDA内部の小さいHtoDを合わせた観測量は全4方式で{int(x['total_h2d_bytes']):,} Bだった。候補が隠せたのは約50.6 msのgate転送のうち0.326 ms。共有側の同時実行は成立したが、同層のattentionはルート確定より前にある。今回隠せた時間をattention全体に適用できる根拠はない。

独立バッファへの64 MiBのpinned HtoDと別ストリームの小カーネルを使った陽性対照では **{s['positive']['overlap_ns']/1e6:.3f} ms** の交差を検出し、コピー内容とカーネル結果も確認した。陽性対照と局所FFNのトレースは、ともにCUPTI欠落通知0。[カーネル・コピーの生記録](evidence/trace/activity.bin.gz)・[陽性対照の記録](evidence/positive/activity.bin.gz)

## トレースなしの合流完了時間

初回の専用DMA直列／並行比較12対では、組内差中央値 **{s['initial']['comparisons']['primary']['savings_ms']['median']:+.3f} ms**、候補が速い組は7/12。対照と同程度の変動だったため、元の単一ストリーム順と候補を直接比べる確認計時を追加した。追加計時はウォームアップ後にABBA／BAABを同数とし、32ブロックを固定シードで混合。各方式2回の平均を取ってブロック内で差を求めた。差は「参照の時間から候補の時間を引いた値」で、正値が短縮。列ごとに中央値を計算している。

| トレースなしの比較 | 4実行ブロック数 | 参照の中央値 ms | 候補の中央値 ms | 組内差中央値 ms | 組内差の中央50% ms | 正の差 |
|---|---:|---:|---:|---:|---:|---:|
{c_row('元の単一ストリーム／候補',comp)}
{c_row('共有を前に移した直列／候補',matched)}
{c_row('単一ストリーム同士',noise)}

元の順序と比べると候補が速いブロックが多数だったが、中央値0.264 msは同方式同士でも出る揺れの範囲にある。共有側の演算順を候補と揃えた直列対照との比較では、候補が中央値{abs(matched['savings_ms']['median']):.3f} ms遅かった。局所の並行化ができたという判断と、エンジンを変更してユーザーの待ち時間を短縮できるという判断を分けた。全モデルのtok/s改善は未測定。[初期計時の全試行](evidence/timed/measurements.json)・[順序反転による全試行](evidence/confirm/measurements.json)

## 次に調べる価値がある転送量

ルータが実際に選んだユニークexpert数は8群の順で {', '.join(str(n) for n in cap['unique_experts'])}。独立な4組について、一方の群で読み込んだexpert重みをもう一方が使い切るまで保ち、選択集合の和を一度だけ転送できる場合のバイト数を算定した。隣り合うIDをまとめ、実装どおりの末尾余白を各射影に含めた。

| 128トークンの組 | 各群のユニークexpert | 共通expert | 和集合 | 共通分による削減候補 GB |
|---|---:|---:|---:|---:|
{reuse_table}

この1層に限ると、実測転送 **{re['current_actual_bytes']/1e9:.3f} GB** に対し、和集合の推計は **{re['hypothetical_paired_bytes']/1e9:.3f} GB**、差は **{re['possible_saved_with_padding']/1e9:.3f} GB（{re['possible_fraction']*100:.2f}%）**。IDの積集合から余白を除いて求めた重み本体は{re['payload_only_possible']:,} Bである。2群をこの順序で実行する実装・所要時間・追加中間メモリは今回未検証。次に一つ試すなら隣接2群の実入力を使い、この削減候補が同じ合流出力までの短縮として残るかを見る。先の群のattention、DSV4圧縮、SWAの順序と既存保存点の互換性も条件になる。

## 実機状態と検算

Xeon E5-2697 v2 ×2、512 GiB、Tesla PG500-216。採取は専用スロットの1,048,576枠、ubatch 128、24/24、しきい値128/128。GPU 150 W・ECC有効、ファン上限70%、ホスト64 GiB予約の既存保護を使った。局所ランナーの初回は共有重みを準備するときにCUDAがコピーを拒否した。ページ単位の登録が共有重みの一部分にも掛かっていたため、計時前の共有重みロードだけを別の一様なホスト領域から行うよう修正した。失敗した初回の計時個票は0件で、モデルでの1,024 ID採取は1回だけである。

通常APIは時間枠開始から **{int(f['normal_return_seconds']//60)}分{f['normal_return_seconds']%60:.0f}秒** で元の24/24・しきい値64/64へ復帰した。RAM保存点8個、既存ディスク画像14個、枝のhead・base・処理済みIDを照合し、新規ディスク画像は0。再開位置は `continue-dec01` の `prefix-98304`。[終了時点の照合](evidence/final.json)

配布ZIPで `python3 -B replay.py` を実行すると、モデルとGPUを使わず、前回の投入順、今回のルートと範囲、ビット一致、GPU上の交差、計時ブロック、再利用候補量を再計算できる。
"""
    (R/'RESULTS_JA.md').write_text(text)
if __name__=='__main__':render()
