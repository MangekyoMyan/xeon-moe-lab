"""Build the Japanese report from the independent input, allocation, CUDA and timing receipts."""
from paired_metrics import *
def render():
    s=j(R/'SUMMARY.json');fixture=j(E/'fixture-plan.json');mem=s['memory'];tr=s['trace']['trials'];q=s['quality'];f=j(E/'final.json')
    prior=j(E/'previous-independent.json');receipt=j(E/'review-verified.json');anc=s['ancillary'];t=s['timing']
    ref,uni,rep=tr['serial'],tr['union'],tr['projection_repeat']
    pp=t['primary']['wall_ms'];g0=t['primary']['group0_device_ms'];g1=t['primary']['group1_device_ms'];pct=s['range_comparison']['ratio_saved']*100
    def mib(x):return x/1024**2
    def ms(x):return x/1e6
    def timing_row(label,a):
        z=a['savings'];return f"| {label} | {z['n']} | {a['reference']['median']:.3f} | {a['candidate']['median']:.3f} | {z['median']:+.3f} / {z['mean']:+.3f} | {z['q1']:+.3f}〜{z['q3']:+.3f} | {z['positive']}/{z['n']} |"
    def flow(label,v):
        return f"| {label} | {v['weight_copy_count']} | {v['weight_bytes']:,} | {v['nonweight_HtoD_bytes']:,} | {v['total_HtoD_bytes']:,} | {ms(v['routed_copy_gpu_union_ns']):.3f} | {ms(v['kernel_only_ns']+v['both_ns']):.3f} |"
    trans=[]
    for label in ('gate','up','down'):
        key='blk.7.ffn_'+label+'_exps.weight'
        b0=sum(b for _,b in fixture['separate_ranges'][0][key]);b1=sum(b for _,b in fixture['separate_ranges'][1][key]);u=sum(b for _,b in fixture['union_ranges'][key]);trans.append(f"| {label} | {b0:,} | {b1:,} | {u:,} | {b0+b1-u:,} |")
    text=f"""# 第7層で隣接する128トークン群のexpert重みを再利用した実測

同じexpertを選んだ二群が、一度送った重みを両方で読み終えてから次の射影に切り替える局所実装を試した。2群のFFN合流が終わるまで、通常順の **{pp['reference']['median']:.2f} ms** から **{pp['candidate']['median']:.2f} ms** に短縮した。順序を反転した12ブロックすべてで改善し、組内差中央値は **{pp['savings']['median']:.2f} ms、{pp['saved_percent']['median']:.2f}%短縮（{pp['reference_over_candidate']['median']:.2f}倍）** だった。実測の選択expert転送は **{ref['weight_bytes']/1e9:.3f} → {uni['weight_bytes']/1e9:.3f} GB**。両群の合流出力は実モデルと全要素ビット一致した。

最初の群のGPU完了は **{g0['reference']['median']:.2f} → {g0['candidate']['median']:.2f} ms**。群0の完了だけを比較すると、候補は全12ブロックで遅かった。長い入力をまとめて処理する次の統合試験へ進める価値がある。普段の推論エンジンの処理順は従来どおりである。

![群0の完了と2群の完了に対する効果を別々に示し、三射影の実HtoDバイトを積み上げた図](paired-experts.png)

## 入力と比較条件

Xeon E5-2697 v2 ×2、512 GiB、Tesla PG500-216。既存の `continue-dec01` の `prefix-98304` を正規の互換性検証でRAMから復元し、既知IDの再入力は0。元の1,024 IDを一度処理し、第7層の**群1**の正規化入力、ルータ係数、選択側合算、共有側活性化、合流出力を取得した。群0には前回公開した実機採取ファイルを使い、その全ファイルを固定配布のSHAと照合した。両回の順序付きtop-6 IDは8群すべてで一致し、転送元ファイルとオフセットを含む第7層の範囲列も一致した。全99,328 IDのSHA-256は `{fixture['input_sha']}`。追加のテンソル読出しは群1で{fixture['new_capture_tensor_read_bytes']:,} B、ルートIDは完了済みのホスト読戻しから取り出した。採取用の評価コールバックが挿入する境界は局所の性能計時に含めていない。[群1の物理入力](evidence/group1/physical-batch.json)・[群1の採取](evidence/group1/receipt.json)・[モデル要求の受領記録](evidence/capture-request.json)

群0は絶対位置98,304〜98,431、群1は98,432〜98,559。各128トークン、1トークンに6個の順序付きexpert。384個のうち群0は123個、群1は113個を選び、両方に出たのは80個、和集合は156個だった。二群のFFN入力と係数・正解出力は各群固有の値を使用した。

- **A・群単位**（`serial`）は群0のgate、up、down、共有側と加算を終え、続いて群1を同じ順に処理する。
- **B・和集合**（`union`）はgateの和集合を1回送り、群0・群1のgateを順に実行する。up、downでも同様に両群が読むまで重みを保持する。共有側と最終加算は各群のdownの後で実行する。
- **C・同じ演算順の再送**（`projection_repeat`）はBと同じ順で計算し、それぞれの群が使う範囲を個別に再送する。演算の並べ替えと転送共有を区別する対照である。

3方式ともGPUの計算ストリームは1本、行列形状は毎回128。選択側はgate/upにIQ2_S、downにIQ3_XXS、共有側はgate/downにQ6_K、upにQ8_0を使った。各トークンのtop-6、係数、加算順は同じ。実GGUFの連続範囲の末尾には、元実装の条件で最大512 Bを加えた。前回試した別ストリームでの共有expert先読みは今回の3方式には含めていない。[局所コード](hardware/instrument/pair.cpp)・[各群の既存演算](hardware/instrument/graphs.hpp)・[GGUFの実寸](evidence/model-layer.json)

## 2群の完了時間と、先に結果が必要な場合の違い

両群のFFN入力・係数・順序付きIDはGPU上、ID列はホスト側でも利用可能、元の重みは固定済みホストメモリにある時点で開始した。範囲リストは毎回その場で構築し、コピー、グラフ投入、終端イベントの完了待ちまでをホストの単調時計で測定した。範囲の構築だけのブロック中央値はA {pp_us(t['primary']['range_build_ns']['reference']['median']):.2f} µs、B {pp_us(t['primary']['range_build_ns']['candidate']['median']):.2f} µs。モデルロード、入力と参照の準備、出力の検証用読戻し、計時個票の書出しは別である。

同一プロセス、同一の二群分の割当でウォームアップした。各4回のABBA／BAABを同数にし、24ブロックの順を固定シードで混合した。各ブロックで方式ごとに2回の平均を取って差を計算。表の列はそれぞれの中央値で、差の正値は候補の短縮を表す。

| トレースなし、両群の完了 | ブロック | 参照 ms | 候補 ms | 組内差の中央値 / 平均 ms | 差の中央50% ms | 正の差 |
|---|---:|---:|---:|---:|---:|---:|
{timing_row('A 群単位 → B 和集合',pp)}
{timing_row('C 同じ計算順・再送 → B 和集合',t['same_order']['wall_ms'])}
{timing_row('A 同士の繰り返し',t['repeat']['wall_ms'])}

主比較の差は{pp['savings']['min']:.2f}〜{pp['savings']['max']:.2f} ms。ABBAのみの中央値は{pp['by_order']['ABBA']['median']:.2f} ms、逆順のみは{pp['by_order']['BAAB']['median']:.2f} msだった。CとBを比べても短縮が残ったので、この局所試験では重みをまとめて送る寄与が大きい。[全計時個票](evidence/timed/measurements.json)・[各ブロックの差](evidence/timing-blocks.csv)

GPU上の各群の完了には、同じストリームの基準イベントから各群の最終加算直後のイベントまでの時計を使った。群0完了は組内中央値で **{abs(g0['savings']['median']):.2f} ms遅延**、群1完了は **{g1['savings']['median']:.2f} ms短縮**。グループ間にホストの中間完了待ちは入れていない。これらは第7層の結果が使える時刻で、対話の最初の文字が出る時刻は全モデルで別途検証が必要である。

## 実際に送ったバイトをCUPTIで確認

機序の確認は計時96実行とは別に、同じ条件で各方式1回ずつ行った。ホストの転送呼出し窓・API種類・correlation IDでCUPTIのデバイス行を結合。実GGUFオフセットから発行した全コピー範囲のサイズと順序を照合した。Bでは各射影の和集合コピー→群0演算→群1演算→次射影の順で、全消費カーネルが次の上書き前に完了している。3方式とも{ref['kernels']:,}件のカーネルを観測し、名前ごとの回数は一致した。選択重みはすべてCUPTIでpinned host → device、同じ計算ストリーム。CUPTI欠落通知は0だった。

| 条件 | 選択重みのコピー数 | 選択重みHtoD B | その他のHtoD B | 全HtoD B | 重みコピー実行 ms | カーネル実行 ms |
|---|---:|---:|---:|---:|---:|---:|
{flow('A 群単位',ref)}
{flow('B 和集合',uni)}
{flow('C 同じ計算順・再送',rep)}

| 射影 | A 群0 B | A 群1 B | B 和集合 B | 削減 B |
|---|---:|---:|---:|---:|
{chr(10).join(trans)}

選択重みの実削減は **{s['trace']['bytes_removed']:,} B（{pct:.2f}%）**。全HtoDでも同じバイト数が減った。小さい内部HtoDはどの方式にも6,144 Bが6回。重みコピーに費やしたGPU時間は1組のトレースで{ms(ref['routed_copy_gpu_union_ns']):.2f}→{ms(uni['routed_copy_gpu_union_ns']):.2f} ms、カーネル時間は{ms(ref['kernel_only_ns']+ref['both_ns']):.2f}→{ms(uni['kernel_only_ns']+uni['both_ns']):.2f} msだった。GPU側の時計とホスト壁時計は別に集計している。[GPU生記録](evidence/trace/activity.bin.gz)・[3方式の発行範囲と物理順序](evidence/trace/measurements.json)

## どちらの群も実モデルと全要素一致

各群の合流出力（5,120×128、655,360 FP32値）を、各群の実モデル参照にそれぞれ照合した。A、B、Cで両方ともバイト一致し、異なる値0、非有限値0、最大絶対差0。選択側合算（各655,360値）と共有側活性化（各294,912値）の段階でも一致した。両群の代表合流出力は別ファイルとして収録してあり、全{pp['savings']['n']*4+8*4+4*4}計時試行では両群を毎回読み戻して一致を記録した。[両群の各段階の照合](evidence/timed/quality.json)・[群0の代表B出力](evidence/timed/union-g0-joined.f32)・[群1の代表B出力](evidence/timed/union-g1-joined.f32)

## 同時に使うメモリ

選択expertの物理作業領域は **{mem['layout']['physical_stage']:,} B** の1個。gateとupはその先頭、downは+{mem['layout']['offsets']['down']['stage_offset']:,} Bから使う。和集合を作るのはコピー範囲だけで、2群の計算は互いに独立した活性バッファを使う。各群には入力2.5 MiB、384幅の実ID backing 0.1875 MiB（有効IDは3,072 B）、ルータ係数3,072 B、三つの選択gate/up/活性化が計20.25 MiB、選択downと係数適用が計30 MiB、5個の加算結果が計12.5 MiB、共有gate/up/活性化計3.375 MiB、共有downと最終合流各2.5 MiBがある。合計は1群{mem['added_DEVICE_peak']:,} B。各方式とも二群分を事前に割り当て、計時中の方式切り替えでexpertバッファを複製していない。

| メモリ専用観測、同一プロセス | 1群 | 2群 | 増分 |
|---|---:|---:|---:|
| CUPTIのDEVICE割当・解放から得た高水位 | {mib(mem['one_group_device_allocation_peak']):.2f} MiB | {mib(mem['two_group_device_allocation_peak']):.2f} MiB | **{mib(mem['added_DEVICE_peak']):.2f} MiB** |
| ウォームアップ後のCUDAデバイス全使用量の標本 | {mib(mem['cuda_one_warm_device_used']):.2f} MiB | {mib(mem['cuda_two_warm_device_used']):.2f} MiB | {mib(mem['cuda_extra_same_process_warm']):.2f} MiB |
| 同じ時点のホストプロセスRSS標本 | {mib(mem['host_one_warm_RSS']):.2f} MiB | {mib(mem['host_two_warm_RSS']):.2f} MiB | {mib(mem['added_host_warm_RSS']):.2f} MiB |

CUDAコンテキスト作成後、重み・活性の割当より前から終了までのCUPTI MEMORY2記録{mem['all_memory_events']}件を収録した。DEVICE種別の18割当と18解放は匿名化した割当ID・文脈・バイト数で全件対応した。重みステージ・共有重み・二群分活性を引いた高水位での他のDEVICE割当は{mib(mem['other_device_allocations_at_peak']):.2f} MiB。DEVICE_STATICの割当、既存コンテキストやドライバ予約はDEVICE列と区別し、デバイス全体の使用量は `cudaMemGetInfo` の標本で示した。元の重みに登録したホスト領域は{mem['host_registered_bytes']:,} Bで、2群目による重みの追加登録は0 B。いずれも局所ランナーでの測定で、約32 GiBのGPUを使う全モデルへ組み込んだときの追加ピークは未測定である。[割当の生記録](evidence/memory/activity.bin.gz)・[時点ごとのGPU・ホストメモリ](evidence/memory/memory.json)・[NVIDIA CUPTIのメモリ記録](https://docs.nvidia.com/cupti/12.9.1/api/structCUpti__ActivityMemory4.html)

## 既存のホスト読戻しで見えた適用範囲

同じ1,024 IDの採取時に、ホストがすでに読み戻していた層0〜36のtop-6 IDを追加のGPU読出しなしで数えた。この37層の8群を元の規則で集計すると{anc['route_based_groupwise_bytes']/1e9:.3f} GBで、前回のCUPTIでexpert幅に合ったHtoDのバイト数と一致した。隣接群0/1、2/3、4/5、6/7が各層で和集合を一度送れるという条件では{anc['route_based_union_bytes']/1e9:.3f} GB、差は **{anc['conditional_saved']/1e9:.3f} GB（{anc['conditional_fraction']*100:.2f}%）の候補量**。この37層の値は実ルートからの算定で、37層一括の転送削減や生成速度を新たに測定した値ではない。[元のホスト側頻度](evidence/group1/host-route-counts.json)・[各層と組の内訳](evidence/multi-layer-estimate.json)

## レビューの再検算と次の判断

受領したGPT Proレビューの2つの独立集計を、前回公開した固定データに対して実行し、両JSONがバイト一致した。前回は共有側7カーネルの交差がgateコピー85件中の最初の1件に集中していた。前回の短縮は16ブロックの中央値+0.264 ms、平均−0.131 msで、既に見送った並行化案の採否は変わらない。低頻度expertをCPUへ移す案は今回の比較に混ぜていない。[前回レビューの追加検算](evidence/previous-independent.json)・[前回固定版](https://github.com/MangekyoMyan/xeon-moe-lab/blob/40da1cb97b443bdff9d968a6e775ce9def059f73/RESULTS_JA.md)

次の確認は短い専用状態での全モデル比較になる。二群を同じ層に揃える待ちと追加の活性を含め、先の群のattention・DSV4圧縮・SWAリング・絶対位置を保ち、全語彙logitsと中断後の復元を照合する。fixed/autoの保存要求位置を跨ぐときは、その位置で全層が揃う従来順を使う。短い入力やdecodeのために次の128トークンを待つ運用にはしていない。全モデルへの処理順切替は今回行っていない。

実機はXeon E5-2697 v2 ×2、512 GiB、PG500-216、GPU 150 W・ECC有効、ファン上限70%、ホスト予約64 GiB。採取用は1,048,576枠、batch 1,024、ubatch 128、text-only、24/24、しきい値128/128。通常APIは時間枠開始から **{int(f['normal_return_seconds']//60)}分{f['normal_return_seconds']%60:.0f}秒** で元の24/24・しきい値64/64と同じ4ライブラリで応答した。保守窓の合計は{f['total_window_seconds']:.1f}秒。8個のRAM保存点と14個のディスク画像、全枝のhead・base・処理済みIDを照合し、新規画像は0。次の再開は `continue-dec01` の `prefix-98304` からである。[最終照合](evidence/final.json)
"""
    (R/'RESULTS_JA.md').write_text(text)
def pp_us(ns):return ns/1000
if __name__=='__main__':render()
