from lab import *
from datetime import datetime
from zoneinfo import ZoneInfo
from statistics import median

def main():
    t=load(E/'timing-summary.json');tr=load(E/'trace-summary.json');machine=load(E/'finish.json')
    quality=load(E/'quality-pass.json');rec=load(E/'recovery-pass.json');discard=load(E/'discard-pass.json')
    im=load(E/'image-comparisons.json')['comparisons'];future=load(E/'future-change.json')['U']
    rows=tr['cases'];pa=tr['paired_diagnostics'];ref=rows['A1'];fix=rows['U1'];sent=rows['S1']
    delta=t['paired']['A-U']['prefill_ms'];sign=delta['positive_blocks']
    effect='短縮' if delta['median_ms']>0 else '増加'
    description=('全6ブロックで共用版が速かった。' if sign==6 else ('全6ブロックで通常順が速かった。' if sign==0 else f'共用版の短縮は{sign}/6ブロックで、対応する短縮率の中央値は{delta["median_percent_of_first"]:.2f}%。'))
    src=load(ROOT/'PLAN.json');mem=load(E/'sensors-summary.json')
    byte_saving=ref['all_HtoD']['bytes']-fix['all_HtoD']['bytes']
    note=[f'''# 第8層の転送境界を直したDeepSeekで速度と保存・復帰を検証する

第7層のexpert重みを共用したUを通常順Aと比較した。639トークンから同じ256トークンを追加したとき、6ブロックの対応差の中央値は **{abs(delta['median_ms']):.2f} msの{effect}**。{description}通常APIは従来構成で復帰した。

本試験では第8層のgateの前で実行区間を分ける修正を全条件に適用し、失敗時の未確定KVの破棄も同じ候補で検証した。診断のGPU実記録では、通常順から共用版へ変えたときのリクエスト全体のCPU→GPU転送量は **{byte_saving:,} B減少**した。

## 利用時の速度

| 方式 | prefill中央値 | 最初の表示内容まで | 入力処理速度 |
|---|---:|---:|---:|''']
    for m,name in [('A','通常順'),('S','2群を揃えて群別に再送'),('U','同じ順序で重みを共用')]:
        v=t['arms'][m]
        note.append(f"| {m}　{name} | {v['prefill_ms']/1000:.4f} 秒 | {v['first_visible_ms']/1000:.4f} 秒 | {256000/v['prefill_ms']:.2f} tok/s |")
    note.append(f'''
各条件の最初の1回をウォームアップし、その後は3方式の全6順列を事前に決めた順で実行した。計18試行のそれぞれで639 IDを専用画像から復元し、新規256 IDと最初の生成1トークンを確認した。復元とモデル起動はprefill時計の外に置いた。表示時間は専用Unixソケットのクライアントで、ネットワークやブラウザ描画は測定範囲外。主速度ランは通常の出力1行を使用し、追加観測ライブラリとCUPTIをロードしていない。温度保護と0.5秒の資源標本は全条件で動作していた。

| 同じブロック内で先の方式の時間から後の方式の時間を引いた値 | 中央値 | 範囲 | 後の方式が速かった回数 |
|---|---:|---:|---:|''')
    for k,desc in [('A-U','A－U　共用による純短縮'),('S-U','S－U　同じ順序で転送を共用する効果'),('A-S','A－S　2群を揃え再送した場合')]:
        v=t['paired'][k]['prefill_ms']
        note.append(f"| {desc} | {v['median_ms']:+.2f} ms | {v['min_ms']:+.2f} ～ {v['max_ms']:+.2f} ms | {v['positive_blocks']}/6 |")
    note.append("各方式の時間の中央値と、同じブロック内で取った差の中央値は別の統計量である。速度の判断には後者を使った。")
    by=delta['by_request_order']
    note.append(f"\nAを先に実行した3ブロックのA－Uの中央値は{by['A first']['median_ms']:+.2f} ms、Uを先にした3ブロックは{by['U first']['median_ms']:+.2f} ms。同一プロセス・同一入力での記述値である。")
    warm=t['warmup']
    note.append(f'''
各条件の最初のprefillは、順にA {warm['A']['prefill_ms']/1000:.3f}秒、S {warm['S']['prefill_ms']/1000:.3f}秒、U {warm['U']['prefill_ms']/1000:.3f}秒だった。同じプロセスが直前の予約済み領域を引き継ぐ。Uの通常の完了レシートにあるグラフ準備は中央値{t['phases']['U']['median']['prepare_ms']:.2f} ms、割当と配置検査は{t['phases']['U']['median']['allocate_check_ms']:.2f} ms。A側にも準備が必要なので、この合計を削減可能量とするには追加の根拠が要る。
''')
    if (ROOT/'paired-time.png').exists():note.append('![ブロック内prefill差とCUPTIの順序別コピー時間](paired-time.png)')
    note.append('''
## 実転送と残りのコピー

別の専用プロセスをA/S/Uでウォームアップし、A→U→S、S→U→Aの順で活動を収録した。第7層のgate・up・downについて、実ルートから再構成したGGUF範囲と末尾余白、ホストの投入区間、GPUコピー、両群の消費順を照合した。

| 条件 | 第7層の選択重み | 回数 | 全リクエストのCPU→GPU転送 | コピー時間合計 |
|---|---:|---:|---:|---:|''')
    for k in tr['labels']:
        v=rows[k]
        note.append(f"| {k} | {v['target']['bytes']:,} B | {v['target']['copies']:,} | {v['all_HtoD']['bytes']/1e9:.6f} GB | {v['all_HtoD']['gpu_ns']/1e6:,.2f} ms |")
    note.append('''
第7層の選択重みを除いたコピーの時間を、実行順の異なる2組で比較した。以下の「残り」には第7層に関係する他の小さい転送も含まれる。

| 診断の順序 | 第7層のコピー短縮 A－U | 残りのコピー時間 U－A | 全CPU→GPUコピー短縮 A－U | 同じサイズだった時系列上の位置 |
|---|---:|---:|---:|---:|''')
    for k in ('A1-U1','A2-U2'):
        v=pa[k];total=rows[k.split('-')[0]]['remaining']['copies']
        note.append(f"| {v['order']} | {v['L7_saved_ms']:+.2f} ms | {v['remaining_U_minus_A_ms']:+.2f} ms | {v['all_HtoD_saved_ms']:+.2f} ms | {v['same_size_at_index']:,}/{total:,} |")
    d=pa['A1-U1']
    note.append(f'''
全{tr['rows']:,}件のCUPTI生記録で欠落{tr['lost']}件。GPU上のコピーと対応付けたGGUF範囲は6要求合わせて{tr['joined_GGUF_uploads']:,}件。A1とU1で、第7層の三射影を除き「同じ層・射影・群に対する同じファイル／offset／バイト数」で対応した選択重みは{d['matched_source_ranges']:,}件、{d['matched_other_bytes']:,} B。宛先のバッファ識別子は{d['same_buffer_descriptor']:,}件で同じだったが、バッファ内のステージ先頭offsetが同じ組は{d['same_stage_relative_offset']:,}件だった。演算順と配置が同時に変わるため、残りの時間差をどちらか一方へ帰属させるには追加の対照が必要になる。各コピーの合計時間の差は元々一つのリクエストの内訳で、何万回もの独立ベンチマークを意味しない。
''')
    b=tr['byte_balance'];assert all(row['recopy_minus_ordinary_B']==0 and row['other_net_B']==0 and row['no_extra_bank'] for row in b.values())
    note.append(f"\nどちらの順でもSとAの全HtoDは同量、A－Uの純減は{byte_saving:,} B。全量転送へのフォールバックは0件だった。残りのコピーではU－Aが{pa['A1-U1']['remaining_U_minus_A_ms']:+.2f} ms、逆順で{pa['A2-U2']['remaining_U_minus_A_ms']:+.2f} msだった。対象層と残りを合わせると、診断時には全コピーの実行時間が両方の順で増えた。主速度ランの差は上の18試行で直接測った。診断ランは観測器・実行プロセスが異なり、この内訳から主速度ランの全経過を逆算することはできない。")
    note.append('''## 要求のどの区間で差が出たか

以下は別のGPU診断ランのクライアント時計（ms）。行の四区間を足すと、その要求の壁時計になる。GPU活動にはコピーも含む。

| 条件 | 最初のGPU活動まで | GPU活動区間の和集合 | 活動の間の空き | 最後の活動から終了まで | 要求全体 |
|---|---:|---:|---:|---:|---:|''')
    for k in tr['labels']:
        v=rows[k];w=v['wall_parts_ms']
        note.append(f"| {k} | {w['before_first']:.2f} | {w['gpu_union']:,.2f} | {w['internal_gaps']:.2f} | {w['after_last']:.2f} | {v['wall_ms']:,.2f} |")
    note.append('''
同じネイティブ入口からメモリ計画の適用・モデルのグラフ構築・入力設定・スケジューラ割当を測った。Aは二つの128群の実呼び出し時間を合計している。Uの結合グラフ自体を組み立てる追加処理はモデルのグラフ構築の外にある。

| 条件 | 状態適用 | モデルグラフ構築 | 入力設定 | スケジューラ割当 |
|---|---:|---:|---:|---:|''')
    for k in tr['labels']:
        v=rows[k]['sum_separate_phases_ms']
        note.append(f"| {k} | {v['apply']:.2f} ms | {v['build']:.2f} ms | {v['set_inputs']:.2f} ms | {v['alloc']:.2f} ms |")
    note.append('''
上のホスト区間とGPU実行は一部重なる。Aは後半の準備を先行群のGPU投入後にも行える。最初のGPU活動の時刻だけで、グラフ構築費全体やCPU・PCIeの飽和を推定することはできない。各条件の最初の相関済みCUDA API、GPU活動、全語彙を読み出せる時刻、コピーサイズ別・送信元種別の集計は `evidence/trace-summary.json` にある。
''')
    pr=load(E/'prep-summary.json')
    ua=[pr[x] for x in ('U1','U2')];aa=[pr[x] for x in ('A1','A2')]
    note.append(f"\n共通のネイティブ入口から第1群の状態適用を開始するまでは、Aが{aa[0]['native_entry_to_first_apply_ms']:.2f}／{aa[1]['native_entry_to_first_apply_ms']:.2f} ms、Uが{ua[0]['native_entry_to_first_apply_ms']:.2f}／{ua[1]['native_entry_to_first_apply_ms']:.2f} ms。Uの同区間で観測したCUDA APIに入っていた時間はそれぞれ{ua[0]['before_apply_CUDA_API_ms']:.3f}／{ua[1]['before_apply_CUDA_API_ms']:.3f} ms。2群目の入力設定が終わってから結合グラフ準備完了までは{ua[0]['last_set_input_to_combined_prepared_ms']:.2f}／{ua[1]['last_set_input_to_combined_prepared_ms']:.2f} msだった。次にCPU側の費用を絞るなら、ペア開始直後に2群と結合グラフ用に確保・初期化するメタデータ領域と、スケジューラのリセットを個別に測るのが適切である。")
    first=im['from639'];mid=im['inside895']
    note.append(f'''## 正しさ、保存と中断

- 旧正常版を別途ロードし、新候補Aの4か所の全語彙と照合した。新候補のA/S/Uでは前半末尾766、後半先頭767、後半末尾894、追加デコード895の各129,280語彙、および両群のFFN各655,360要素・順序付きtop-6がビット一致した。後半128 IDだけを入れ替えると、後半のFFNは{future['layer7-767.f32']['different']:,}要素、ルートは{future['layer7-767.ids']['different']}/768が変わり、先行群のFFN・ルート・語彙は一致した。
- 639開始ではS/Uのペアが1回発動し、256＋129 IDを処理して1,024で保存した。895開始では、ペアを組むと途中に保存点が来る。全方式とも発動0回で129 IDを処理し、1,024で保存してから残り127 IDを続行した。両ケースのA/S/Uをそれぞれ別ファイルに残し、6個の画像すべてが{first['bytes']:,} B、同じSHA（`{first['sha256']}`）で、ファイル本体も照合できた。
- 1,024のライブ状態からの続行と、別プロセスへ正規復元後に新規7 IDを処理した位置1,030・続く1,031の全語彙が一致した。1/127/128/129/255/256/257 IDでの端数と、新しい入力の後半変更、編集共通prefix954も確認した。autoで今回選ばれた根拠は `{quality['auto_reason']}`。
- 中断は修正済みの専用スロットで行った。第7層の最初のgateで要求が明示的に失敗し、診断ログの書込みも失敗した。スロットは待機に戻り、エラー直後の新規画像は0、検査用保存でサーバーが報告した確定ID数は{discard['committed_ids_after_error']}。元の639画像はID列・SHA・サイズが一致した。fresh processで639を復元し、失敗したものと同じ256 IDをUで再実行した。ペア発動{rec['pair_activations']}回、通常順と4か所の全語彙・両群のFFN・ルートが一致した。
- KV消去関数そのものが例外を返した場合に専用ワーカーを終了する分岐はCPU単体テストで検証した。実機の中断試験ではKV消去を正常に完了させた。
''')
    timing_samples=mem['timed_requests']
    measured=[s for k,s in timing_samples.items() if k.startswith('b') and s['samples']]
    ext=lambda k,i,fn:fn(s['ranges'][k][i] for s in measured if k in s['ranges'])
    def readings(key):
        lo,hi=ext(key,0,min),ext(key,1,max)
        return str(lo) if lo==hi else f'{lo}～{hi}'
    note.append(f'''## メモリと実行環境

Xeon E5-2697 v2×2、512 GiB、PG500-216 32 GB、ECC有効、電力上限150 W、ファン上限70%。コンテキストの確保容量は1,048,576。速度比較で評価した内容は639＋256 IDである。

スケジューラの確保済みGPU作業領域は、Aの各群で{ref['workspace'][0]['cuda']/2**20:,.2f} MiB、Uは{fix['workspace'][0]['cuda']/2**20:,.2f} MiB。Aの両群は順次同じ領域を使う。主要18試行内に取得したNVML標本は計{sum(s['samples'] for s in measured):,}件。デバイスの最小空きは{ext('device_free_B',0,min)/2**20:.2f} MiB、最高使用量は{ext('device_used_B',1,max)/2**30:.3f} GiB。SMクロック{readings('sm_MHz')} MHz、メモリクロック{readings('memory_MHz')} MHz、GPU温度{ext('gpu_C',0,min)}～{ext('gpu_C',1,max)} ℃。PCIeリンクの標本はGen{readings('pcie_generation')}、幅x{readings('pcie_width')}だった。NUMA方針とスレッドごとのCPU割当は各起動時の記録にある。''')
    note.append("\n前回は境界オフの候補を含むプロセスで4,746.69 MiBまで予約されていた。今回は最初から第8層境界を有効にして起動し、A/S/Uの診断6要求すべてで4,494.08 MiBだった。同じウォームプロセスでの予約済み領域を測った結果である。")
    if (E/'allocation-summary.json').is_file():
        ma=load(E/'allocation-summary.json')
        note.append(f"\n別の割当専用ランのCUPTI MEMORY2記録は{ma['memory_records']:,}件、DEVICEの割当{ma['device_alloc']:,}、解放{ma['device_release']:,}。収録した割当から復元できる高水位は{ma['tracked_high_water_B']/2**30:.3f} GiB。記録開始前から存在しイベントに登場しない領域、ドライバ予約、終了後のワーカー解放はこの高水位の外にある。NVMLの装置全体の使用量との差は、そのまま個別テンソルのサイズではない。")
    stamp=machine['return_from_first_start_s'];end=datetime.fromtimestamp(machine['windows'][-1]['to'],ZoneInfo('Asia/Tokyo'))
    note.append(f'''
最初の起動では試験側がメインスレッドにも起動時の24コア全体が割り当てられると仮定して停止した。実際の設定はスレッドごとの固定なので、起動引数・リーダー・各スレッドを個別に確認する検査へ修正した。この初回は推論を送信していない。診断用の時間収録では、トークンを持たないメモリ更新でも安全に記録できるよう、最初のCUPTI実行前に観測ライブラリを修正した。候補の推論バイナリと速度試行の順序は全比較で同じである。

通常APIは{end:%H時%M分%S秒}に正常復帰した。最初の保守開始から{int(stamp//60)}分{int(stamp%60)}秒。通常プロファイルと4ライブラリ、8 RAM保存点・14ディスク画像、continue-dec01の98,304位置を照合した。今回の速度比較はモデル全40層のうち第7層一か所を共用する短いprefill試験である。[前回の統合実験](https://github.com/MangekyoMyan/xeon-moe-lab/blob/{BASE}/RESULTS_JA.md)・[旧トレースの残余転送解析](https://github.com/MangekyoMyan/xeon-moe-lab/blob/{REVIEW}/REVIEW_JA.md)
''')
    (ROOT/'RESULTS_JA.md').write_text('\n'.join(note))
if __name__=='__main__':main()
