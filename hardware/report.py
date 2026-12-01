"""Render a Japanese report from the verified current-run inputs, trials and final receipt."""
from constants import *
from statistics import median
from datetime import datetime
from zoneinfo import ZoneInfo
def main():
    s=j(E/'summary.json');t=s['timing'];final=j(E/'finish.json');arm=t['arms'];p=t['paired'];q=s['short_route'];rr=s['restored_1024']
    trace=s.get('trace');extra=j(E/'extra.json') if (E/'extra.json').exists() else {}
    abort=j(E/'abort.json') if (E/'abort.json').exists() else {}
    primary=next(p for p in (E/'trials').glob('quality-*') if len(list(p.glob('*/current-A.json')))==8)
    def ttl(m):
        if trace:return trace[m]['routed_HtoD'],trace[m]['routed_copies']
        if m=='A':return None,None
        r=s['actual_group_check'][m];return sum(r['bytes']),sum(r['count'])
    rows=[]
    for m,name in [('A','通常順'),('S','2群を揃え、群別に再送'),('U','同じ順序で共通重みを1回転送')]:
        n,k=ttl(m);device=f"{trace[m]['routed_GPU_copy_ms']:.2f}" if trace else '未確認'
        rows.append(f"| {m}　{name} | {arm[m]['native_ms']/1000:.3f} | {arm[m]['first_visible_ms']/1000:.3f} | {n:,} | {k} | {device} |" if n is not None else f"| {m}　{name} | {arm[m]['native_ms']/1000:.3f} | {arm[m]['first_visible_ms']/1000:.3f} | 未確認 | 未確認 | 未確認 |")
    title='第7層で共通expertを再利用する実モデル統合試験'
    text=f'''# {title}

第7層で隣接する2群の重みを共用できた。第7層だけを明示的に区切った最初の候補は、通常順に対して256トークンのprefillが6ブロックすべてで遅く、組内差の中央値は **{abs(p['A-U']['native_ms']['median_saved']):.1f} msの増加**だった。通常APIは従来の構成で運用する。

## 実際の入口から見た速度

| 方式 | prefill中央値（秒） | リクエストから最初の表示内容（秒） | 第7層の選択重みHtoD（B） | 転送回数 | 別トレースのコピー時間（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
'''+ '\n'.join(rows)+f'''

本番モデルの専用テキストAPIを使った。各試行の直前に639 ID分の専用KVを復元し、同じ256 IDを新規に評価した。各群は128 ID、対象は第7層の3射影。先頭の128 IDは絶対位置639～766、後半は767～894に対応する。速度欄はフックをロードしない実行で、各条件1回のウォームアップ後、A・S・Uの全6順列を1回ずつ測った。全18試行の最初の生成IDは987。表示時間はローカルUnixソケットのストリーミングAPIで、ユーザーのブラウザは計測範囲に含まれない。

- 2群を揃えて群別に送るSはAより中央値 **{abs(p['A-S']['native_ms']['median_saved']):.1f} ms遅い**。この差にはグラフ構築、配置、同期、バッファ寿命などが含まれる。
- 共通重みを1回にまとめるUはSより組内中央値 **{p['S-U']['native_ms']['median_saved']:.1f} ms速い**。短縮は{p['S-U']['native_ms']['positive']}/6ブロック、範囲は{min(p['S-U']['native_ms']['range']):+.1f}～{max(p['S-U']['native_ms']['range']):+.1f} ms。
- UをAと直接比べると、遅延の範囲は{abs(max(p['A-U']['native_ms']['range'])):.1f}～{abs(min(p['A-U']['native_ms']['range'])):.1f} ms。組内差の中央値と各方式の中央値の引き算は異なる。Uで組み合わせたグラフの構築・準備は中央値{s['median_candidate_phases_ms']['U']['prepare_ms']:.1f} ms、続くアロケータ呼び出しは{s['median_candidate_phases_ms']['U']['allocate_ms']:.1f} msだった。この時計だけでSとAの差額全部は説明できない。

## 転送とGPU領域

2群で選ばれたexpertは{q['unique'][0]}個と{q['unique'][1]}個。共通{q['shared']}個、和集合{q['union']}個だった。GGUFの実幅と最大512バイトの末尾余白を含む。Sは別々の範囲を両群の計算前に転送する。Uはその和集合を同じ読み取り順で使う。
'''
    if trace:
        a,u=trace['A'],trace['U']
        text+=f'''
CUPTIの実転送は第7層で **{a['routed_HtoD']-u['routed_HtoD']:,} B、{100*(1-u['routed_HtoD']/a['routed_HtoD']):.2f}%減**。各コピーをホストの送信区間・CUDA相関ID・GGUFファイル内のオフセットと照合した。同じ計算順のSとUのコピー時間差は{trace['S']['routed_GPU_copy_ms']-u['routed_GPU_copy_ms']:.2f} ms。全リクエストのHtoDはA {a['all_HtoD']/1e9:.3f} GB、U {u['all_HtoD']/1e9:.3f} GB。通常の出力1行設定でも、3方式の末尾129,280語彙がすべてバイト一致した。GPUトレースは方式ごとに1回で、上表の時間比較とは独立している。
'''
    if (E/'extra-transfers.json').exists():
        h=j(E/'extra-transfers.json');large=h['large_copy_events']['U']; diff=h['A_S_extra_bytes']
        text+=f"\n全転送をサイズごとに比較すると、S/Uで {large[0]['bytes']:,} Bの一括転送が各1回出現した。通常順では0回だった。SはAより合計{diff:,} B多く、Uが第7層で省いた分を差し引いても、Uの全HtoDはAより{trace['U']['all_HtoD']-trace['A']['all_HtoD']:,} B多かった。3方式のGPUカーネル数は各{trace['A']['all_gpu_kernels']:,}本、DtoHの総量も一致した。\n"
    if (E/'next-recomputed.json').exists():
        nxt=j(E/'next-recomputed.json');prev=nxt['old'];fix=nxt['one-boundary'];base=nxt['off']
        text+="\n### 追加で計測した次の射影の転送境界\n"
        for fb in prev['fallback']:
            text+=f"\n全テンソル転送の直前を記録した結果、実体は `{fb['source']}`（{fb['bytes']:,} B）だった。元の実行区間の先頭は `{fb['split_head']}`。選択expertだけを送る既存の処理は区間先頭の演算を調べるため、異なる射影を先頭に持つ区間では対象の重み全体を送っていた。\n"
        text+=f"\n同じビルド・同じ専用639 IDの画像・同じ256 IDで、第8層の先頭gateにも境界を設けて比較した。全HtoDは通常順 {base['HtoD_bytes']/1e9:.3f} GB、追加境界オフ {prev['HtoD_bytes']/1e9:.3f} GB、追加境界オン **{fix['HtoD_bytes']/1e9:.3f} GB**。追加境界オンの1億バイトを超えるHtoDは{len(fix['large'])}件。末尾の全129,280語彙は3条件とも既存の正常な出力に一致した。各条件1回のCUPTI付きprefillは同順で{base['native_ms']/1000:.3f}、{prev['native_ms']/1000:.3f}、{fix['native_ms']/1000:.3f}秒。追加修正版について計測器を外した反復、未来側変更、保存・復元一式は未実施。本文の6ブロック比較と保存試験は最初の候補の結果である。\n"
    for m in ('S','U'):
        v=s['actual_group_check'][m]
        assert len(set(v['offsets']))==2 and v['offsets'][0]==v['offsets'][1]
    v=s['actual_group_check']['U']
    text+=f'''
各射影では両群が同じCUDA転送先を読んだ。実グラフのアロケータはgateとupを同位置に置き、downには別位置を割り当てた。統合版の3射影は、過去の局所ランナーで専用に確保した単一領域とは配置が異なる。診断した2群の独立したホスト入力は{v['host_inputs_B'][0]:,} Bと{v['host_inputs_B'][1]:,} B。
'''
    if 'workspace' in s:
        for m,ws in s['workspace'].items():
            text+=f"\n- {m}のスケジューラが報告したCUDA作業領域は "+' / '.join(f"{d['CUDA0']/2**20:,.2f} MiB" for d in ws)+"。"
    mem=s['timed_memory_samples']
    if mem:
        text+=f"\n\n計時18試行内の0.5秒間隔のNVML標本では、最高使用量は{max(v['max_device_used_B'] for v in mem.values())/2**30:.3f} GiB、最小空きは{min(v['min_device_free_B'] for v in mem.values())/2**20:.1f} MiB。デバイス全体の離散標本であり、個々の割当イベントの真の瞬間最大値は未測定。"
    text+=f'''

## 正しさと保存位置

機能オフの旧版・候補ビルドを比較し、さらに同一ビルドでAを反復した。A/S/Uとも前半末尾766、後半先頭767、後半末尾894、追加デコード895の全語彙がビット一致した。各群の第7層FFN出力655,360個と順序付きtop-6も一致。後半128 IDだけを入れ替えると後半のサンプルは変わり、前半のFFN・ルート・語彙分布は不変だった。

固定間隔1,024の正規plannerが返した次の位置は1,024。639から最初の256を2群で処理し、その後の129 IDで保存位置に到達した。最後のIDは絶対位置1,023。A/S/Uの画像はすべて **{rr['size']:,} B、SHA-256 `{rr['sha']}`**。Uの画像を別プロセスで正規復元し、新規7 IDの末尾と続くデコード（絶対位置1,030・1,031）の全語彙も一致した。
'''
    if extra:
        text+='\n専用入力の長さ'+ '・'.join(map(str,extra['short_lengths']))+'で端数を確認した。256以上の対象ケースでペアが一度発動し、255以下と1トークン生成は次群を待たずに完了した。保存直後のライブ状態から続けた場合も復元後と全語彙が一致した。'
        text+=f" 編集の共通prefixは{extra['actual_common']}。自動plannerの次の保存点は{extra['auto_next']}、実機での採取は{'完了' if extra['auto_tested'] else '未実施'}。選択根拠は `{j(E/'auto-plan.json')['selection_evidence']}`。"
    if not abort:
        text+='\n\n修正後のビルドで、2群の処理途中に中断を注入してから復帰する試験は今回の枠では未実施。'
    if abort:
        text+=f"\n\n専用プロセスで両群の下位層を進めたあと、第7層の最初のgateで中断を注入した。失敗後にサーバーが報告した保存可能なID数は{abort['published_ids_after_error']}、検査前に新規の保存画像は{abort['new_images_before_inspection']}個。"
        if 'fresh_epoch' in abort:text+=f" 別プロセスで直前の{abort['reused']} IDへ戻し、{abort['replayed']} IDのみを評価して通常順の全語彙と一致した。"
    text+=f'''

## 検証範囲と運用

実機はXeon E5-2697 v2×2、512 GiB、PG500-216 32 GB、ECC有効、150 W制限。コンテキスト容量は1,048,576、今回の速度比較が扱った履歴は639+256 ID。過去の98,304位置の局所実験で測った92.017 ms短縮と、37層のルートから計算した38.553%の候補削減率は別の条件である。重み共用の対象は40層のうち第7層。追加修正では第8層の転送開始位置も変更した。

初回の診断では通常の1行上限に複数出力を要求し、旧版の専用プロセスが停止した。精度用の最大出力を4行にして再検証した。候補の初期版はビューの作成をデータ読出と数えて拒否し、次の版ではggmlの転送区間の境目で拒否した。実データの読者を追跡し、3射影の転送区間を明示した後の結果を上に掲載した。過去の失敗と修正後の各実行ライブラリは `evidence/diagnosis.json` に保存した。

通常APIは{datetime.fromtimestamp(final['windows'][-1]['to'],ZoneInfo('Asia/Tokyo')).strftime('%H時%M分%S秒')}に正常復帰。最初の保守開始から{int(final['return_from_first_start_s']//60)}分{int(final['return_from_first_start_s']%60)}秒。通常プロファイル・4ライブラリ・24/24を照合し、8個のRAM保存点、14個のディスク画像、枝continue-dec01の98,304位置を確認した。

次の判断材料は、余分な一括転送を解消した版での、計測器を外した反復比較と固定位置での復帰試験になる。残る費用の候補には2群のグラフ準備と配置がある。[前回の第7層局所実験](https://github.com/MangekyoMyan/xeon-moe-lab/blob/63db4e632fdcaf2d806133e8465562fdbaa50e7d/archive/review-handoffs-not-for-readers/2026-12-01-paired-expert-reuse/RESULTS_JA.md)
'''
    if (E/'next-recomputed.json').is_file():
        v=j(E/'next-recomputed.json');old=v['old'];fixed=v['one-boundary'];control=v['off']
        marker='## 実際の入口から見た速度'
        lead=(f"追加試験で第8層のgate重みが丸ごと送られる経路を特定し、そこにも実行区間の境界を設けた。修正後は全モデルのCPU→GPU転送が通常順より **{control['HtoD_bytes']-fixed['HtoD_bytes']:,} B少なく**なった。計測器付きの1回では通常順{control['native_ms']/1000:.3f}秒、修正版{fixed['native_ms']/1000:.3f}秒。安定した速度向上を裏付ける反復データはまだない。\n\n")
        text=text.replace(marker,lead+marker)
    if (R/'pair-full-model.png').is_file():
        marker='## 転送とGPU領域'
        text=text.replace(marker,'![6ブロックの待ち時間の差と第7層のGPU実転送量](pair-full-model.png)\n\n'+marker)
    (R/'RESULTS_JA.md').write_text(text)
if __name__=='__main__':main()
