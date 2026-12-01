from paths import *
def main():
    a=read(E/'results.json');r=read(E/'review-verified.json');raw=read(E/'cpu-interleaved.json')
    un=a['interleave']['unmodified-fresh']['subsequent'];again=a['interleave']['unmodified-reset']['subsequent'];diag=a['interleave']['sections-fresh']['subsequent']
    f=un['construct'];w=again['reset'];destroy=un['destroy'];res=a['residency'];cpu=read(ROOT/'LIVE_AFTER_CPU.json')
    first=a['interleave']['unmodified-reset']['first']['construct']
    secs=a['interleave']['sections-fresh']['subsequent'];placement=read(E/'recomputed-placement.json')['comparisons']
    text=f'''# 第7層のペア開始時に確保するCPUグラフ管理領域の実測

Xeon E5-2697 v2で、前回の固定版libllamaが提供する `llm_graph_result` のコンストラクタを単独で呼んだ。3個を毎回構築する時間は中央値 **{f['wall_ns']/1e6:.2f} ms**。同じサイズの空グラフを確保済みオブジェクトの正規 `reset()` で作り直す時間は **{w['wall_ns']/1e6:.4f} ms**。初回に必要な合計{int(f['bytes']):,} Bの確保は、後者でも実行している。

この結果から、実験用エンジンで「計算グラフの意味を毎回作り直し、CPUの裏領域だけを保持する」比較に進む価値があると判断した。今回の新規実測はCPU単体。推論要求で回収できる時間の見積りには、通常順・毎回構築する共用版・裏領域保持版の全モデル比較が必要になる。

## 費用の内訳

| CPU0に固定、両ソケットにメモリを交互配置 | 壁時計 | 同じスレッドのCPU時間 | 軽微ページフォールト |
|---|---:|---:|---:|
| 新しい3オブジェクトの構築 | {f['wall_ns']/1e6:.3f} ms | {f['cpu_ns']/1e6:.3f} ms | {int(f['minor']):,} |
| 既に確保した3オブジェクトの空グラフreset | {w['wall_ns']/1e6:.4f} ms | {w['cpu_ns']/1e6:.4f} ms | {int(w['minor'])} |
| 毎回構築した場合の3個の破棄 | {destroy['wall_ns']/1e6:.3f} ms | {destroy['cpu_ns']/1e6:.3f} ms | {int(destroy['minor'])} |

各方式4プロセス、各プロセス12回。表は各プロセス初回を外した44個の3領域合計の中央値。方式順は別プロセス間で交互にした。毎回構築のプロセスごとの中央値は{min(a['process_medians_ms']['unmodified-fresh']):.2f}～{max(a['process_medians_ms']['unmodified-fresh']):.2f} ms。保持側の初回構築は中央値{first['wall_ns']/1e6:.2f} ms。両方式とも反復中のmajor faultは全試行で0だった。

区間別計測は、ハッシュが一致した `llama-graph.cpp` のreset実装に時計を挿入した別のCPU実行で行った。'''
    text+='\n\n| 毎回構築のreset内部（3個合計） | 壁時計中央値 |\n|---|---:|\n'
    for k,l in [('logical_state','論理状態の初期化'),('resize_bytes','CPUバイトvectorのresize、確保と値初期化'),('ggml_init_and_replace','ggml contextの初期化と差し替え'),('empty_graph','空のggml graphの作成')]:
        text+=f"| {l} | {secs[k]['wall_ns']/1e6:.4f} ms |\n"
    text+=f'''
ページフォールトの中央値{int(secs['resize_bytes']['minor']):,}回はバイト領域のresize区間に現れた。区間別計測の壁時計には細かい計時の費用も含まれる。未改変ライブラリの値を主要な比較とした。参考に、NUMAを明示する前にOS既定の配置で行った同CPUの別試行では、毎回構築が{a['default_policy']['fresh']['warm']['wall_ns']/1e6:.2f} msだった。

## メモリと対象

CPUのみ・重みの割当なしでGGUFヘッダーとモデルを照合し、{a['inventory']['loaded_descriptors']:,}個のテンソル記述子、重みデータのポインタがすべて空であることを確認した。DSV4.1の上限式 `max(128 × 40, 32 × テンソル数)` とペア経路の条件（バックエンドサンプラーなし、訓練なし）を使った。この計算で群ごとの上限は{a['inventory']['limit']:,}、結合分は{2*a['inventory']['limit']:,}ノードとなる。モデル推論内で使われる実上限との最終照合は統合実験で行う。

1群目・2群目それぞれ14,406,128 B、結合分28,811,440 B、合計{f['bytes']/2**20:.2f} MiB。別の4プロセスでmincoreとsmaps_rollupを読み、3領域を保持している時点の匿名メモリ増加は中央値{res['anon_delta_when_reset_B']/2**20:.2f} MiB、RSS増加は{res['rss_delta_when_reset_B']/2**20:.2f} MiB。3個を通常のデストラクタで解放した後の匿名メモリ増加は{res['anon_delta_after_destroy_B']/2**20:.2f} MiBだった。

CPU実行は単一スレッド、THP無効、CPU0、メモリはNUMAノード0・1へのinterleave。追加のプロバイダ確認で実マップのパス・inodeとハッシュを照合した。VRAMやKVを保持・変更する測定は含まれない。通常APIは同じプロファイルで稼働している（確認時PID {cpu['pid']}）。

## 外部レビューを照合した結果

元配布の392個のGit blobと配布側のCPU replayを確認し、二つの独立スクリプトの出力も返却JSONとバイト単位で一致した。前回の33.8005 msは、1個の短い合成入力で通常順と共用版を比較した6ブロックの対応差中央値。各方式の中央値の引き算82.0865 msとは集計手順が異なる。

同じ演算順のS（群別再送）とU（和集合を転送）について、第7層の三射影を除く追跡対象の重み14,520件で、送信元・消費者・宛先バッファ記述子・相対offset・対象コピー同士の投入順とGPU実行順が一致した。一方、これらのコピーのGPU時間はUのほうが{placement['S1_to_U1']['GPU_time_delta_ns_right_minus_left']['tracked_other_routed']/1e6:.3f}／{placement['S2_to_U2']['GPU_time_delta_ns_right_minus_left']['tracked_other_routed']/1e6:.3f} ms長かった。間に挟まる演算や転送時刻が異なるため、以前のA対Uの差を宛先配置だけに帰属させる根拠にはならない。

前回の実モデルの診断で、共用版のペア入口から最初の状態適用までは18.908／30.659 ms。今回の単体試験は空グラフを扱い、直前のGPU計算、既存のアロケータ状態、群入力の設定、要求末尾の同期と破棄が実モデルとは異なる。特に確保済みresetは、CPU裏領域の保持候補の動作や品質を実証する試験ではない。通常API向けの採用判断は、同じ新候補内での速度と位置・出力・保存・復帰の一致に基づく。[元の実モデル試験](https://github.com/MangekyoMyan/xeon-moe-lab/blob/{BASE}/RESULTS_JA.md)
'''
    (ROOT/'CPU_RESULTS_JA.md').write_text(text)
if __name__=='__main__':main()
