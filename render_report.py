"""Render the report from raw-recomputed measurements, including any time-limited omissions."""
from compute import *
def med(s):
    return s["median"] if s else None
def f(x,places=2):
    return "未測定" if x is None else f"{x:,.{places}f}"
def middle(s,places=2):return f(med(s),places)
def figures(v):
    return {k:m["measured_ms"]["median"] for k,m in v["operations"].items()}

def make():
    x=j(R/"SUMMARY.json");g=x["growth"];final=x["final"];stage=g["stages"][-1];pos=g["position"];mark=g["mark"]
    z=g.get("restored");budget=final["deadline"];secs=final["until_normal_s"]
    h=["# 保存済みKVの復元と、1時間内で確定できた長文履歴","",
       f"ホストRAMの65,536から **{pos:,}トークン**まで実際に伸ばした。最後の保存点は `{mark}`、枝は `{final['active_branch']}`。通常APIが元の24/24・しきい値64/64に戻るまで{int(secs//60)}分{secs%60:.0f}秒だった。専用CLIは1,048,576枠、batch 1,024、ubatch 128、text-only、専用スロット1、24/24、しきい値128/128、GPU 150 W、ECC有効。初期状態と戻り先は同じ4ライブラリのSHAで照合した。","",
       "## 一巡で処理した履歴","",
       f"起点は実機の `prefix-65536`。初回自動復元と新規処理の最初の進捗で既知の65,536を確認した。要求の実行時間は {stage['wall_s']:.2f} 秒、追加 {stage['new_tokens']:,} IDのprefillは **{stage['native_prefill_tps']:.2f} tok/s**。最後のサンプル済み1 IDは未評価のpendingとして区別した。",""]
    if pos<131072:
        d=g["decision"];h.extend([f"98,304で前半の要求が確定した時点で、残りは{d['remaining_seconds']/60:.1f}分だった。今回の前半実測と復元・復旧時間から、次の32,768 IDは時間枠に収まらないと判断し、この位置で保存した。131,072と後半4区間は未実行。",""])
    h.extend(["| 履歴区間 | native tok/s | 受信時計 tok/s | GPU使用率 / メモリ使用率 %¹ | 電力 W | PCIe受信 / 送信（百万 KB/s）² | プロセスCPU コア相当 | ホストDRAM読込 / 書込 GB/s |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for b in [*x["baseline"]["blocks"],*(b for s in g["stages"] for b in s["blocks"]["blocks"])]:
        if not b["observed"]:
            h.append(f"| {b['start']:,}–{b['end']:,} | 未取得 | | | | | | |");continue
        gpu=b["gpu"];cpu=b["cpu"];dr=b.get("DRAM_GBps",{})
        gb=lambda k:middle(gpu[k],0) if med(gpu[k]) is None else f(med(gpu[k])/1e6)
        h.append(f"| {b['start']:,}–{b['end']:,} | {b['native_tps']:.2f} | {b['receive_tps']:.2f} | {middle(gpu['gpu_util'],0)} / {middle(gpu['memory_util'],0)} | {middle(gpu['power_W'],1)} | {gb('pcie_rx_KB_s')} / {gb('pcie_tx_KB_s')} | {f(cpu['cores'] if cpu else None,1)} | {middle(dr.get('read'))} / {middle(dr.get('write'))} |")
    h.extend(["","¹ NVIDIAのGPU使用率とメモリ活動率。表のハードウェア値は各区間内の標本中央値。CPUはプロセスのuser＋system時間を観測秒数で割った。初期4区間は前回の記録で、CPU時間とIMC帯域は欠測。² nvidia-smiのKB/s欄を100万で割った表示値。IMCはホスト全体のCAS計数で、両ソケットを合算した。最初と最後の8秒は各区間から除いた。前回の進捗と壁時計は保存イベントの時刻で対応を推定し、今回は各進捗で両時計を同時記録した。各区間は一つの要求内の連続観測である。","",
       "経過とともに入力速度がどう変わったかはこの表から読める。GPUの活動率、PCIeの標本、CPU時間は処理が重なる区間を含む。各要素を個別に取り除いた対照実験はしていない。クロック、スロットリング理由、RSS、帯域の有効標本数は集計JSONにある。プロセスの最大常駐量は各採取時点の `status.VmHWM`（バイト）で確認できる。[区間集計](SUMMARY.json)・[プロセスの生記録](evidence/proc.jsonl)","",
       "## 保存と再開","",
       f"今回1枚のサイズは {g['bytes']:,} B（{g['bytes']/2**20:.2f} MiB）。形式から計算したサイズに一致した。新画像の{g['ram_pages']:,}ページすべてがRAMに常駐している。保存要求全体{g['mark_ms']/1000:.3f}秒、ディスク保存・検索{g['mark_phases']['disk_save_or_lookup']/1000:.3f}秒、RAMへの保持{g['mark_phases']['ram_retain']/1000:.3f}秒。対象カタログの全ディスク画像は{g['disk_before']/2**20:.2f}→{g['disk_after']/2**20:.2f} MiB。予算は{g['budget']/2**20:.0f} MiB。全カタログのRAM保持は{final['ram_before']/2**20:.2f}→{final['ram_after']/2**20:.2f} MiB、合計{final['marks']}保存点。元の7つと開始時のディスク画像{final['all_initial_disk_blobs_retained']}個、元の枝のhead・base・全入力IDを最後に照合した。",""])
    if pos==98304:
        projected=29776+40984*256+1308*131072+3840*(131072//2)
        total=g["disk_after"]+projected
        h.extend([f"次に131,072の画像も追加して全保存点を残す場合は、対象カタログで計{total/2**20:,.2f} MiB必要になる見込み。現在の1 GiB予算との差は{(total-g['budget'])/2**20:.2f} MiB。今回この予算は変更していない。",""])
    rs=stage["resources"]
    h.extend([f"新規prefill中のGPU使用メモリは標本最大{rs['peak_sampled_vram_MiB']:,.0f} MiB、GPU温度は標本最大{rs['peak_sampled_gpu_c']:.0f}℃、ホストMemAvailableは標本最小{rs['minimum_available_GiB']:.2f} GiB。これらは{rs['samples']}回の監視標本による値である。",""])
    if z:
        match="ビット一致した" if g["qa"]["bit_exact"] else f"で不一致があった（異なる値{g['qa']['differing_values']}個）"
        h.extend([f"別モデルプロセスの最初の自動復元は**{z['route_ms']/1000:.3f}秒**、うちnative {z['native_ms']/1000:.3f}秒。モデルのopenからnative readyまで{z['model_ready_s']:.2f}秒、復元RPC全体{z['recover_RPC_ms']/1000:.3f}秒、openからmanager readyまで{z['engine_open_to_manager_ready_s']:.2f}秒。既知IDの再処理は0。ライブ状態と復元後に同じ{g['suffix']} IDを追記し、本文はどちらも「{g['answer']}」、全{g['qa']['vocabulary']:,}語彙 × {g['qa']['whole_FP32_rows']}行のFP32スコアが{match}。この試験の問いは状態復元の同等性を調べるものだった。[最初の自動復元](evidence/open-return.json)",""])
    h.extend(["専用CLIと共通のランチャー、保存カタログ、画像形式を利用した。今回の試験用の `mark --keep-existing-images` は、保存時に開始前の未pin画像も保護する。実際のステージファイルの長さが予算を超えれば、SQLiteの公開処理を取り消す。元の保護機能も含む39件が通った。[テストログ](evidence/regressions.txt)","",
              "## 32k・64kの読出しとSHA-256",""])
    c=x.get("components",x.get("offline",{}))
    if (E/"retry-pending.json").exists():
        h.extend(["独立カタログでの最初の試行は、測定器の起動記録ファイル名がランチャーと合わず、成分比較に入る前に終了した。参照先を修正した。98,304までの長文計算は一巡のみ。時間枠に合わせた試行数と採取できた位置を以下に示す。",""])
    if c:
        actual="components" in x
        h.extend([("温まった同一のtmpfsファイルを使い、通常のrecoverと3つの対照を同一managerの同一スレッドで順序を回して測った。各サイズのcheckout、ticket、読み込みバッファ準備、初回自動復元は別計時。" if actual else "時間枠内で別プロセスが行った成分試験。今回の実recoverとの同時条件の比較は未測定。"),
              "","| 画像 | 回数／成分 | 実recover内の読出し＋SHA ms | 同じ検査関数の読出し＋SHA ms | 読み出すだけ ms | 読込済みメモリのSHA ms |","|---|---:|---:|---:|---:|---:|"])
        for k,group in c.items():
            v=figures(group);nn=group["operations"]["F"]["measured_ms"]["n"]
            h.append(f"| {int(k):,} | {nn} | {f(v.get('A'))} | {f(v['F'])} | {f(v['R'])} | {f(v['H'])} |")
        h.extend(["","Hはあらかじめ読み込んだイミュータブルなバッファ、Rは256 KiBのバッファを再利用するreadinto。Hの準備と検査は集計外に個別記録した。各区間は単純に加算できない。全画像を1回ハッシュした後、同じFDの先頭へ戻ってヘッダとIDだけを読む。[個票](evidence/"+("bench-trials.jsonl" if actual else "offline-components.jsonl")+")",""])
        if all(figures(v)["R"]<.4*figures(v)["F"] and figures(v)["H"]>.6*figures(v)["F"] for v in c.values()):
            h.extend(["RAM上でファイルを読むだけの時間は小さく、先に読んだバイト列のSHAでも検査時間の大半に相当する時間が掛かった。今回の長さではSHA計算が主なコストと整合する。",""])
    else:h.extend(["時間上限のため今回の成分比較は未測定。",""])
    if "paired" in x:
        h.extend(["同じFD、同じ256 KiB、同じ順序のSHA-256で、標準OpenSSLと既存のLibgcryptを実recoverで交互に比較した。差は各組の標準−候補。正値は候補が速かったことを示す。読取途中・同期・commit失敗の保護も検査した。[LibgcryptのAPI](https://www.gnupg.org/documentation/manuals/gcrypt/Working-with-hash-algorithms.html)","",
            "| 入力 | 組数 | ルート中央値 標準 / 候補 ms | 組内差中央値 ms | 候補が速い組 | RPCの組内差中央値 ms | 標準同士の差の範囲 ms |",
            "|---|---:|---:|---:|---:|---:|---:|"])
        for k,pp in x["paired"].items():
            r=pp["route_ms"];ss=r["saved"]["stats"];jit=r["stock_repeat"]["stats"]
            if ss:h.append(f"| {int(k):,} | {ss['n']} | {middle(r['stock'])} / {middle(r['candidate'])} | {ss['median']:+.2f} | {r['saved']['positive']}/{ss['n']} | {middle(pp['rpc_ms']['saved']['stats'])} | {f(jit['minimum'] if jit else None)} 〜 {f(jit['maximum'] if jit else None)} |")
        h.append("")
    if x.get("size_qa"):
        qa=x["size_qa"];count=sum(v["whole_FP32_rows"] for v in qa);equal=sum(v["whole_FP32_rows"] for v in qa if v["bit_exact"])
        h.extend([f"32k・64kの短い追記は前回と同じ22 IDを使用した。標準・候補で採取した全語彙{count}行のうち、前回の対応する入力・位置・実行先とFP32全値を照合して一致したのは{equal}行だった。[スコアファイル索引](evidence/row-index.jsonl)",""])
    if (E/"scratch-release.json").exists():
        sc=j(E/"scratch-release.json")
        h.extend([f"比較用のコピーは元の保存点と異なるinodeに置いた。試験後に比較用のRAM参照を解除し、独立カタログのRAM保持量は{sc['ram']['resident_file_bytes']} B。HDDには再検査用のコピー{sc['disk']['resident_bytes']/2**20:.2f} MiBをこの試験ディレクトリに残した。これらは上記の本体カタログとは別に集計した。",""])
    decision=j(R/"DECISION.json")
    h.extend([decision["ja"],"","## 短い編集",""])
    if x["edits"]:
        h.extend(["独立カタログで旧末尾の途中を編集した。実トークナイザーで共通部分を確認し、固定間隔1,048,576の境界通知を使用した。途中保存は0枚。","",
                  "| 編集 | 共通prefix | 復元元 | 旧ID再処理 | 新ID | 共通prefix復帰 秒 | 最初の本文 秒 | 要求全体 秒 |","|---|---:|---:|---:|---:|---:|---:|---:|"])
        for k,b in x["edits"].items():
            h.append(f"| {'保存点の直後' if k=='edit-at' else '保存点より少し先'} | {b['common']:,} | {b['restored']:,} | {b['old_replayed']} | {b['new_tokens']} | {b['old_prefix_ready_ms']/1000:.3f} | {b['first_text_ms']/1000:.3f} | {b['turn_ms']/1000:.3f} |")
        h.extend(["","保存位置の1 ID手前と、ちょうど終了する空suffixは、候補の距離を事前計算した。長い再prefillを伴う2件は未実行。初版の編集個票には入力全体のSHA-256、件数、復元元、各時計を記録した。12月1日の追補で、共通の65,536 IDを1回と、旧末尾・2種類の変更後の生IDを追加した。同じテンプレートとトークナイザーで再構成した3入力のSHA-256は、初版の各個票と一致した。公開データから共通位置65,536と65,589を再計算できる。[共通IDバイト列](evidence/base-65536.i32le.gz)・[短い末尾とハッシュ](evidence/edit-ids.json)・[検算コード](verify_edits.py)・[編集前の計算](evidence/edit-plans.json)",""])
    else:h.extend(["時間枠内の実測は未取得。",""])
    h.extend(["## 実機での再開と検算","",
       "通常APIは作業開始時の状態で稼働している。保存点を使う際は専用CLIで開く。","",
       "```bash","cd /home/codex/projects/llm-lab/checkpoint-long-context-20261130","./branch ram status --verify","sudo ./branch open --context-tokens 1048576 --ubatch-tokens 128 --text-only","```","",
       "共有ZIPを展開して `python3 -B replay.py` を実行すると、モデルを起動せずに全ファイルのSHA、速度、区間、保存容量、FP32行を検算できる。予備試験と実測は別々に記録した。","",decision["next_ja"]])
    (R/"RESULTS_JA.md").write_text("\n".join(h)+"\n")
    plain=[f"前の65,536トークンを再利用して{pos:,}まで処理し、状態をRAMとHDDに保存しました。元の7保存点も残っています。",
       f"新しい{stage['new_tokens']:,}トークンの計算は{stage['wall_s']/60:.1f}分、{stage['native_prefill_tps']:.2f} tok/sでした。1枚ぶんの追加容量は{g['bytes']/2**20:.2f} MiBです。"]
    if z:plain.append(f"モデルを開いた後の復元は{z['route_ms']/1000:.2f}秒です。モデル起動は別に{z['model_ready_s']:.0f}秒かかりました。")
    plain.extend([decision["ja"],f"通常APIは元の状態で稼働しています。保持中の枝は {final['active_branch']}、保存点は {mark} です。"])
    (R/"EXPLANATION_JA.txt").write_text("\n\n".join(plain)+"\n")
if __name__=="__main__":make()
