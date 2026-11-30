"""Render the report from independently checked clocks, page counters and saved native receipts."""
from pathlib import Path
import json
R=Path(__file__).resolve().parent;E=R/"evidence"
def j(p):return json.loads(p.read_bytes())
def main():
    s=j(R/"SUMMARY.json");v=s['growth'];g=s['geometry'];q=s['media'];ser=j(R/"SERVICE.json")
    final=j(E/"final-pins.json");entry=j(E/"entry.json");qa=j(E/"release-after.json")
    growth_run=j(E/"growth-turn.json")['run'];therm=s['telemetry'][growth_run]
    mem=[json.loads(l) for l in (E/"process-memory.jsonl").read_text().splitlines()]
    first=[]
    for x in s["first_opens"]:
        first.append(f"| {x['tier']} | {x['model_ready_seconds']:.2f} | {x['initial_autorecover_route_ms']/1000:.3f} | {x['native_ms']/1000:.3f} | {x['first_rpc_ms']/1000:.3f} | {x['open_to_manager_ready_seconds']:.2f} |")
    grouped=[]
    titles={"ram":"ホストRAM","disk":"HDD・ページキャッシュwarm","cold":"HDD・検証前に対象ファイルだけcold","partial-cold":"HDD・一部キャッシュ残留"}
    for k in ('ram','disk','cold','partial-cold'):
        if k not in q:continue
        x=q[k];p=x['phases_medians_ms']
        grouped.append(f"| {titles[k]} | {x['n']} | {x['route_median_ms']/1000:.3f}（{x['route_min_ms']/1000:.3f}–{x['route_max_ms']/1000:.3f}） | {p['catalog_candidates_ms']:.2f} | {p['sha_ms']:.2f} | {p['token_ids_ms']:.2f} | {p['selection_and_checks_other_ms']:.2f} | {p['restore_call_ms']:.2f} | {x['native_median_ms']:.2f} |")
    tt=[]
    for k in ('ram','disk','cold','partial-cold'):
        if k in q:
            x=q[k];tt.append(f"| {titles[k]} | {x['rpc_median_ms']/1000:.3f} | {x['first_text_median_ms']/1000:.3f} | {x['turn_median_ms']/1000:.3f} |")
    blocks=[]
    for x in v['blocks']:
        if x['wall_seconds'] is None:blocks.append(f"| {x['start']:,}–{x['end']:,} | 未取得 | 未取得 | 未取得 | 未取得 |")
        else:blocks.append(f"| {x['start']:,}–{x['end']:,} | {x['wall_seconds']:.2f} | {x['wall_tps']:.2f} | {x['native_progress_seconds']:.2f} | {x['native_progress_tps']:.2f} |")
    alloc=v['mark_phases_ms'];z=v['numerical'][0]
    text=f"""# 常駐KVの解除保護、同じ32K画像の媒体比較、65,536トークンの実機保持

x9ramで1,048,576トークン枠の同じ合成台帳を32,768から**65,536**へ伸ばした。過去の32,768 IDはすべて再利用し、新規に評価したのは32,768 IDだった。新しい完全画像は **{v['bytes']:,} B（{v['bytes']/2**20:.2f} MiB）**。通常API復帰後にも{v['pages']:,}/{v['pages']:,}ページが常駐し、以前の6保存点も保持されている。今回の到達点である65,536の完全画像は `prefix-65536`、次に開く枝は `continue-65536`。[最終常駐検査](evidence/final-pins.json)

## 最後のRAM参照を外す条件

配布元の旧版を使い、一時カタログでディスク控えの欠落と、同じサイズで末尾1バイトだけ変わった例を再現した。旧版はどちらでも最後のRAM画像を削除し、次の復帰で既知8 IDをすべて再処理した。

修正版は最後の参照を外す前に、名前、pin、互換ID、画像サイズ、ディスクの通常ファイルから読んだSHA-256と処理済みIDを照合する。同じファイル記述子を使い、ファイルと親ディレクトリの同期とパスの再確認を済ませてからSQLiteの削除をコミットする。異常時は `ram_release_blocked` と理由を返す。欠落・同サイズ破損の両方で元のpinとRAMが残り、8 IDの再入力は0だった。ディレクトリ同期エラー、カタログ書込みの失敗、同一SHAへの別参照、ディスク控えの別名リンク、互換ID・トークン不一致も回帰試験に含む。障害注入には作り捨ての画像を使った。[変更前](evidence/release-before.json)・[変更後](evidence/release-after.json)

`ram status --verify` は両媒体を別々に検査する。通常の復帰ではswap-free条件を確認できるRAMを選び、条件が失われた場合は検証済みディスクへ戻る。共有参照を一つだけ解除した場合はディスク検証の結果を未検査として返し、もう一方のRAM参照を保つ。

## 同一32,768画像の復元

使ったのは116,296,784 Bの同一XKV1画像（SHA-256 `{s['previous_image']}`）。元の保存点から独立した通常ディスクのinodeとtmpfsコピーを作った。専用カタログのRAM登録を実際に切り替え、復元receiptのファイル名とバイト数、実デバイス・inode、取得前後の常駐ページ数を照合した。CPUはE5-2697 v2を2基、512 GiB、PG500-216。スロット1個、入力・生成24物理コア、batch 1,024、ubatch 128、text-only、しきい値128/128、GPU 150 W、ECC有効で測った。

| 最初の復元元 | open→native ready 秒 | 自動recoverの経路 秒 | うちnative 秒 | 初回recover RPC 秒 | open→manager ready 秒 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(first)}

各モデルプロセスの起動後に最初に行われた、自動recoverの実receipt各1回。初回HDDの対象ファイルはwarm。モデルの重みのページキャッシュは操作していない。最後の列には試験器による事前ページ確認も含む。以前公表した0.710秒は自動recoverの後の**再度の明示recover**だった。[初回受領記録](evidence/first-opens.json)

以下はモデルを開いたまま、同じネイティブプロセス内で媒体の順番を替えた5組。プロセスは最初の3組と残りの2組で入れ替えた。経路合計は候補選択の開始から復元して既知IDを使える時点まで。SHA区間には画像本文の読込みも含む。内訳はそれぞれの列の中央値で、native報告は復元呼出しの中に含まれる。

| 復元元 | 回数 | 経路中央値 秒（範囲） | 候補検索 ms | 読出し＋SHA ms | ID検査 ms | その他選択・検査 ms | 復元呼出し ms | うちnative ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(grouped)}

warmの2経路はどちらも開始前{28393:,}ページが常駐しており、対象5回すべてでmanager、nativeのOS読込バイト差分は0。coldは実験専用ファイルにだけ `POSIX_FADV_DONTNEED` を適用し、5回とも検証前0ページだった。各回のmanagerの物理読込カウンタ差分は{q['cold']['manager_read_bytes'][0]:,} B、後から同じ画像をロードしたnative側は0 B。全機のページキャッシュを落とす操作は使っていない。

同じ組内での差の中央値は、warm HDDとホストRAMで{ s["paired_differences"]["disk_minus_ram"]["median_ms"]:.1f} ms、cold HDDとwarm HDDで{s["paired_differences"]["cold_minus_disk"]["median_ms"]:.1f} msだった。モデルが画像を読み戻す処理は3経路で約0.19秒。対象がページキャッシュから消えた場合に増えた時間は、主に検証用の読出しとSHA計算の区間に現れている。

| 復元元 | 明示recover RPC 秒 | 次の要求から初回本文 秒 | 次の要求全体 秒 |
|---|---:|---:|---:|
{chr(10).join(tt)}

後ろ2列は復元が済んだ状態から追加22 IDを評価して本文を返す別要求。タイミング中の観測ライブラリは待機状態とし、別の対照要求で全語彙行を採取した。3媒体で追加ID、位置、CPU/GPUの実行先、{s['media_numerics'][0]['full_vocab_rows']}行の全FP32値が一致した。観測した第0–36層のMoE射影はこの短い追記ではCPU経路だった。ここで比べたのは1画像の復元と同じ短い追記である。[全試行CSV](evidence/media-times.csv)・[生の応答とページ確認](evidence/media.jsonl)

## 65,536へ伸ばした時間と容量

65,536入力を一つの要求として渡した。元のID列が完全に一致することを照合してから、RAMから32,768を復元した枝で開始した。全体のnative prefillは{v['native_prefill_seconds']:.2f}秒、{v['native_prefill_tps']:.2f} tok/s。要求全体の実測は{v['wall_seconds']:.2f}秒（{v['wall_seconds']/60:.2f}分）。

| 実際の処理済み位置 | 進捗受信の経過 秒 | 受信時計 tok/s | native進捗の経過 秒 | native進捗時計 tok/s |
|---|---:|---:|---:|---:|
{chr(10).join(blocks)}

8,192 ID区間は同じ要求内の進捗イベント間。native進捗時計はサーバーが各イベントで返した経過時刻で、カーネル単体のタイマーではない。別々の独立試行としては扱わない。[進捗の生時系列](evidence/growth-progress.jsonl)・[全要求receipt](evidence/growth-turn.json)

名前付きディスク保存とRAM保持を合わせた要求は{v['mark_seconds']:.3f}秒。manager内でディスク保存・カタログ参照に{alloc['disk_save_or_lookup']/1000:.3f}秒、RAM保持に{alloc['ram_retain']/1000:.3f}秒、最後の公開・後処理に{alloc['publish_cleanup_and_info']/1000:.3f}秒を観測した。実画像{v['bytes']:,} Bに対し、事前の形式予測は{v['predicted_bytes']:,} B。別プロセスの最初の自動復元で既知IDの再入力は0、経路{v['restore_ms']/1000:.3f}秒、うちnative {v['native_restore_ms']/1000:.3f}秒。続きは新規{v['followup_new']} IDだけを処理し、元のライブ状態との{z['full_vocab_rows']}行（各129,280値）がビット一致、本文は「{v['followup_answer']}」だった。[新しい完全画像の受領結果](evidence/growth-mark.json)・[再起動後の最初の復元](evidence/open-growth-return.json)

対象カタログのディスク画像は{v['disk_before']/2**20:.2f}→{v['disk_after']/2**20:.2f} MiB、うちpin済みは{v['disk_pinned_before']/2**20:.2f}→{v['disk_pinned_after']/2**20:.2f} MiB。予算{v['disk_budget']/2**20:.0f} MiB。既存保持量に新画像1枚を加えた値もこの予算内だった。実機全カタログのRAM固定は{v['host_ram_before']/2**20:.2f}→**{v['host_ram_after']/2**20:.2f} MiB（{v['remaining_pins']}個）**。元の6個のSHA・サイズ・IDと、開始前に存在したディスク画像の登録を確認した。

伸長用プロセスのGPU使用量の標本最大は{therm['maximum_sampled_vram_MiB']:,.0f} MiB、ホストMemAvailableの標本最小は{therm['minimum_available_GiB']:.2f} GiB。ホストの64 GiB予約を保った。OSが記録したプロセス最大RSSは、採取区間で{max(x['proc_bytes']['VmHWM'] for x in mem)/2**30:.2f} GiB。CPUのIQ計画の実割当は127,401,984,000 B。GPUの瞬間allocator peakは未取得。[保護監視の標本](evidence/host-samples.jsonl)・[OSメモリ記録](evidence/process-memory.jsonl)

## 利用と再検算

```bash
cd /home/codex/projects/llm-lab/checkpoint-long-context-20261130
./branch ram status --verify
sudo ./branch open --context-tokens 1048576 --ubatch-tokens 128 --text-only
```

この入口で既存カタログを開き、実際に `continue-65536` と再入力0を確認した。通常APIの保守切替とready表示のポーリングを含む起動実時計は{entry["open_until_ready_polled_ms"]/1000:.2f}秒で、そのうち最初の自動復元の経路は{entry["initial"]["first_recovery"]["route_ms"]/1000:.3f}秒だった。専用CLIを閉じた後の通常APIは元の24/24・64/64構成で応答した。合成データの実画像はサーバー上に保持している。専用CLIを閉じてもホストRAMのコピーは残る。ホストを再起動するとtmpfsは消えるため、次に同じ条件で専用CLIを開いた際に、検証済みのディスク控えからRAMへ戻す。[実際の起動確認](evidence/entry.json)・[通常API復帰](SERVICE.json)・[操作ガイド](https://github.com/MangekyoMyan/xeon-moe-lab/blob/{j(R/"CODE.json")["guide_revision"]}/current/experiments/state-branches/README.md)

添付のサイズCSV・容量CSV・要約JSONを再計算して一致した。u128で実履歴100万の場合の1画像3,238,521,680 Bは条件付きの形式予測。今回の実測の上限は65,536。1Mを埋めたときの待ち時間・品質は未測定である。32Kのwarm再復元や、過去の異なる保存経路の時計を単純に1Mへ拡大した値は採用していない。
"""
    (R/"RESULTS_JA.md").write_text(text.replace(chr(92)+chr(96),chr(96)))
if __name__=="__main__":main()
