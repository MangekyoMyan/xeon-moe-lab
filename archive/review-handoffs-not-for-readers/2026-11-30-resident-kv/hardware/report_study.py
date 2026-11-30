from pathlib import Path
from collections import Counter
import json
from statistics import median
R=Path(__file__).resolve().parent
E=R/'evidence'
def read(p):return json.loads(p.read_bytes())
def write(name,obj):(R/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
def main():
    s=read(R/'SUMMARY.json');g=s["selected"];ram=s["retained"];large=s["large_restore"];small=s["small_restore"]
    all_s=read(E/'retained-after-return.json')
    a=read(E/'after-cases.json');sim=read(E/'simulation-replay.json')
    service=read(R/'SERVICE.json')
    final_pins=read(E/'final-pins.json');entry=read(E/'actual-entry.json')
    probes=[]
    for p in s['slots']:
        geometry=p['geometry'];u=geometry['ubatch'];c=geometry['context'];proj="なし" if geometry['text_only'] else "あり"
        if p['success']:
            meaningful="生成・復元" if p['part']=='return' else ("32,768まで投入" if p['part']=='fill' else "257入力と生成")
            peak=p['maximum_sampled_GPU_MiB']
            minram=p['minimum_sampled_available_GiB']
            probes.append(f"| {c:,} | {u} | {proj} | {meaningful} | {peak:,.0f} | {minram:.2f} |")
        else:probes.append(f"| {c:,} | {u} | {proj} | CUDA作業領域の確保に失敗 | {p['maximum_sampled_GPU_MiB']:,.0f} | {p['minimum_sampled_available_GiB']:.2f} |")
    stages=[]
    for x in s['stages']:
        if x['context']!=g['context']:continue
        stages.append(f"| {x['goal']:,} | {x['reused']:,} | {x['new']:,} | {x['wall_seconds']:.2f} | {x['prefill_tokens_per_second']:.2f} | {x['image_bytes']/2**20:.2f} | {x['mark_seconds']:.2f} |")
    dur=next(z for z in s['stages'] if z['goal']==32768 and z['context']==g['context'])
    restore_time=(f"{large['route_ms']/1000:.3f}秒" if large['route_ms'] is not None else "時間は未取得")
    native=large['native'] or {};nm=native.get('timings',{}).get('restore_ms')
    native_text=f"、うちネイティブのファイル読込み・状態復元は{nm/1000:.3f}秒" if nm is not None else ""
    options=f"--context-tokens {g['context']} --ubatch-tokens {g['ubatch']}"+(" --text-only" if g['text_only'] else "")
    report=f"""# 埋めたKVをホストRAMに残し、別プロセスから続きを生成する

2026年11月30日、x9ramの独立CLIで合成台帳を使って検証した。今回の最大の確認範囲は、実機の設定枠 **{g['context']:,}**、実際に評価して保持した履歴 **32,768トークン**。RAMに残したのはXKV1の完全なバイト列で、DSV4の圧縮途中の状態、使用中のSWAセル、配置・カーソルも含む。

## 保存しているもの

| 条件 | 前回の台帳 | 今回の長文 |
|---|---:|---:|
| スロットの設定枠 | 131,072 | {g['context']:,} |
| RAMに固定した処理済み位置 | 3,501 | 32,768 |
| 完全画像のサイズ | {small['bytes']:,} B | {ram['bytes']:,} B |
| 別プロセスで再入力した既知ID | 0 | 0 |
| 追記時に新しく評価したID | {small['new']} | {large['new']} |
| 追記・生成時の全語彙行のビット一致 | {small['full_vocab_rows_bit_equal']}/{small['full_vocab_rows_bit_equal']} | {large['full_vocab_rows_bit_equal']}/{large['full_vocab_rows_bit_equal']} |

前回の台帳は、以前の専用CLIで既に保存したディスク画像からRAMに載せた。3,501トークンの作り直しは一度も行わなかった。今回は3万トークン台の入力を一つのスロットで段階的に伸ばし、途中もRAMに固定した。

別プロセスでの復元時は、試験カタログ内のディスク側KVファイルだけを一時的に別名にした。SQLiteの会話・トークン記録は使える状態にした。新しいスロットはRAM上の画像から正しい位置まで直接復元し、同じ追記IDと実行先で、各位置の129,280個のFP32値を対照と照合した。その後、ディスクの控えを元の名前へ戻した。長文のウォーム復帰経路は1回で{restore_time}{native_text}。[入力件数・復元receipt](evidence/large-return.json)・[全行の照合](SUMMARY.json)

専用プロセスを閉じ、通常APIが元の構成で応答する状態から、OSの `mincore` で検査した。32,768位置の画像は **{ram['resident_pages']:,}/{ram['total_pages']:,}ページ** が物理メモリにあり、SHA-256も一致した。これはスワップ無効のホストtmpfsに置いたデータである。復帰時にはこの画像をCPU・GPUの実行状態に読み込む。Linuxを再起動した場合は、同じ設定の専用CLIを次に開いた時に、pinしたディスクの控えから再配置する。OS再起動の代わりに、欠落と再配置は分離した回帰試験で検証した。最終時点で{final_pins['unique_images']}個、合計{final_pins['total_MiB']:.2f} MiBの実画像がホストRAMに残っている。ディスク側の控えも別デバイス上で各SHA・ID列が一致した。[最終常駐検査](evidence/final-pins.json)・[通常API復帰後の全ページ検査](evidence/retained-after-return.json)

## 実機で確保できた枠

E5-2697 v2を2基、RAM 512 GiB、PG500-216、GPU 150 W・ECC有効、ファン上限70%、24/24物理コア、prefillオフロードしきい値128/128を使用した。論理batchは1,024。CPU側のIQキャッシュは予算122,880 MiB、ロードログ上の実割当は127,401,984,000 B（19,200 expert射影）だった。GPU常駐expertの配置は通常の独立CLIと同じである。各実行のコマンド条件、マップされたライブラリのハッシュ、実際のコンテキストは記録に含めた。

| 設定枠 | ubatch | 画像プロジェクター | 到達点 | GPU使用量の標本最大 MiB | MemAvailableの標本最小 GiB |
|---:|---:|---|---|---:|---:|
{chr(10).join(probes)}

GPU使用量は常駐監視の標本で、個別アロケーターの瞬間最大値は未計測。ここでの失敗は当該配置の作業領域確保時に起きた。保護機能の64 GiB予約を維持して試験した。短い入力での起動成功は全長まで埋めた際のピークを保証しない。[各スロットの確保結果](evidence/allocations.jsonl)・[観測の時系列](evidence/allocation-samples.jsonl)

## 同じKVから段階的に入力した時間

| 到達位置 | 再利用したID | 今回の入力ID | 要求全体 秒 | native prefill tok/s | 完全画像 MiB | 名前付き保存＋RAM保持 秒 |
|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(stages)}

最後の伸長では、ネイティブからCLIに届いた制御フレームの内訳は、進捗{dur['progress'].get('prompt_progress',0)}件、heartbeat {dur['progress'].get('native_heartbeat',0)}件だった。制御フレーム間の最大実測間隔は{dur['largest_interevent_seconds']:.2f}秒。これらは回答本文・TTFT・出力トークンに加算しない。[各段階の原記録](evidence/filled-stages.jsonl)

## 実機で使う

```bash
cd /home/codex/projects/llm-lab/checkpoint-long-context-20261130
./branch ram status --verify
sudo ./branch open {options}
```

起動後はもう一つの端末で同じディレクトリに移り、`./branch --progress turn --text '台帳の続きを確認します。'` を実行すると、保持した履歴から続けられる。別の内容を試すときは `./branch fork 別案 --from prefix-32768`、`./branch checkout 別案` を使う。確定点を追加で長期保持するには `./branch mark 名前 --resident`。モデルが閉じてもRAMファイルは残る。実際に上記の入口で開き、保存した32,768位置へ再入力0で復帰した。確認用の短い枝では元の画像へ戻した後、記録済みの追加{entry['known_id_replay']['replayed']}トークンだけをストリームで再入力した。終了は起動端末で Ctrl+C。[実際のコマンドと受領結果](evidence/actual-entry.json)・[CLIの説明](../../../current/experiments/state-branches/README.md)

## 外部レビューの検算

添付シミュレーターを作成時と同じNumPy 2.3.5で実行し、6つのCSVはすべてバイト一致、JSONは全値一致した。要約JSONの1ファイルにはキーの順序の違いがあった。既存の公開生記録から別計算した29位置の画像長と校正値も一致した。レビューにある100万入力時の1画像3.055 GiB、復元17.63秒、保存待ち69.42秒は、ubatch 1,024での形式計算・小さいウォーム画像からの外挿である。この日の実測値と、100万入力での回答品質は別の項目になる。[照合ファイル一覧](evidence/simulation-replay.json)・[生記録からの独立計算](evidence/raw-calibration.json)

`auto` の2件は旧配布コードでも再現した。800入力・間隔4で200回保存した後、修正版は保存観測を192件保持し、直近の模擬画像長3,233 Bを再び予測できた。未観測の復元時間は引き続き未知として扱う。旧間隔4・新間隔64・共通部分12の編集では、同じ計画IDのプレビュー・実行・実際の保存がすべて4、8、12で一致した。各操作とprefillの実行区分ごとに観測を保持し、同じ格子生成の結果を実行側が使用する。長いターンの最終境界照合では、検証済みの長いprefixを各保存点ごとにPythonメモリに重複保持する経路も取り除いた。[変更前](evidence/before-repro.json)・[変更後](evidence/after-cases.json)

事前の保守区間1回は長すぎる試験用Unixソケット名で、専用モデルの起動前に終了した。パスを短くし、実機用の入口にも事前検査を加えた。合計{len(service['windows'])}回の区間はすべて閉じ、通常APIの24/24・64/64設定、元の4ライブラリ、HTTP応答を照合した。試験用に固定したRAM画像はそのまま保持している。[通常APIと保護監視の確認](SERVICE.json)
"""
    (R/'RESULTS_JA.md').write_text(report.replace(chr(92)+chr(96),chr(96)))

if __name__=='__main__':main()
