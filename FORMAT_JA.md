# データと時計

主速度比較の `reply.timings.prompt_ms` はサーバーのprefill時間である。クライアントは、復元の終了後に `request_ns` を取り、ストリームから最初の表示内容が届いた時刻を `first_ns`、要求が戻った時刻を `return_ns` として記録する。出力診断・CUPTI・割当計測はそれぞれ別の実行である。

`evidence/trace/activity.bin.gz` の1行はリトルエンディアン64バイト（8個のuint32、4個のuint64）。具体的なシリアライズは `hardware/activity.cpp` にある。CUDA API活動ではextra1がPID、extra2がCUPTIに明示したLinux TID。GPUのコピー活動ではextra1がruntime correlation ID、extra2の上位16ビットが送信元、下位16ビットが受信先メモリ種別。時刻はホスト・CUPTIともCLOCK_MONOTONICである。

`uploads.tsv` はホスト呼び出しの開始・終了、Linux TID、層、射影、テンソル内offset、バイト数、GGUF shard、shard内絶対offset、プロセス内で番号化した宛先バッファ、バッファ内のステージ先頭offsetを記録する。`consumers.tsv` は対応するCUDAグラフの投入開始・終了、TID、投入番号、層・射影・バッファ・ステージを持つ。このバッファ番号は同一プロセスで観測したggml記述子の識別で、割当を超えたGPU物理メモリの世代を保証するものではない。送信元GGUFと実際のGPUコピーの結合は相関ID・時刻・バイト数・メモリ種別で確認する。CPU→GPUのすべてを重みとみなさず、照合できた範囲を明示する。

`workspace.tsv` は各スケジューラ計算呼び出しのホスト時刻と確保済みCPU/CUDA作業領域。`host-phases.tsv` は同じ候補ライブラリの公開シンボルを診断時だけ観測し、各群の状態適用、グラフ構築、入力設定、グラフ割当、共通のネイティブ入口・出口、全語彙出力が読み出せる時点を記録する。Aでは後半の準備が前半のGPU活動より後にも現れるため、二群分の記録を併記する。CPUの区間とGPU活動を単純に加算しない。

転送元の照合に用いる各層のGGUF絶対offset・サイズ・strideは `expert-headers.json`。転送範囲の末尾余白は最大512バイト。前回の残余時間81.367 msは旧トレースの観測値で、新しい計測の合否には使用しない。

画像保存位置Pは処理済みのID数で、最後のトークンの絶対位置はP−1。品質比較はFP32のビット列と順序付きexpert IDを照合する。別プロセスを区別するepochはOSのboot ID・プロセスID・起動tickからなる。GPUメモリのNVML標本、スケジューラの予約領域、CUPTIで観測したDEVICE割当の高水位は別々に示す。

追加の照合は、第7層以外のホスト常駐expertについて、各群の対応する演算への投入時刻・記述子・ステージ先頭を確認してから、ファイル・絶対offset・長さを比較した。送信元ファイルの同一性はGGUFヘッダーとプロセスのマッピングに基づく。これは実DRAMの物理チャネルやPCIe帯域の瞬間飽和率を表す情報ではない。少量のモデル入力等の転送は選択expertと分けて集計する。

前回のCUPTI生記録のAPIレコードでもPIDとCUPTIのスレッドIDは別フィールドだった。既定スレッドIDとLinux TIDを同一とみなさず、今回からCUPTIにシステムTIDを明示し、ホスト送信の時間区間・PID・TID・相関IDを別々に照合する。共有ライブラリへの入出時刻やCPU側の関数の経過時間には同期待ちが含まれ得る。
