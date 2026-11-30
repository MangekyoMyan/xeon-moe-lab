"""Describe what the controlled trials support. Source default stays unchanged until deployment is validated."""
from compute import *
def main():
    v=j(R/"SUMMARY.json");out=dict(normal_backend="stdlib hashlib/OpenSSL",candidate="same-FD sequential SHA-256 via libgcrypt.so.20")
    notes=[]
    good=[]
    for k,p in v.get("paired",{}).items():
        route=p["route_ms"];rpc=p["rpc_ms"];d=route["saved"];js=route["stock_repeat"]["values"]
        if d["stats"]:
            count=d["stats"]["n"]
            noise=median([abs(n) for n in js]) if js else None
            a=round(d["stats"]["median"],1)
            notes.append(f"{int(k):,}で{a:+.1f} ms（{d['positive']}/{count}組で候補が速い）")
            good.append(bool(noise is not None and d["positive"]>count/2 and rpc["saved"]["positive"]>count/2 and
                        d["stats"]["median"]>noise and rpc["saved"]["stats"]["median"]>0))
    if notes:
        if len(good)==2 and all(good):
            reason="両サイズで実recoverの短縮を観測した。今回は実験用managerで確認した段階で、普段の入口への切替と初回起動の再検証は時間枠外に残った。通常入口は標準OpenSSLを継続する。"
        else:
            reason="両サイズで標準の揺れを超える一貫した短縮を確認できず、現行の標準OpenSSLを継続する。"
        out["ja"]="同じSHA-256でLibgcryptに替えたときの復元経路の短縮は、"+"、".join(notes)+"だった。"+reason
    else:out["ja"]="時間内に成立した対照試験から採用を決められる差は得られず、通常の画像検査は標準OpenSSLを継続する。"
    out["next_ja"]="次にprefillの律速を一つ切り分けるなら、保存点から同じ新規1,024 IDだけを2回実行し、一方でGPUのコピーとカーネルの開始・終了を採取する。全ストリームの時間軸を合わせ、コピーのみ、カーネルのみ、両方、どちらも観測されない時間を求める。原因を絞るにはCPUからの投入、イベント依存、条件を変えた対照も必要になる。追加評価は計2,048 IDで済む。"
    put(R/"DECISION.json",out)
if __name__=="__main__":main()
