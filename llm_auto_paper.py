"""Paper-only adaptation of LLM-Auto-Trader's propose -> validate -> simulate loop.
Uses the worker's existing WS snapshots. No exchange client, order API or keys.
"""
import json
import math
import os
import re
import threading
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo


FEE = 0.0005
SLIPPAGE = 0.0002
START_BALANCE = 1000.0
NOTIONAL = 100.0
MAX_OPEN = 5
INTERVAL = 900
PROMPT = """You are an experimental crypto portfolio analyst. All trades are simulated.
Review the current ranked universe, recent closed 15m OHLCV, existing paper positions,
and actual past paper results. Select LONG, SHORT, CLOSE or WAIT. No obligation to trade.
Return JSON only: {"actions":[{"symbol":"BTCUSDT","action":"LONG|SHORT|CLOSE|WAIT",
"stop_pct":2.0,"target_pct":2.0,"reason":"brief Turkish reason"}],"assessment":"brief Turkish summary"}.
Only open in the ranked universe with sufficient fresh 15m data. For an open position
you may CLOSE or WAIT even if no longer ranked. No reversing in one cycle. For entries,
stop_pct must be 0.5–5 and target_pct 0.5–10 (percentage points). Consider fees, slippage,
risk, recent results, and market conditions. Do not invent unavailable data or forecast certainty.
"""


def positive(value):
    try:
        number = float(value)
        return number if math.isfinite(number) and number > 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def prices(tickers, now):
    result = {}
    for t in tickers:
        try:
            p = positive(t["lastPrice"])
            if p is not None and 0 <= now - float(t["closeTime"])/1000 <= 120:
                result[t["symbol"]] = p
        except (KeyError, ValueError, TypeError, OverflowError):
            pass
    return result


def candles_for(rows, now):
    """Only real Binance candles; require a contiguous recent 25-bar suffix."""
    valid = {}
    for row in rows:
        try:
            if len(row) > 12 and row[12] in ("BYBIT_LINEAR", "COINBASE_SPOT", "OKX_SWAP"):
                continue
            ts, end = int(row[0]), int(row[6])
            vals = [float(x) for x in row[1:6]]
            if (ts % 900000 == 0 and end == ts+899999 and end < now*1000
                    and all(math.isfinite(x) for x in vals)
                    and min(vals[:4]) > 0 and vals[4] >= 0):
                valid[ts] = [ts, *vals]
        except (IndexError, TypeError, ValueError, OverflowError):
            pass
    if not valid:
        return []
    last = max(valid)
    if now*1000-(last+899999) > 1800000:
        return []
    suffix = []
    for i in range(48):
        t = last-i*900000
        if t not in valid:
            break
        suffix.append(valid[t])
    return suffix[::-1] if len(suffix) >= 25 else []


def ask(payload):
    import requests
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY_MISSING")
    model = (os.getenv("LLM_AUTO_PAPER_MODEL") or os.getenv("CB_AI_GEMINI_MODEL")
             or "gemini-2.5-flash-lite").strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]{3,80}", model):
        raise ValueError("INVALID_MODEL")
    r = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/models/"+model+":generateContent",
        headers={"x-goog-api-key":key},
        json={"systemInstruction":{"parts":[{"text":PROMPT}]},
              "contents":[{"parts":[{"text":json.dumps(payload,allow_nan=False,separators=(",",":"))}]}],
              "generationConfig":{"responseMimeType":"application/json","temperature":0.2,
                                  "maxOutputTokens":4096}},
        timeout=(5,35))
    r.raise_for_status()
    body = r.json()
    parts = body["candidates"][0]["content"]["parts"]
    result = json.loads("".join(p.get("text","") for p in parts if not p.get("thought")))
    if not isinstance(result, dict) or not isinstance(result.get("actions"), list):
        raise ValueError("INVALID_AI_RESPONSE")
    return result


class PaperAgent:
    def __init__(self, directory, universe, snapshot, candles, notify, log,
                 llm=ask, clock=time.time):
        self.directory = Path(directory)/"llm_auto_paper"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory/"state.json"
        self.universe, self.snapshot, self.candles = universe, snapshot, candles
        self.notify, self.log, self.llm, self.clock = notify, log, llm, clock
        if self.path.exists():
            self.state = json.loads(self.path.read_text(encoding="utf-8"))
            if self.state.get("version") != 1:
                raise ValueError("INVALID_PAPER_STATE")
        else:
            self.state = {"version":1,"balance":START_BALANCE,"open":{},"closed":[],
                          "last_cycle":-1,"last_report":int(clock()//3600),
                          "last_status":"Henüz analiz yok","ranked":0,"ready":0,
                          "opened_total":0,"closed_total":0,"wins":0,"realized":0.0}
            self.save()

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w",encoding="utf-8") as f:
            json.dump(self.state,f,ensure_ascii=False,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,self.path)

    def close(self, symbol, price, now, reason):
        s = self.state
        p = s["open"].pop(symbol)
        sign = 1 if p["side"] == "LONG" else -1
        exit_price = price*(1-sign*SLIPPAGE)
        pnl = sign*p["qty"]*(exit_price-p["entry"]) - FEE*p["qty"]*(p["entry"]+exit_price)
        s["balance"] += pnl
        s["realized"] += pnl
        s["closed_total"] += 1
        s["wins"] += int(pnl > 0)
        s["closed"].append(dict(p,symbol=symbol,exit=exit_price,pnl=pnl,
                                closed_at=now,exit_reason=reason))
        s["closed"] = s["closed"][-1000:]

    def protect(self, marks, now):
        changed = False
        for symbol,p in list(self.state["open"].items()):
            price = marks.get(symbol)
            if price is None:
                continue
            move = (price/p["entry"]-1)*100*(1 if p["side"]=="LONG" else -1)
            if move <= -p["stop_pct"] or move >= p["target_pct"]:
                self.close(symbol,price,now,"STOP" if move <= -p["stop_pct"] else "TP")
                changed = True
        if changed:
            self.save()

    def apply(self, answer, eligible, observed, marks, now):
        # Validate model output, one action per symbol; never use model-supplied fills.
        actions = answer["actions"]
        seen = set()
        s = self.state
        for a in actions[:60]:
            if not isinstance(a,dict):
                continue
            sym, action = a.get("symbol"), a.get("action")
            if not isinstance(sym,str) or sym in seen or action not in ("LONG","SHORT","CLOSE","WAIT"):
                continue
            seen.add(sym)
            price = marks.get(sym)
            if price is None or sym not in observed:
                continue
            reason = str(a.get("reason",""))[:240]
            if action == "CLOSE" and sym in s["open"]:
                self.close(sym,price,now,"AI: "+reason)
            elif action in ("LONG","SHORT") and sym in eligible and sym not in s["open"]:
                stop, target = positive(a.get("stop_pct")),positive(a.get("target_pct"))
                if (stop is None or target is None or not 0.5<=stop<=5
                        or not 0.5<=target<=10 or len(s["open"])>=MAX_OPEN
                        or s["balance"] < NOTIONAL*(len(s["open"])+1)
                        or abs(price/observed[sym]-1)>0.005):
                    continue
                entry = price*(1+SLIPPAGE*(1 if action=="LONG" else -1))
                s["open"][sym] = {"side":action,"entry":entry,"qty":NOTIONAL/entry,
                                  "stop_pct":stop,"target_pct":target,"opened_at":now,
                                  "reason":reason}
                s["opened_total"] += 1
        s["last_status"] = str(answer.get("assessment","Gemini yanıt verdi"))[:240]
        self.save()

    def analyze(self, now):
        s = self.state
        stamp, ranked = self.universe()
        symbols = list(dict.fromkeys(ranked))[:25] if 0<=now-stamp<=360 else []
        snap = self.snapshot(now)
        marks = prices(snap,now)
        tick = {t["symbol"]:t for t in snap if t.get("symbol") in marks}
        rows, eligible = [], set()
        for symbol in dict.fromkeys(symbols+list(s["open"])):
            bars = candles_for(self.candles(symbol),now)
            if symbol in symbols and bars and symbol in marks:
                eligible.add(symbol)
            rows.append({"symbol":symbol,"rank":symbols.index(symbol)+1 if symbol in symbols else None,
                         "last_price":marks.get(symbol),"change_24h_pct":tick.get(symbol,{}).get("priceChangePercent"),
                         "closed_15m_ohlcv":bars,"entry_allowed":symbol in eligible})
        s["ranked"],s["ready"] = len(symbols),len(eligible)
        s["last_cycle"] = int(now//INTERVAL)
        s["last_status"] = "Analiz başlatıldı"
        self.save()  # Persist dispatch before calling Gemini (one call per slot, even on restart).
        if not eligible and not (set(s["open"]) & marks.keys()):
            s["last_status"]="Yeterli güncel WS/mum verisi yok"
            self.save()
            return
        payload = {"at":now,"markets":rows,"cash_ledger":s["balance"],"positions":s["open"],
                   "recent_closed":s["closed"][-20:],"max_positions":MAX_OPEN,
                   "notional_usdt":NOTIONAL,"fee_per_side":FEE,"slippage_per_side":SLIPPAGE}
        try:
            answer = self.llm(payload)
            after = self.clock()
            current = prices(self.snapshot(after),after)
            self.protect(current,after)
            if after-now > 90:
                raise RuntimeError("STALE_AI_RESPONSE")
            current_stamp,current_rank = self.universe()
            current_eligible = eligible.intersection(current_rank) if 0<=after-current_stamp<=360 else set()
            self.apply(answer,current_eligible,marks,current,after)
            self.log(f"[LLM AUTO PAPER] ranked={len(symbols)} ready={len(eligible)} open={len(s['open'])} closed={s['closed_total']}")
        except Exception as exc:
            s["last_status"]="Gemini/analiz hatası: "+type(exc).__name__
            self.save()
            self.log("[LLM AUTO PAPER] "+s["last_status"])

    def report(self, now, marks):
        s = self.state
        hour = int(now//3600)
        if hour <= s["last_report"]:
            return
        closed = [p for p in s["closed"] if p["closed_at"] >= (hour-1)*3600 and p["closed_at"] < hour*3600]
        new = sum((hour-1)*3600 <= p["opened_at"] < hour*3600 for p in s["open"].values())
        new += sum((hour-1)*3600 <= p["opened_at"] < hour*3600 for p in s["closed"])
        unrealized, missing = 0.0,0
        detail=[]
        for sym,p in s["open"].items():
            price=marks.get(sym)
            if price is None:
                missing+=1
                detail.append(f"{sym} {p['side']} | fiyat yok")
                continue
            sign=1 if p["side"]=="LONG" else -1
            x=price*(1-sign*SLIPPAGE)
            pnl=sign*p["qty"]*(x-p["entry"])-FEE*p["qty"]*(x+p["entry"])
            unrealized+=pnl
            detail.append(f"{sym} {p['side']} | {pnl:+.2f} USDT")
        label=datetime.fromtimestamp(hour*3600,ZoneInfo("Europe/Paris")).strftime("%d.%m %H:%M %Z")
        msg=(f"🤖 LLM AUTO TRADER | SADECE SANAL\n{label}\n"
             f"25 coin tarama: {s['ranked']} | yeterli veri: {s['ready']}\n"
             f"Son saat: yeni {new} | kapanan {len(closed)} | kâr/zarar {sum(p['pnl'] for p in closed):+.2f} USDT\n"
             f"Toplam: giriş {s['opened_total']} | kapanan {s['closed_total']} | kazanan {s['wins']} | açık {len(s['open'])}\n"
             f"Gerçekleşmiş PnL: {s['realized']:+.2f} | bakiye: {s['balance']:.2f} USDT\n"
             f"Açık PnL (bilinen): {unrealized:+.2f} | eksik fiyat: {missing}\n"
             f"Gemini: {s['last_status']}\n" + "\n".join(detail))
        # Durable at-most-once attempt to avoid duplicate Telegram on restart/ambiguous timeout.
        s["last_report"]=hour
        self.save()
        receipt=self.notify(msg)
        self.log("[LLM AUTO PAPER REPORT] accepted="+str(bool(receipt and receipt.get("ok"))))

    def step(self):
        now=self.clock()
        marks=prices(self.snapshot(now),now)
        self.protect(marks,now)
        self.report(now,marks)
        if int(now//INTERVAL)>self.state["last_cycle"]:
            self.analyze(now)

    def start(self):
        def loop():
            while True:
                try:
                    self.step()
                except Exception as exc:
                    self.log("[LLM AUTO PAPER ERROR] "+type(exc).__name__)
                time.sleep(10)
        threading.Thread(target=loop,name="llm-auto-paper",daemon=True).start()
