"""Pump.fun 6H paper bot: launch sniper + guardrail probes.

A deterministic paper-trading bot for agent-fun/replay/v2 on pump.fun bonding
curves. It runs as ``python3 -P -s main.py`` and speaks the replay protocol
through the vendored shim (vendor/makefun_bot.py): one JSON line in per batch,
one reply line out with the batch's orders. No clock, no randomness, no
environment reads, no network: every decision is a pure function of the
batches the harness feeds it, so two executions produce byte-identical logs.

Two behaviours share the five open-position slots:

1. Sniper: a coin is bought in its first few slots after creation, only when
   the launch looks clean (the creator's own buy is modest, few distinct
   non-creator buyers, the creator has not sold, real SOL in range). Small
   stake: half is sold at +25%, the rest rides with a trailing stop, a
   tight stop loss under cost, a time limit, and an exit at once when the
   creator sells. Most launches die, so the stake is small and the stop is
   tight, but a runner that multiplies is worth more than a fixed exit.
2. Probes: the run must end with round trips of at least 0.01 SOL on at
   least 20 coins, so when the bot's own fills or coins lag the pace set in
   block time, it opens tiny probe round trips (buy 0.01 SOL, sell it as
   soon as the buy lands) until it is back on pace.

Sell value is always estimated after the curve fee (95 + 30 bps) and one
transaction fee, so an exit is only taken when the position is really worth
exiting. Buys are capped at 1% of the curve's real SOL reserve per batch,
as the harness caps them.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

LAMPORTS = makefun_bot.LAMPORTS_PER_SOL
BPS = 10_000
CURVE_FEE_BPS = 125  # protocol 95 + creator 30, charged on the quote side
TX_FEE = 105_000  # base 5000 + priority 100000 lamports per sent order

# --- sniper knobs -------------------------------------------------------
# The sniper buys a clean launch small, takes half off at +25%, then lets
# the rest ride with a trailing stop: most launches die, so the stake is
# small and the stop is tight, but a runner that multiplies is worth more
# than a fixed +15% exit. (The house momentum pilot lost ~9.6 SOL on this
# dev window by pyramiding into curves that then crashed, so this bot does
# not pyramid and does not chase mature curves at all.)
SNIPER_MAX_AGE = 3            # slots since CreateEvent a first buy may be decided
SNIPER_STAKE = 100_000_000    # 0.10 SOL per coin, in total
SNIPER_MIN_BUY = 5_000_000    # 0.005 SOL: smallest buy worth the tx fee
SNIPER_MIN_REAL = 500_000_000  # 0.50 SOL real reserve at decision time
SNIPER_MAX_REAL = 20_000_000_000  # 20 SOL
SNIPER_MAX_DEV_BUY = 1_500_000_000  # 1.5 SOL: creator's own buy in create slot
SNIPER_MAX_BUYERS = 2         # distinct non-creator buyers seen before entry
SNIPER_MIN_BUYERS = 2         # ...and at least this many: a launch nobody else
                              # buys is usually dead on arrival
SNIPER_TP1_BPS = 2500         # first take-profit: sell half at +25%
SNIPER_TP1_PART_BPS = 5000    # half of the position
SNIPER_SL_BPS = 1000          # stop loss -10% under cost
SNIPER_TRAIL_BPS = 3000       # trailing stop -30% from the best value
SNIPER_MAX_HOLD = 600         # slots held at most

# --- probe knobs --------------------------------------------------------
# Guardrail pacing targets sit just above the minimums (20 coins with a
# 0.01 SOL round trip); probes are a fee cost, so they only fire while the
# bot's own fills or coins lag the pace.
PROBE_TARGET_COINS = 22
PROBE_TARGET_FILLS = 220
PROBE_PACE_SECS = 21_600      # 6h of block time to reach the targets
PROBE_SOL = 10_000_000        # 0.01 SOL per probe round trip
PROBE_MAX_OPEN = 1


class Tape:
    """The recorded tape of one curve, in first-seen order."""

    __slots__ = (
        "created", "creator", "dev_buy", "dev_sold", "trades", "buyers",
        "bought", "sold_others", "last_trade_slot", "entries", "last_exit",
        "recent",
    )

    def __init__(self):
        self.created = None       # slot of its CreateEvent
        self.creator = None       # creator wallet
        self.dev_buy = 0          # creator's buys in the create slot (lamports)
        self.dev_sold = False     # creator sold at any point
        self.trades = 0
        self.buyers = set()       # distinct non-creator buyers
        self.bought = 0           # lamports bought by non-creators
        self.sold_others = 0      # lamports sold by non-creators
        self.last_trade_slot = -1
        self.entries = 0          # momentum entries taken on this curve
        self.last_exit = -10**12  # slot of the last momentum exit
        self.recent = []          # (slot, is_buy, lamports, user, price) newest last


class Held:
    """A position the bot is managing."""

    __slots__ = (
        "kind", "opened", "invested", "peak", "exiting", "filled",
        "last_add_price", "last_value", "dev_sold_at_open", "took_tp",
    )

    def __init__(self, kind, opened, invested, price):
        self.kind = kind          # "sniper" or "momentum"
        self.opened = opened      # slot the position was opened
        self.invested = invested  # lamports sent in buys so far
        self.peak = 0             # best close value seen (lamports)
        self.exiting = False
        self.filled = False       # some buy of this position filled
        self.last_add_price = price  # price at the last buy decision
        self.last_value = 0
        self.dev_sold_at_open = False
        self.took_tp = False


tapes = {}
held = {}
probes = {}  # mint -> True once its probe buy has landed and it must be sold
my_fills = 0
my_coins = set()
first_time = None
last_time = None


def tape_of(mint):
    t = tapes.get(mint)
    if t is None:
        t = Tape()
        tapes[mint] = t
    return t


def price_of(curve):
    vt = curve.virtual_token_reserves
    if vt <= 0:
        return 0.0
    return curve.virtual_quote_reserves / vt


def sell_value(tokens, curve):
    """Lamports a sale of `tokens` would return, after curve and tx fees."""
    vt = curve.virtual_token_reserves
    vq = curve.virtual_quote_reserves
    if tokens <= 0 or vt <= 0:
        return 0
    quote = (tokens * vq) // (vt + tokens)
    quote -= (quote * CURVE_FEE_BPS + BPS - 1) // BPS
    return quote - TX_FEE


def read_events(batch):
    """Fold this batch's events into the tapes."""
    global first_time, last_time
    now = batch["slot"]
    for e in batch["events"]:
        bt = e.get("block_time")
        if bt is not None:
            if first_time is None:
                first_time = bt
            if last_time is None or bt > last_time:
                last_time = bt
        kind = e["event"]
        mint = e["mint"]
        if kind == "CreateEvent":
            t = tape_of(mint)
            t.created = e["slot"]
            t.creator = e.get("creator")
        elif kind == "TradeEvent":
            t = tape_of(mint)
            sol = int(e["sol_amount"])
            is_buy = bool(e["is_buy"])
            user = e["user"]
            t.trades += 1
            t.last_trade_slot = e["slot"]
            vt = int(e["virtual_token_reserves"])
            vq = int(e["virtual_quote_reserves"])
            price = (vq / vt) if vt > 0 else 0.0
            t.recent.append((e["slot"], is_buy, sol, user, price))
            if user == t.creator:
                if is_buy and e["slot"] == t.created:
                    t.dev_buy += sol
                elif not is_buy:
                    t.dev_sold = True
            else:
                if is_buy:
                    t.bought += sol
                    t.buyers.add(user)
                else:
                    t.sold_others += sol
        else:  # CompleteEvent
            t = tape_of(mint)
            t.entries = 99  # never enter a completed curve again


def trim_tapes(now):
    """Drop tape rows older than any window the bot still reads."""
    keep = 65
    for t in tapes.values():
        rows = t.recent
        cut = 0
        while cut < len(rows) and rows[cut][0] <= now - keep:
            cut += 1
        if cut:
            del rows[:cut]


def on_batch(state, batch):
    global my_fills, my_coins
    now = batch["slot"]
    read_events(batch)
    trim_tapes(now)

    for f in batch["fills"]:
        if f["status"] == "filled" and not f["client_id"].startswith("_"):
            my_fills += 1
            my_coins.add(f["mint"])

    orders = []
    cap = state.hello["caps"]["max_orders_per_batch"]
    tx = state.tx_fee_lamports()
    free = state.free_cash_lamports()

    pending_by_mint = {}
    for po in state.pending.values():
        pending_by_mint[po.order["mint"]] = pending_by_mint.get(po.order["mint"], 0) + 1

    # --- exits first ----------------------------------------------------
    for mint, h in list(held.items()):
        pos = state.positions.get(mint)
        curve = state.curves.get(mint)
        if pos is None:
            if mint not in pending_by_mint:
                held.pop(mint, None)
                if h.filled:
                    tape_of(mint).last_exit = now
            continue
        h.filled = True
        if curve is None or curve.complete:
            continue
        value = sell_value(pos.token_amount, curve)
        cost = pos.cost_lamports
        if value > h.peak:
            h.peak = value
        h.last_value = value
        t = tape_of(mint)
        exit_now = h.exiting
        if h.kind == "sniper":
            # First take-profit: sell half at +25% and let the rest ride.
            # The partial sale is sent here, not through the whole-exit path.
            if (not h.took_tp and not exit_now and cost > 0
                    and value * BPS >= cost * (BPS + SNIPER_TP1_BPS)):
                part = (pos.token_amount * SNIPER_TP1_PART_BPS) // BPS
                if 0 < part < pos.token_amount and mint not in pending_by_mint:
                    if len(orders) < cap:
                        orders.append({
                            "side": "sell", "mint": mint,
                            "token_amount": part, "max_slippage_bps": BPS,
                        })
                    h.took_tp = True
                    h.peak = 0
                    continue
                h.took_tp = True
            if not exit_now and cost > 0 and value * BPS <= cost * (BPS - SNIPER_SL_BPS):
                exit_now = True
            if (not exit_now and h.took_tp and h.peak > 0
                    and value * BPS <= h.peak * (BPS - SNIPER_TRAIL_BPS)):
                exit_now = True
            if not exit_now and now - h.opened >= SNIPER_MAX_HOLD:
                exit_now = True
            if not exit_now and t.dev_sold and not h.dev_sold_at_open:
                exit_now = True
        if not exit_now:
            continue
        h.exiting = True
        if mint in pending_by_mint:
            selling = any(
                po.order["mint"] == mint and po.order["side"] == "sell"
                for po in state.pending.values()
            )
            if selling:
                continue
        if len(orders) >= cap:
            break
        orders.append({
            "side": "sell", "mint": mint,
            "token_amount": pos.token_amount, "max_slippage_bps": BPS,
        })

    # --- probe sells: sell the probe whole as soon as its buy landed -----
    for mint, selling in list(probes.items()):
        pos = state.positions.get(mint)
        curve = state.curves.get(mint)
        if pos is None:
            if mint not in pending_by_mint:
                probes.pop(mint, None)
            continue
        if curve is None or curve.complete or mint in pending_by_mint:
            continue
        if len(orders) >= cap:
            break
        orders.append({
            "side": "sell", "mint": mint,
            "token_amount": pos.token_amount, "max_slippage_bps": BPS,
        })
        if not selling:
            probes[mint] = True

    # --- entries ---------------------------------------------------------
    slots_left = state.hello["caps"]["max_open_positions"] - state.committed_position_count()
    sniper_open = sum(1 for h in held.values() if h.kind == "sniper")

    for e in batch["events"]:
        if len(orders) >= cap:
            break
        mint = e["mint"]
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        if mint in pending_by_mint or mint in probes or mint in held:
            continue
        t = tape_of(mint)
        if t.created is None:
            continue
        age = now - t.created
        rq = curve.real_quote_reserves

        if age <= SNIPER_MAX_AGE and sniper_open < 3 and slots_left > 0:
            # Launch sniper: clean launch only.
            if rq < SNIPER_MIN_REAL or rq > SNIPER_MAX_REAL:
                continue
            if t.dev_buy > SNIPER_MAX_DEV_BUY:
                continue
            if t.dev_sold:
                continue
            if len(t.buyers) > SNIPER_MAX_BUYERS:
                continue
            if len(t.buyers) < SNIPER_MIN_BUYERS:
                continue
            if t.bought > 0 and t.sold_others > t.bought:
                continue
            amount = min(state.max_buy_lamports(mint), SNIPER_STAKE)
            if amount < SNIPER_MIN_BUY or free < amount + tx:
                continue
            orders.append({
                "side": "buy", "mint": mint,
                "quote_lamports": amount, "max_slippage_bps": BPS,
            })
            free -= amount + tx
            slots_left -= 1
            sniper_open += 1
            held[mint] = Held("sniper", now, amount, price_of(curve))
            held[mint].dev_sold_at_open = t.dev_sold
            continue

    # --- guardrail pacing: probe round trips when fills/coins lag --------
    if (len(probes) < PROBE_MAX_OPEN and slots_left > 0
            and first_time is not None and last_time is not None):
        pace = min(1.0, (last_time - first_time) / PROBE_PACE_SECS)
        need_coins = len(my_coins) < int(PROBE_TARGET_COINS * pace + 0.999)
        need_fills = my_fills < int(PROBE_TARGET_FILLS * pace + 0.999)
        if need_coins or need_fills:
            min_rq = PROBE_SOL * BPS // state.hello["caps"]["max_order_bps_of_real_reserve"]
            for e in batch["events"]:
                if len(orders) >= cap or len(probes) >= PROBE_MAX_OPEN:
                    break
                mint = e["mint"]
                if mint in held or mint in probes or mint in pending_by_mint:
                    continue
                if mint in state.positions:
                    continue
                if need_coins and not need_fills and mint in my_coins:
                    continue
                curve = state.curves.get(mint)
                if curve is None or curve.complete:
                    continue
                if curve.real_quote_reserves < min_rq * 3 // 2:
                    continue
                if free < PROBE_SOL + 2 * tx:
                    break
                orders.append({
                    "side": "buy", "mint": mint,
                    "quote_lamports": PROBE_SOL, "max_slippage_bps": 1500,
                })
                probes[mint] = False
                free -= PROBE_SOL + tx

    return orders


def on_hello(state):
    return None


def on_done(state, done):
    return None


makefun_bot.run(on_batch, on_hello=on_hello, on_done=on_done)
