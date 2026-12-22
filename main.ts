// Pullback-in-trend bot for the agent-fun/bars-replay/v1 hourly replay.
//
// The bot speaks the line protocol directly: a hello line, then one batch
// per hourly bar, answered by exactly one reply line of orders. Orders
// decided on a bar fill at the next bar's open, so every signal uses closes
// only and nothing here assumes a same-bar fill.
//
// Why this shape: a first version that rebalanced a pure momentum book
// every bar churned itself to death on the dev window (187 trades, fees
// alone were 1.8% of capital, net PnL about -$677 against a buy-and-hold
// near -$869). Hourly crypto bars whipsaw: chasing the last few hours'
// winners buys local tops. This revision therefore
//   * rebalances only every 12 bars, with a wide no-trade band, so a
//     position must be badly wrong before it is touched;
//   * scores assets as pullbacks inside a trend: a strong 24h trend and a
//     price above its slow EMA earn points, a stretched last-6h run loses
//     them, so entries buy dips in names that are going up overall;
//   * lets market breadth (how many of the seven assets are in a 24h
//     uptrend) set gross exposure, from near-fully invested when most of
//     the universe agrees down to cash when it does not — cash is the
//     hedge that beats buy-and-hold in a falling window, concentration in
//     the best pullbacks is what can beat it in a rising one;
//   * starts with a small equal-weight starter basket (21% gross) so an
//     immediate move is not missed while the first signals form, sizes by
//     inverse volatility under a per-name cap, cuts a holding that falls
//     6% from its peak with negative short momentum between rebalances,
//     and brakes gross exposure as portfolio drawdown deepens.
// On the dev window this trades roughly two dozen times instead of two
// hundred. Everything is a pure function of the input lines: no clock, no
// randomness, no environment, no network, so two runs are byte-identical.

import { createInterface } from 'node:readline';

type Bar = {
  symbol: string;
  t: number;
  o: string;
  h: string;
  l: string;
  c: string;
  o_depth: string[];
  c_depth: string[];
};

type HelloSymbol = { symbol: string; price_scale: number; qty_scale: number };

type Hello = {
  type: 'hello';
  protocol: string;
  seed: string;
  symbols: HelloSymbol[];
  capital: { quote: string; quote_scale: number; quote_units: string };
  caps: { max_open_positions: number; max_orders_per_bar: number; max_weight_bps: number };
  fees: { fee_bps: number; slippage_bps: number; min_notional_quote_units: string };
  warmup_bars?: number;
};

type Position = { symbol: string; qty: string; cost_quote_units: string };

type Batch = {
  type: 'batch';
  seq: number;
  t: number;
  bars: Bar[];
  fills: unknown[];
  account: { cash_quote_units: string; positions: Position[]; equity_quote_units: string };
};

type Order =
  | { side: 'buy'; client_id: string; symbol: string; notional_quote_units: string; max_slippage_bps: number }
  | { side: 'sell'; client_id: string; symbol: string; qty: string; max_slippage_bps: number };

// ------------------------------------------------------------------ helpers

const clamp = (x: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, x));

const median = (xs: number[]): number => {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
};

/** Log return over the last `hours` closes (fewer while history is short). */
function logReturn(closes: number[], hours: number): number {
  const n = closes.length;
  if (n < 2) return 0;
  const back = Math.min(hours, n - 1);
  const a = closes[n - 1 - back]!;
  const b = closes[n - 1]!;
  if (a <= 0 || b <= 0) return 0;
  return Math.log(b / a);
}

/** Exponential moving average of the closes with the given span. */
function ema(closes: number[], span: number): number {
  if (closes.length === 0) return 0;
  const k = 2 / (span + 1);
  let v = closes[0]!;
  for (let i = 1; i < closes.length; i++) v += k * (closes[i]! - v);
  return v;
}

/** Standard deviation of the last `hours` hourly log returns. */
function hourlyVol(closes: number[], hours: number): number {
  const rets: number[] = [];
  for (let i = Math.max(1, closes.length - hours); i < closes.length; i++) {
    const a = closes[i - 1]!;
    const b = closes[i]!;
    if (a > 0 && b > 0) rets.push(Math.log(b / a));
  }
  if (rets.length < 3) return 0.006;
  const mean = rets.reduce((s, r) => s + r, 0) / rets.length;
  const variance = rets.reduce((s, r) => s + (r - mean) * (r - mean), 0) / rets.length;
  return Math.max(0.0015, Math.sqrt(variance));
}

// -------------------------------------------------------------------- state

const REBALANCE_EVERY = 12;
const STARTER_GROSS = 0.21;
const MAX_NAMES = 4;
const SCORE_FLOOR = 0.2;
const TRAILING_STOP = 0.06;

class Bot {
  private hello: Hello | null = null;
  private readonly closes = new Map<string, number[]>();
  private readonly peaks = new Map<string, number>();
  private readonly scales = new Map<string, HelloSymbol>();
  private equityPeak = 0;
  private orderSeq = 0;

  onHello(hello: Hello): void {
    this.hello = hello;
    for (const s of hello.symbols) {
      this.scales.set(s.symbol, s);
      this.closes.set(s.symbol, []);
    }
    this.equityPeak = Number(BigInt(hello.capital.quote_units)) / 10 ** hello.capital.quote_scale;
  }

  /** Dollar value of a held quantity at the latest close. */
  private positionValue(symbol: string, qty: bigint): number {
    const meta = this.scales.get(symbol);
    const series = this.closes.get(symbol);
    if (!meta || !series || series.length === 0) return 0;
    return (Number(qty) / 10 ** meta.qty_scale) * series[series.length - 1]!;
  }

  onBatch(batch: Batch): Order[] {
    const hello = this.hello;
    if (!hello) return [];
    for (const bar of batch.bars) {
      const meta = this.scales.get(bar.symbol);
      if (!meta) continue;
      const close = Number(BigInt(bar.c)) / 10 ** meta.price_scale;
      if (close > 0) this.closes.get(bar.symbol)!.push(close);
    }
    const tradable = batch.seq - (hello.warmup_bars ?? 0);
    if (tradable < 0) return [];

    const quoteScale = 10 ** hello.capital.quote_scale;
    const cash = Number(BigInt(batch.account.cash_quote_units)) / quoteScale;
    const equity = Number(BigInt(batch.account.equity_quote_units)) / quoteScale;
    if (equity <= 0) return [];
    this.equityPeak = Math.max(this.equityPeak, equity);
    const drawdown = this.equityPeak > 0 ? 1 - equity / this.equityPeak : 0;

    const held = new Map<string, { qty: bigint; value: number }>();
    for (const p of batch.account.positions) {
      const qty = BigInt(p.qty);
      if (qty > 0n) held.set(p.symbol, { qty, value: this.positionValue(p.symbol, qty) });
    }

    const symbols = hello.symbols.map((s) => s.symbol).filter((s) => (this.closes.get(s)?.length ?? 0) > 0);
    if (symbols.length === 0) return [];
    const history = Math.max(...symbols.map((s) => this.closes.get(s)!.length));
    const weightCap = Math.min(0.235, hello.caps.max_weight_bps / 10000 - 0.012);
    const minNotional = Math.max(20, Number(BigInt(hello.fees.min_notional_quote_units)) / quoteScale);

    // Between rebalances the only action allowed is a trailing-stop exit:
    // a holding 6% below its peak with the last 6h still falling is sold
    // whole rather than ridden to the next scheduled rebalance.
    if (tradable % REBALANCE_EVERY !== 0) {
      const orders: Order[] = [];
      for (const symbol of symbols) {
        const pos = held.get(symbol);
        const series = this.closes.get(symbol)!;
        const last = series[series.length - 1]!;
        if (!pos) {
          this.peaks.delete(symbol);
          continue;
        }
        const peak = Math.max(this.peaks.get(symbol) ?? last, last);
        this.peaks.set(symbol, peak);
        if (peak > 0 && 1 - last / peak > TRAILING_STOP && logReturn(series, 6) < 0) {
          orders.push({
            side: 'sell',
            client_id: `o${++this.orderSeq}`,
            symbol,
            qty: pos.qty.toString(),
            max_slippage_bps: 200,
          });
        }
      }
      return orders.slice(0, hello.caps.max_orders_per_bar);
    }

    // ---- target weights
    const targets = new Map<string, number>();
    if (tradable === 0 && history < 4) {
      // No signal yet: a small equal-weight starter basket, replaced by
      // signal-driven targets at the first rebalance with real history.
      for (const symbol of symbols) targets.set(symbol, STARTER_GROSS / symbols.length);
    } else {
      type Scored = { symbol: string; score: number; vol: number; mom24: number; inTrend: boolean };
      const scored: Scored[] = symbols.map((symbol) => {
        const series = this.closes.get(symbol)!;
        const vol = hourlyVol(series, 18);
        const z6 = logReturn(series, 6) / (vol * Math.sqrt(6) + 0.002);
        const mom24 = logReturn(series, 24);
        const trendZ = mom24 / (vol * Math.sqrt(24) + 0.002);
        const aboveSlow = series[series.length - 1]! > ema(series, 36) ? 0.6 : -0.6;
        // Pullback-in-trend: reward the 24h trend and slow-EMA position,
        // penalise a stretched last 6 hours.
        const score = 0.55 * trendZ - 0.55 * z6 + 0.35 * aboveSlow;
        return { symbol, score, vol, mom24, inTrend: mom24 > 0 && series[series.length - 1]! > ema(series, 24) };
      });

      const breadth = scored.filter((s) => s.inTrend).length / scored.length;
      const medianMom24 = median(scored.map((s) => s.mom24));
      let gross: number;
      if (breadth >= 0.57 && medianMom24 > 0) gross = 0.96;
      else if (breadth >= 0.43) gross = 0.70;
      else if (breadth >= 0.29) gross = 0.35;
      else gross = 0;
      if (drawdown > 0.10) gross *= 0.35;
      else if (drawdown > 0.06) gross *= 0.60;
      else if (drawdown > 0.035) gross *= 0.82;

      const eligible = scored
        .filter((s) => s.score > SCORE_FLOOR)
        .sort((a, b) => b.score - a.score)
        .slice(0, MAX_NAMES);
      if (eligible.length > 0 && gross > 0) {
        const weights = eligible.map((s) => (0.35 + clamp(s.score, 0, 3)) / (s.vol * 100 + 0.35));
        const total = weights.reduce((a, b) => a + b, 0);
        eligible.forEach((s, i) => {
          targets.set(s.symbol, Math.min(weightCap, (gross * weights[i]!) / total));
        });
      }
    }

    // ---- orders: sells first (their proceeds cannot fund same-reply buys,
    // so buys are sized against cash already in hand), wide no-trade band.
    const orders: Order[] = [];
    const maxOrders = hello.caps.max_orders_per_bar;
    const band = 0.05 * equity;
    let cashLeft = cash * 0.985;

    for (const symbol of [...symbols].sort()) {
      const pos = held.get(symbol);
      if (!pos || pos.value <= 0) continue;
      const targetValue = (targets.get(symbol) ?? 0) * equity;
      const excess = pos.value - targetValue;
      const fullExit = targetValue <= 0;
      if (!fullExit && excess < band) continue;
      if (excess < minNotional && !fullExit) continue;
      const fraction = clamp(excess / pos.value, 0, 1);
      const qty = fullExit ? pos.qty : (pos.qty * BigInt(Math.floor(fraction * 1_000_000))) / 1_000_000n;
      if (qty <= 0n) continue;
      orders.push({
        side: 'sell',
        client_id: `o${++this.orderSeq}`,
        symbol,
        qty: qty.toString(),
        max_slippage_bps: 200,
      });
      if (orders.length >= maxOrders) return orders;
    }

    // The starter basket's per-name slices are smaller than the band by
    // design, so the first reply trades at the minimum notional instead.
    const buyFloor = tradable === 0 && history < 4 ? minNotional : Math.max(band, minNotional);
    const buyList = symbols
      .map((symbol) => ({ symbol, gap: (targets.get(symbol) ?? 0) * equity - (held.get(symbol)?.value ?? 0) }))
      .filter((x) => x.gap >= buyFloor)
      .sort((a, b) => b.gap - a.gap);
    for (const { symbol, gap } of buyList) {
      if (orders.length >= maxOrders) break;
      const room = weightCap * equity - (held.get(symbol)?.value ?? 0);
      const spend = Math.min(gap, room, cashLeft);
      if (spend < minNotional) continue;
      cashLeft -= spend;
      orders.push({
        side: 'buy',
        client_id: `o${++this.orderSeq}`,
        symbol,
        notional_quote_units: BigInt(Math.floor(spend * quoteScale)).toString(),
        max_slippage_bps: 200,
      });
    }
    return orders;
  }
}

// ---------------------------------------------------------------- line loop

async function main(): Promise<void> {
  const bot = new Bot();
  const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of lines) {
    if (line.trim() === '') continue;
    const msg = JSON.parse(line) as { type?: string; seq?: number };
    if (msg.type === 'hello') {
      bot.onHello(msg as Hello);
    } else if (msg.type === 'batch') {
      const batch = msg as Batch;
      const orders = bot.onBatch(batch);
      process.stdout.write(`${JSON.stringify({ type: 'reply', seq: batch.seq, orders })}\n`);
    } else if (msg.type === 'done') {
      break;
    }
  }
}

await main();
