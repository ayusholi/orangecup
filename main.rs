
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::{env, thread, time::Duration};

const API: &str = "https://api.example.com/v1";
const BPS: f64 = 10_000.0;
const CHUNK: usize = 20; // ids per request, keeps URLs short
const THIN_GBP: f64 = 50.0; // flag books with less than this at best price

// ───────────────────────────── domain types ─────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
struct Level {
    price: u32, // basis points of probability
    qty: u64,   // payout units of £0.0001
}

impl Level {
    fn prob(&self) -> f64 {
        self.price as f64 / BPS
    }
    fn payout_gbp(&self) -> f64 {
        self.qty as f64 / BPS
    }
    /// Stake (£) needed to take this whole level as a backer.
    fn stake_gbp(&self) -> f64 {
        self.payout_gbp() * self.prob()
    }
}

#[derive(Debug, Clone)]
struct Runner {
    name: String,
    bids: Vec<Level>,   // lay side, best (highest) first
    offers: Vec<Level>, // back side, best (lowest) first
}

impl Runner {
    fn new(name: String, mut bids: Vec<Level>, mut offers: Vec<Level>) -> Self {
        bids.sort_by_key(|l| std::cmp::Reverse(l.price));
        offers.sort_by_key(|l| l.price);
        Runner { name, bids, offers }
    }
}

#[derive(Debug, Clone)]
struct Market {
    id: String,
    event: String,
    name: String,
    complete: bool, // false => some outcomes are not listed, so "arbs" are not risk-free
    runners: Vec<Runner>,
}

#[derive(Debug, Clone, PartialEq)]
struct Arb {
    payout_gbp: f64, // £ paid out on whichever runner wins
    outlay_gbp: f64, // back: total stake; lay: total liability (before cross-margining)
    profit_gbp: f64, // after commission
}

#[derive(Debug)]
struct Report {
    back_book: Option<f64>,
    lay_book: Option<f64>,
    width_pp: Option<f64>,
    depth_gbp: f64,
    back_arb: Option<Arb>,
    lay_arb: Option<Arb>,
}

#[derive(Debug)]
struct Fill {
    matched_gbp: f64,
    avg_prob: f64,
    slippage_pp: f64,
    levels_used: usize,
}

// ───────────────────────────── the maths ─────────────────────────────

/// Sum of the best price on one side across all runners. None if any runner has no price
/// on that side (then the book is incomplete and the sum would be meaningless).
fn book_sum(m: &Market, lay: bool) -> Option<f64> {
    m.runners
        .iter()
        .map(|r| if lay { r.bids.first() } else { r.offers.first() }.map(Level::prob))
        .sum()
}

/// Greedy ladder sweep. Buys (or sells) the SAME payout on every runner, one slice at a
/// time, walking deeper into each ladder, and stops as soon as the combined price stops
/// being profitable.
///   back: pay Σp per £1 payout, exactly one runner wins -> receive £1. Edge = 1 - Σp
///   lay : receive Σq per £1 payout, exactly one runner wins -> pay £1.  Edge = Σq - 1
fn sweep(m: &Market, lay: bool, commission: f64) -> Option<Arb> {
    let books: Vec<&[Level]> = m
        .runners
        .iter()
        .map(|r| if lay { r.bids.as_slice() } else { r.offers.as_slice() })
        .collect();
    if books.len() < 2 || books.iter().any(|b| b.is_empty()) {
        return None;
    }
    let mut idx = vec![0usize; books.len()];
    let mut left: Vec<u64> = books.iter().map(|b| b[0].qty).collect();
    let (mut units, mut outlay, mut gross) = (0u64, 0.0, 0.0);

    'walk: loop {
        let sum: f64 = books.iter().zip(&idx).map(|(b, &i)| b[i].prob()).sum();
        let edge = if lay { sum - 1.0 } else { 1.0 - sum };
        if edge <= 1e-12 {
            break;
        }
        let step = *left.iter().min().unwrap();
        let step_gbp = step as f64 / BPS;
        units += step;
        gross += step_gbp * edge;
        outlay += if lay {
            books.iter().zip(&idx).map(|(b, &i)| step_gbp * (1.0 - b[i].prob())).sum::<f64>()
        } else {
            step_gbp * sum
        };
        for k in 0..books.len() {
            left[k] -= step;
            if left[k] == 0 {
                idx[k] += 1;
                if idx[k] >= books[k].len() {
                    break 'walk; // a ladder ran dry
                }
                left[k] = books[k][idx[k]].qty;
            }
        }
    }
    (units > 0).then(|| Arb {
        payout_gbp: units as f64 / BPS,
        outlay_gbp: outlay,
        profit_gbp: gross * (1.0 - commission), // commission is on net winnings
    })
}

fn analyse(m: &Market, commission: f64) -> Report {
    let back_book = book_sum(m, false);
    let lay_book = book_sum(m, true);
    let width_pp = back_book.zip(lay_book).map(|(b, l)| (b - l) * 100.0);
    let depth_gbp = m.runners.iter().filter_map(|r| r.offers.first()).map(Level::stake_gbp).sum();
    // Only call it an arb when every outcome is listed; otherwise "the field" can win.
    let ok = m.complete;
    Report {
        back_book,
        lay_book,
        width_pp,
        depth_gbp,
        back_arb: if ok { sweep(m, false, commission) } else { None },
        lay_arb: if ok { sweep(m, true, commission) } else { None },
    }
}

/// Walk one side of one ladder with a given stake. Works for both sides:
/// backing walks `offers` (avg price rises = worse), laying walks `bids` (avg falls = worse).
fn simulate_fill(levels: &[Level], stake_gbp: f64) -> Option<Fill> {
    let best = levels.first()?.prob();
    let (mut left, mut matched, mut payout, mut used) = (stake_gbp, 0.0, 0.0, 0);
    for lvl in levels {
        if left <= 1e-9 {
            break;
        }
        let take = left.min(lvl.stake_gbp());
        matched += take;
        payout += take / lvl.prob();
        left -= take;
        used += 1;
    }
    let avg_prob = matched / payout;
    Some(Fill { matched_gbp: matched, avg_prob, slippage_pp: (avg_prob - best).abs() * 100.0, levels_used: used })
}

/// "Fair" probability per runner: mid-price, normalised so the book sums to 100%.
fn fair_probs(m: &Market) -> Vec<Option<f64>> {
    let mids: Vec<Option<f64>> = m
        .runners
        .iter()
        .map(|r| Some((r.bids.first()?.prob() + r.offers.first()?.prob()) / 2.0))
        .collect();
    let total: f64 = mids.iter().flatten().sum();
    if mids.iter().any(Option::is_none) || total <= 0.0 {
        return vec![None; mids.len()];
    }
    mids.into_iter().map(|p| p.map(|p| p / total)).collect()
}

// ───────────────────────────── parsing (tolerant) ─────────────────────────────

fn id_of(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn str_of(v: &Value, key: &str) -> String {
    v.get(key).and_then(Value::as_str).unwrap_or("?").to_string()
}

fn levels(v: Option<&Value>) -> Vec<Level> {
    v.and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|l| {
                    Some(Level { price: l.get("price")?.as_u64()? as u32, qty: l.get("quantity")?.as_u64()? })
                })
                .filter(|l| l.price > 0 && l.price < 10_000 && l.qty > 0)
                .collect()
        })
        .unwrap_or_default()
}

const DEAD: [&str; 5] = ["settled", "closed", "voided", "cancelled", "removed"];

/// Stitch the four API responses into Markets.
fn assemble(events: &[Value], markets: &[Value], contracts: &[Value], quotes: &Map<String, Value>) -> Vec<Market> {
    let event_names: HashMap<String, String> =
        events.iter().filter_map(|e| Some((id_of(e.get("id")?)?, str_of(e, "name")))).collect();

    let mut out: Vec<Market> = markets
        .iter()
        .filter(|m| !DEAD.contains(&m.get("state").and_then(Value::as_str).unwrap_or("open")))
        .filter(|m| m.get("winner_count").and_then(Value::as_u64).unwrap_or(1) == 1)
        .filter_map(|m| {
            let event_id = m.get("event_id").and_then(id_of).unwrap_or_default();
            Some(Market {
                id: id_of(m.get("id")?)?,
                event: event_names.get(&event_id).cloned().unwrap_or_default(),
                name: str_of(m, "name"),
                complete: m.get("complete").and_then(Value::as_bool).unwrap_or(true),
                runners: vec![],
            })
        })
        .collect();

    let by_id: HashMap<String, usize> = out.iter().enumerate().map(|(i, m)| (m.id.clone(), i)).collect();
    for c in contracts {
        if DEAD.contains(&c.get("state_or_outcome").and_then(Value::as_str).unwrap_or("")) {
            continue;
        }
        let (Some(cid), Some(mid)) = (c.get("id").and_then(id_of), c.get("market_id").and_then(id_of)) else {
            continue;
        };
        if let Some(&i) = by_id.get(&mid) {
            let q = quotes.get(&cid);
            out[i].runners.push(Runner::new(
                str_of(c, "name"),
                levels(q.and_then(|q| q.get("bids"))),
                levels(q.and_then(|q| q.get("offers"))),
            ));
        }
    }
    out.retain(|m| m.runners.len() >= 2);
    out
}

// ───────────────────────────── HTTP (read-only, polite) ─────────────────────────────

fn get(path: &str) -> Result<Value, String> {
    thread::sleep(Duration::from_millis(250)); // be a good citizen on a public API
    let url = format!("{API}{path}");
    ureq::get(&url)
        .set("User-Agent", "smk-lens/0.1 (read-only research tool)")
        .timeout(Duration::from_secs(15))
        .call()
        .map_err(|e| format!("GET {url}: {e}"))?
        .into_json()
        .map_err(|e| format!("bad JSON from {url}: {e}"))
}

/// GET a list endpoint for many ids, CHUNK at a time, collecting `body[key]` arrays.
fn get_list(ids: &[String], path: impl Fn(&str) -> String, key: &str) -> Result<Vec<Value>, String> {
    let mut all = vec![];
    for chunk in ids.chunks(CHUNK) {
        let body = get(&path(&chunk.join(",")))?;
        all.extend(body.get(key).and_then(Value::as_array).cloned().unwrap_or_default());
    }
    Ok(all)
}

fn get_quotes(market_ids: &[String]) -> Result<Map<String, Value>, String> {
    let mut all = Map::new();
    for chunk in market_ids.chunks(CHUNK) {
        let body = get(&format!("/markets/{}/quotes/", chunk.join(",")))?;
        let body = body.get("quotes").cloned().unwrap_or(body); // tolerate a wrapper
        if let Value::Object(map) = body {
            all.extend(map);
        }
    }
    Ok(all)
}

fn ids(v: &[Value]) -> Vec<String> {
    v.iter().filter_map(|x| x.get("id").and_then(id_of)).collect()
}

fn fetch_scan(kind: &str, limit: usize, max_markets: usize) -> Result<Vec<Market>, String> {
    eprintln!("fetching upcoming {kind} events…");
    let ev = get(&format!("/events/?type={kind}&states=upcoming&limit={limit}"))?;
    let events = ev.get("events").and_then(Value::as_array).cloned().unwrap_or_default();
    if events.is_empty() {
        return Err(format!("no upcoming events for type '{kind}' (try tennis_match, horse_racing_race…)"));
    }
    let mut markets = get_list(&ids(&events), |c| format!("/events/{c}/markets/"), "markets")?;
    markets.truncate(max_markets);
    let mids = ids(&markets);
    eprintln!("{} events, {} markets — fetching contracts and quotes…", events.len(), mids.len());
    let contracts = get_list(&mids, |c| format!("/markets/{c}/contracts/"), "contracts")?;
    let quotes = get_quotes(&mids)?;
    Ok(assemble(&events, &markets, &contracts, &quotes))
}

fn fetch_market(id: &str) -> Result<Market, String> {
    let m = get(&format!("/markets/{id}/"))?;
    let markets = m.get("markets").and_then(Value::as_array).cloned().unwrap_or_else(|| vec![m.clone()]);
    let contracts = get_list(&[id.to_string()], |c| format!("/markets/{c}/contracts/"), "contracts")?;
    let quotes = get_quotes(&[id.to_string()])?;
    assemble(&[], &markets, &contracts, &quotes)
        .into_iter()
        .next()
        .ok_or_else(|| format!("market {id} not found, closed, or not single-winner"))
}

// ───────────────────────────── output ─────────────────────────────

fn trunc(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.to_string() } else { s.chars().take(n - 1).collect::<String>() + "…" }
}

fn pct(x: Option<f64>) -> String {
    x.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "—".into())
}

fn odds(p: f64) -> String {
    format!("{:.2}", 1.0 / p)
}

fn print_scan(markets: &[Market], commission: f64, top: usize) {
    let mut rows: Vec<(&Market, Report)> = markets.iter().map(|m| (m, analyse(m, commission))).collect();
    // Arbs first, then tightest books, incomplete books last.
    rows.sort_by(|a, b| {
        let arb = |r: &Report| r.back_arb.is_some() || r.lay_arb.is_some();
        arb(&b.1)
            .cmp(&arb(&a.1))
            .then(a.1.width_pp.unwrap_or(f64::MAX).total_cmp(&b.1.width_pp.unwrap_or(f64::MAX)))
    });

    println!(
        "\n{:<30} {:<22} {:>3} {:>7} {:>7} {:>7} {:>9}  FLAGS",
        "EVENT", "MARKET", "RUN", "BACK%", "LAY%", "WIDTH", "DEPTH£"
    );
    println!("{}", "─".repeat(110));
    for (m, r) in rows.iter().take(top) {
        let mut flags = vec![];
        if let Some(a) = &r.back_arb {
            flags.push(format!("BACK-ARB +£{:.2} on £{:.0} stake", a.profit_gbp, a.outlay_gbp));
        }
        if let Some(a) = &r.lay_arb {
            flags.push(format!("LAY-ARB +£{:.2} (£{:.0} payout)", a.profit_gbp, a.payout_gbp));
        }
        if r.back_book.is_none() || r.lay_book.is_none() {
            flags.push("GAPS".into());
        } else if r.depth_gbp < THIN_GBP {
            flags.push("THIN".into());
        }
        if !m.complete {
            flags.push("INCOMPLETE-FIELD".into());
        }
        println!(
            "{:<30} {:<22} {:>3} {:>7} {:>7} {:>7} {:>9.0}  {}",
            trunc(&m.event, 30),
            trunc(&m.name, 22),
            m.runners.len(),
            pct(r.back_book),
            pct(r.lay_book),
            r.width_pp.map(|w| format!("{w:.1}pp")).unwrap_or_else(|| "—".into()),
            r.depth_gbp,
            flags.join(" ")
        );
    }

    let widths: Vec<f64> = rows.iter().filter_map(|(_, r)| r.width_pp).collect();
    let arbs = rows.iter().filter(|(_, r)| r.back_arb.is_some() || r.lay_arb.is_some()).count();
    if !widths.is_empty() {
        let mut w = widths.clone();
        w.sort_by(f64::total_cmp);
        println!(
            "\n{} markets · median width {:.1}pp · {} with arb after {:.0}% commission",
            rows.len(),
            w[w.len() / 2],
            arbs,
            commission * 100.0
        );
    }
}

fn print_market(m: &Market, stake: f64, commission: f64) {
    let r = analyse(m, commission);
    println!("\n{} — {}   [market {}]", m.event, m.name, m.id);
    println!(
        "{:<24} {:>14} {:>14} {:>7} {:>9}   back £{stake:.0} fills at",
        "RUNNER", "LAY (bid)", "BACK (offer)", "FAIR", "DEPTH£"
    );
    println!("{}", "─".repeat(100));
    for (run, fair) in m.runners.iter().zip(fair_probs(m)) {
        let side = |l: Option<&Level>| {
            l.map(|l| format!("{:.2}% {:>5}", l.prob() * 100.0, odds(l.prob()))).unwrap_or_else(|| "—".into())
        };
        let fill = simulate_fill(&run.offers, stake)
            .map(|f| {
                let short = if f.matched_gbp + 1e-6 < stake { format!(" ONLY £{:.0} AVAILABLE", f.matched_gbp) } else { String::new() };
                format!("{} (slip {:.2}pp, {} lvl){short}", odds(f.avg_prob), f.slippage_pp, f.levels_used)
            })
            .unwrap_or_else(|| "no offers".into());
        println!(
            "{:<24} {:>14} {:>14} {:>7} {:>9.0}   {}",
            trunc(&run.name, 24),
            side(run.bids.first()),
            side(run.offers.first()),
            pct(fair),
            run.offers.first().map(Level::stake_gbp).unwrap_or(0.0),
            fill
        );
    }
    println!(
        "\nback book {} · lay book {} · width {}",
        pct(r.back_book),
        pct(r.lay_book),
        r.width_pp.map(|w| format!("{w:.2}pp")).unwrap_or_else(|| "—".into())
    );
    match (&r.back_arb, &r.lay_arb) {
        (None, None) => println!("no arbitrage after {:.0}% commission (normal for a healthy book)", commission * 100.0),
        (b, l) => {
            if let Some(a) = b {
                println!("BACK-ARB: back every runner for £{:.2} payout, stake £{:.2}, profit £{:.2}", a.payout_gbp, a.outlay_gbp, a.profit_gbp);
            }
            if let Some(a) = l {
                println!("LAY-ARB: lay every runner for £{:.2} payout, liability £{:.2}, profit £{:.2}", a.payout_gbp, a.outlay_gbp, a.profit_gbp);
            }
        }
    }
}

// ───────────────────────────── demo data ─────────────────────────────

/// Same JSON shapes as the live API, so `demo` exercises the real parser.
const DEMO: &str = r#"{
 "events": [
  {"id": "101", "name": "Arsenal vs Chelsea"},
  {"id": "102", "name": "Leeds vs Burnley"},
  {"id": "103", "name": "Alcaraz vs Sinner"},
  {"id": "104", "name": "Mayoral race (demo)"}
 ],
 "markets": [
  {"id": "9001", "event_id": "101", "name": "Full-time result", "state": "open", "winner_count": 1, "complete": true},
  {"id": "9002", "event_id": "102", "name": "Full-time result", "state": "open", "winner_count": 1, "complete": true},
  {"id": "9003", "event_id": "103", "name": "Match winner", "state": "open", "winner_count": 1, "complete": true},
  {"id": "9004", "event_id": "104", "name": "Winner", "state": "open", "winner_count": 1, "complete": true},
  {"id": "9005", "event_id": "101", "name": "Over/under 2.5 x2", "state": "open", "winner_count": 2}
 ],
 "contracts": [
  {"id": "1", "market_id": "9001", "name": "Arsenal"},
  {"id": "2", "market_id": "9001", "name": "Draw"},
  {"id": "3", "market_id": "9001", "name": "Chelsea"},
  {"id": "4", "market_id": "9002", "name": "Leeds"},
  {"id": "5", "market_id": "9002", "name": "Draw"},
  {"id": "6", "market_id": "9002", "name": "Burnley"},
  {"id": "7", "market_id": "9003", "name": "Alcaraz"},
  {"id": "8", "market_id": "9003", "name": "Sinner"},
  {"id": "9", "market_id": "9004", "name": "Candidate A"},
  {"id": "10", "market_id": "9004", "name": "Candidate B"}
 ],
 "quotes": {
  "1": {"bids": [{"price": 4386, "quantity": 862577}, {"price": 4348, "quantity": 642344}],
        "offers": [{"price": 4464, "quantity": 689919}, {"price": 4505, "quantity": 1079961}, {"price": 4545, "quantity": 47280}]},
  "2": {"bids": [{"price": 2667, "quantity": 270006}, {"price": 2632, "quantity": 1501839}],
        "offers": [{"price": 2703, "quantity": 6999260}, {"price": 2740, "quantity": 2968089}]},
  "3": {"bids": [{"price": 2941, "quantity": 900000}],
        "offers": [{"price": 3030, "quantity": 1500000}, {"price": 3077, "quantity": 2000000}]},
  "4": {"bids": [{"price": 4000, "quantity": 20000}], "offers": [{"price": 4762, "quantity": 30000}]},
  "5": {"bids": [{"price": 2200, "quantity": 15000}], "offers": [{"price": 2857, "quantity": 25000}]},
  "6": {"bids": [{"price": 2800, "quantity": 10000}], "offers": []},
  "7": {"bids": [{"price": 4900, "quantity": 100000}],
        "offers": [{"price": 5000, "quantity": 300000}, {"price": 5100, "quantity": 500000}]},
  "8": {"bids": [{"price": 4700, "quantity": 100000}],
        "offers": [{"price": 4850, "quantity": 200000}, {"price": 4950, "quantity": 500000}]},
  "9": {"bids": [{"price": 5200, "quantity": 80000}, {"price": 5000, "quantity": 400000}],
        "offers": [{"price": 5300, "quantity": 400000}]},
  "10": {"bids": [{"price": 4900, "quantity": 50000}, {"price": 4700, "quantity": 400000}],
         "offers": [{"price": 5050, "quantity": 400000}]}
 }
}"#;

fn demo_markets() -> Vec<Market> {
    let d: Value = serde_json::from_str(DEMO).expect("demo JSON");
    let arr = |k: &str| d[k].as_array().cloned().unwrap_or_default();
    assemble(&arr("events"), &arr("markets"), &arr("contracts"), d["quotes"].as_object().unwrap())
}

// ───────────────────────────── CLI ─────────────────────────────

fn flag<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let commission: f64 = flag(&args, "--commission", 0.02);
    let result = match args.first().map(String::as_str) {
        Some("demo") => {
            let ms = demo_markets();
            print_scan(&ms, commission, 20);
            print_market(&ms[0], 50.0, commission);
            print_market(&ms[2], 50.0, commission);
            Ok(())
        }
        Some("scan") => {
            let kind: String = flag(&args, "--type", "football_match".to_string());
            fetch_scan(&kind, flag(&args, "--limit", 20), flag(&args, "--max-markets", 60))
                .map(|ms| print_scan(&ms, commission, flag(&args, "--top", 20)))
        }
        Some("market") => match args.get(1) {
            Some(id) => fetch_market(id).map(|m| print_market(&m, flag(&args, "--stake", 50.0), commission)),
            None => Err("usage: smk-lens market <market_id> [--stake 50]".into()),
        },
        _ => Err("usage: smk-lens demo | scan [--type football_match] | market <id> [--stake 50]".into()),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

// ───────────────────────────── tests ─────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn find<'a>(ms: &'a [Market], id: &str) -> &'a Market {
        ms.iter().find(|m| m.id == id).unwrap()
    }

    #[test]
    fn parser_skips_multi_winner_markets_and_keeps_the_rest() {
        let ms = demo_markets();
        assert_eq!(ms.len(), 4);
        assert!(ms.iter().all(|m| m.id != "9005"));
        assert_eq!(find(&ms, "9001").event, "Arsenal vs Chelsea");
    }

    #[test]
    fn book_sums_and_width() {
        let ms = demo_markets();
        let r = analyse(find(&ms, "9001"), 0.02);
        assert!((r.back_book.unwrap() - 1.0197).abs() < 1e-9);
        assert!((r.lay_book.unwrap() - 0.9994).abs() < 1e-9);
        assert!((r.width_pp.unwrap() - 2.03).abs() < 1e-6);
        assert!(r.back_arb.is_none() && r.lay_arb.is_none());
    }

    #[test]
    fn missing_side_means_no_book() {
        let ms = demo_markets();
        assert!(analyse(find(&ms, "9002"), 0.02).back_book.is_none()); // Burnley has no offers
    }

    #[test]
    fn back_arb_sweeps_through_levels() {
        // 0.50+0.485 for £20, then 0.50+0.495 for £10, then 0.51+0.495 > 1 stops.
        // gross = 20*0.015 + 10*0.005 = 0.35 ; after 2% = 0.343
        let ms = demo_markets();
        let a = analyse(find(&ms, "9003"), 0.02).back_arb.unwrap();
        assert!((a.payout_gbp - 30.0).abs() < 1e-9);
        assert!((a.outlay_gbp - (20.0 * 0.985 + 10.0 * 0.995)).abs() < 1e-9);
        assert!((a.profit_gbp - 0.343).abs() < 1e-9);
    }

    #[test]
    fn lay_arb_detected_and_stops_when_edge_gone() {
        // 0.52+0.49 = 1.01 for £5, next 0.50+0.49 = 0.99 -> stop. gross 0.05 -> 0.049
        let ms = demo_markets();
        let a = analyse(find(&ms, "9004"), 0.02).lay_arb.unwrap();
        assert!((a.payout_gbp - 5.0).abs() < 1e-9);
        assert!((a.profit_gbp - 0.049).abs() < 1e-9);
    }

    #[test]
    fn incomplete_market_never_reports_arb() {
        let mut m = find(&demo_markets(), "9003").clone();
        m.complete = false;
        assert!(analyse(&m, 0.02).back_arb.is_none());
    }

    #[test]
    fn fill_simulation_walks_the_ladder() {
        let offers = [Level { price: 5000, qty: 200_000 }, Level { price: 6000, qty: 1_000_000 }];
        // level 1 holds £10 stake (payout £20). £16 total: 10/0.5 + 6/0.6 = 30 payout
        let f = simulate_fill(&offers, 16.0).unwrap();
        assert_eq!(f.levels_used, 2);
        assert!((f.avg_prob - 16.0 / 30.0).abs() < 1e-12);
        assert!((f.slippage_pp - (16.0 / 30.0 - 0.5) * 100.0).abs() < 1e-9);
    }

    #[test]
    fn fair_probs_sum_to_one() {
        let ms = demo_markets();
        let s: f64 = fair_probs(find(&ms, "9001")).into_iter().flatten().sum();
        assert!((s - 1.0).abs() < 1e-12);
    }
}
