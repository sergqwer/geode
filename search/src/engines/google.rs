// SPDX-License-Identifier: AGPL-3.0-or-later
//! searx/engines/google.py: Google's page for simple browsers, which needs no script (upstream cf3c20177: the adtest
//! arguments; it was the WML page with a Nokia User-Agent), with the language (hl, lr) and country (cr) get_google_info
//! derives from the locale. A "sorry" page is a captcha.

use super::Params;
use crate::html::{attr, parse, sel, text};
use crate::http::{EngineError, HttpRequest, HttpResponse};
use crate::results::{Item, MainResult};
use crate::url::{query_values, urlencode, urlparse};

pub fn request(query: &str, p: &Params) -> HttpRequest {
    let r = &p.row;
    let mut args = vec![("q", query.to_string()), ("sca_esv", "1".into())];
    args.push(("hl", r.str("g_hl").into()));
    args.push(("lr", if p.locale == "all" { String::new() } else { r.str("g_lr").into() }));
    args.push(("cr", r.str("g_cr").into()));
    args.push(("ie", "utf8".into()));
    args.push(("oe", "utf8".into()));
    let start = (p.pageno - 1) * 10;
    if start > 0 {
        args.push(("start", start.to_string()));
    }
    if p.safesearch > 0 {
        args.push(("safe", ["off", "medium", "high"][p.safesearch as usize].into()));
    }
    for (k, v) in [("adtest", "on"), ("adtest-useragent", "SAMSUNG-GT-S5230"), ("adtest", "preview")] {
        args.push((k, v.into()));
    }
    // (no Accept-Language of the search's own, as upstream)
    HttpRequest::get(format!("https://www.google.com/search?{}", urlencode(&args)))
}

/// detect_google_sorry
fn detect_sorry(resp: &HttpResponse) -> Result<(), EngineError> {
    let u = urlparse(&resp.url);
    if u.hostname() == "sorry.google.com"
        || u.path.starts_with("/sorry")
        || resp.status == 302
        || (resp.text.len() < 2000 && resp.text.contains("/sorry/"))
    {
        return Err(EngineError::captcha("CAPTCHA", None));
    }
    Ok(())
}

/// The address a result's link leads to; None: the link is a token only Google can follow.
pub fn unwrap_google_url(raw: &str) -> Option<String> {
    match query_values(&urlparse(raw).query, "q").first() {
        Some(q) if q.starts_with("http") => Some(q.to_string()),
        _ => raw.starts_with("http").then(|| raw.to_string()),
    }
}

pub fn response(resp: &HttpResponse) -> Result<Vec<Item>, EngineError> {
    detect_sorry(resp)?;
    let mut t = resp.text.as_str();
    if t.trim_start().starts_with("<?xml") {
        t = t.split_once("?>").map(|x| x.1).unwrap_or(t);
    }
    let doc = parse(t);
    let (mut items, mut hidden) = (Vec::new(), 0);
    for result in doc.select(&sel("div[class*=\"zMzFAb\"]")) {
        let Some(title) = result.select(&sel("a[class*=\"fuLhoc\"] span[class*=\"CVA68e\"]")).next() else { continue };
        let Some(raw) = result.select(&sel("a[class*=\"fuLhoc\"]")).next().and_then(|a| attr(a, "href")) else {
            continue;
        };
        let Some(url) = unwrap_google_url(&raw) else {
            hidden += 1;
            continue;
        };
        let content = result
            .select(&sel("span[class*=\"FrIlee\"] > span[class*=\"fYyStc\"]:not([class*=\"YVIcad\"])"))
            .next()
            .map(text)
            .unwrap_or_default();
        items.push(Item::Main(MainResult::new(url, text(title), content)));
    }
    if items.is_empty() && hidden > 0 {
        return Err(EngineError::Response("the results' addresses are hidden".into()));
    }
    for s in doc.select(&sel("table[class*=\"HExoMb\"] a[class*=\"ZWRArf\"]")) {
        items.push(Item::Suggestion(text(s)));
    }
    Ok(items)
}
