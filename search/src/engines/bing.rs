// SPDX-License-Identifier: AGPL-3.0-or-later
//! searx/engines/bing.py: Bing's results page. Bing's
//! tracking links (/ck/a?...&u=a1<base64>) are unwrapped to the page they lead to. Bing serves Chrome on Android
//! its mobile markup, where the title's link wraps the <h2> instead of sitting in it: both are read.

use super::Params;
use crate::html::{attr, parse, sel};
use crate::http::{EngineError, HttpRequest, HttpResponse};
use crate::results::{Item, MainResult};
use crate::url::{query_values, urlencode, urlparse};
use crate::util::{b64decode, squeeze};
use scraper::{ElementRef, Node};

const BASE_URL: &str = "https://www.bing.com";

/// The query alone; the language and the market are Accept-Language's. Neither adlt=off nor setlang / cc, as searx sends
/// them: to a visitor without cookies Bing then answers with nothing, or with what fits one word of the query (12-2026,
/// "how far is the moon from earth" -> Far Manager; the same query without them: the distance to the moon).
pub fn request(query: &str, p: &Params) -> HttpRequest {
    let mut args = vec![("q", query.to_string())];
    match p.safesearch {
        2 => args.push(("adlt", "strict".to_string())),
        1 => args.push(("adlt", "moderate".to_string())),
        _ => {}
    }
    p.request(format!("{BASE_URL}/search?{}", urlencode(&args)))
}

/// The page Bing gives a visitor it takes for a program: every result fits one word of the query, all of them the same one.
/// Words of three letters and more by their first five; fewer than two such words in the query: not judged.
fn of_one_word(query: &str, items: &[Item]) -> bool {
    let stems = |s: &str| -> std::collections::BTreeSet<String> {
        s.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.chars().count() > 2 && !COMMON.contains(w))
            .map(|w| w.chars().take(5).collect())
            .collect()
    };
    let asked = stems(query);
    if asked.len() < 2 || items.len() < 3 {
        return false;
    }
    let mut same: Option<String> = None;
    for item in items {
        let Item::Main(r) = item else { continue };
        let found = stems(&format!("{} {} {}", r.title, r.content, r.url));
        let mut hit = asked.intersection(&found);
        let (Some(w), None) = (hit.next(), hit.next()) else { return false };
        if same.get_or_insert_with(|| w.clone()) != w {
            return false;
        }
    }
    true
}

/// Words a page has whatever it is of.
const COMMON: &[&str] = &[
    "the", "and", "for", "are", "was", "were", "did", "does", "has", "have", "had", "how", "who", "what", "when", "where", "which", "why",
    "with", "from", "this", "that", "you", "your", "can", "com", "www", "org", "https",
];

/// The text of an element, the icons Bing puts in a snippet (span.algoSlug_icon) left out.
fn text_without_icons(el: ElementRef) -> String {
    let mut s = String::new();
    for node in el.descendants() {
        if let Node::Text(t) = node.value() {
            let in_icon = node
                .ancestors()
                .filter_map(ElementRef::wrap)
                .take_while(|a| a.id() != el.id())
                .any(|a| a.value().name() == "span" && a.value().attr("class") == Some("algoSlug_icon"));
            if !in_icon {
                s.push_str(t);
            }
        }
    }
    squeeze(&s)
}

pub fn unwrap_url(href: &str) -> String {
    if href.starts_with("https://www.bing.com/ck/a?") {
        let q = urlparse(href).query;
        if let Some(u) = query_values(&q, "u").first()
            && let Some(enc) = u.strip_prefix("a1")
            && let Some(b) = b64decode(enc)
        {
            return String::from_utf8_lossy(&b).into_owned();
        }
    }
    href.to_string()
}

pub fn response(resp: &HttpResponse, query: &str) -> Result<Vec<Item>, EngineError> {
    let doc = parse(&resp.text);
    let mut items = Vec::new();
    for item in doc.select(&sel("ol#b_results > li[class*=\"b_algo\"]")) {
        // desktop markup: <h2><a href>title</a></h2>; the mobile page (Chrome on Android) has <a href><h2>title</h2></a>
        let link = item
            .select(&sel("h2 > a"))
            .next()
            .or_else(|| item.select(&sel("a")).find(|a| a.select(&sel("h2")).next().is_some()));
        let Some(link) = link else { continue };
        let href = attr(link, "href").unwrap_or_default();
        let title = crate::html::text(link);
        if href.is_empty() || title.is_empty() {
            continue;
        }
        let content: String = item.select(&sel("p")).map(text_without_icons).collect::<String>().trim().to_string();
        items.push(Item::Main(MainResult::new(unwrap_url(&href), title, content)));
    }
    if of_one_word(query, &items) {
        return Err(EngineError::Response("results for one word of the query".into()));
    }
    Ok(items)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracking_links() {
        let href = "https://www.bing.com/ck/a?!&&p=x&u=a1aHR0cHM6Ly93d3cucHl0aG9uLm9yZy8&ntb=1";
        assert_eq!(unwrap_url(href), "https://www.python.org/");
        assert_eq!(unwrap_url("https://example.com/"), "https://example.com/");
    }
}
