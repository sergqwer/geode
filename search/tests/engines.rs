// SPDX-License-Identifier: AGPL-3.0-or-later
//! The engines' parsers on pages the phone fetched (tests/fixtures: geode-search --dump on a Redmi Note 9 Pro,
//! Chrome-on-Android identity, 2026-10-28), and the whole merge of a general search from them.

use geode_search::engines::{
    Params, arxiv, bing, brave, duckduckgo, github, google, mojeek, pypi, stackexchange, startpage, wikipedia,
};
use geode_search::http::{Browser, EngineError, HttpResponse, raise_for_httperror};
use geode_search::results::{Item, MainResult, ResultContainer};

/// A dump: its first line `<!-- status url -> final url -->`, then the body.
fn fixture(name: &str) -> HttpResponse {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    let t = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let (head, body) = t.split_once('\n').unwrap();
    let parts: Vec<&str> = head.trim_start_matches("<!-- ").trim_end_matches(" -->").split(' ').collect();
    HttpResponse {
        status: parts[0].parse().unwrap(),
        url: parts[3].to_string(),
        text: body.to_string(),
        ..Default::default()
    }
}

fn mains(items: &[Item]) -> Vec<&MainResult> {
    items.iter().filter_map(|i| if let Item::Main(m) = i { Some(m) } else { None }).collect()
}

#[test]
fn duckduckgo_results_and_vqd() {
    let (items, vqd) = duckduckgo::response(&fixture("ddg_en.html")).unwrap();
    let m = mains(&items);
    assert_eq!(m.len(), 10);
    assert!(m.iter().all(|r| r.url.starts_with("http") && !r.title.is_empty()));
    assert!(m.iter().any(|r| r.url == "https://docs.python.org/3/library/asyncio-task.html"));
    assert!(m.iter().filter(|r| !r.content.is_empty()).count() >= 8);
    assert!(vqd.is_some_and(|v| !v.is_empty()));
    let (items, _) = duckduckgo::response(&fixture("ddg_uk.html")).unwrap();
    assert!(mains(&items).iter().any(|r| r.url.contains("sinoptik") || r.title.contains("Погода")));
}

#[test]
fn duckduckgo_request() {
    let p = Params::new("uk");
    let r = duckduckgo::request("!w Київ", &p).unwrap();
    assert_eq!(r.url, "https://html.duckduckgo.com/html/");
    assert_eq!(
        r.form,
        [("q".to_string(), "'!w' Київ".to_string()), ("b".into(), "".into()), ("kl".into(), "ua-uk".into())]
    );
    assert_eq!(r.cookies, [("kl".to_string(), "ua-uk".to_string())]);
    assert!(duckduckgo::request(&"x".repeat(500), &p).is_none());
}

#[test]
fn duckduckgo_rests_after_a_captcha() {
    let resp = HttpResponse {
        status: 200,
        text: "<html><form id=\"challenge-form\"></form></html>".into(),
        ..Default::default()
    };
    let e = duckduckgo::response(&resp).unwrap_err();
    assert_eq!(e.reason(), "SearxEngineCaptchaException");
    assert_eq!(e.suspend_seconds(1), Some(120));
}

#[test]
fn brave_payload() {
    let items = brave::response(&fixture("brave_en.html")).unwrap();
    let m = mains(&items);
    let web: Vec<_> = m.iter().filter(|r| r.template == "default.html").collect();
    assert!(web.len() >= 10, "{}", web.len());
    assert!(web.iter().all(|r| r.url.starts_with("https://") && !r.title.is_empty()));
    assert!(web.iter().any(|r| r.url.contains("docs.python.org")));
    assert!(web.iter().filter(|r| r.published.is_some()).count() >= 3);
}

/// Results whose address Brave hides (`/go/v1/<token>`) are left out; what has an address stays. (The page of
/// 2026-12-23, cut down to three results and a video, the tokens made up.)
#[test]
fn brave_hidden_addresses() {
    let page = fixture("brave_hidden.html");
    let items = brave::response(&page).unwrap();
    let m = mains(&items);
    assert_eq!(m.iter().map(|r| r.url.as_str()).collect::<Vec<_>>(), ["https://www.youtube.com/watch?v=fkgX1GikQtM"]);
    // nothing but hidden ones: the engine failed, it did not find nothing
    let text = page.text.replace("videos:{type", "other:{type");
    let e = brave::response(&HttpResponse { text, ..page }).unwrap_err();
    assert_eq!(e.reason(), "SearxEngineResponseException");
    assert_eq!(e.suspend_seconds(1), None);
}

/// A result without a host is dropped whatever engine it is from.
#[test]
fn no_host_no_result() {
    let mut rc = ResultContainer::new();
    let m = |u: &str| Item::Main(geode_search::results::MainResult::new(u, "A title", "text"));
    rc.extend("mojeek", vec![m("/go/v1/x"), m("https://a.org/x"), m("http:///y")]);
    let out = geode_search::output::build("q", &mut rc, 10);
    let urls: Vec<_> = out["results"].as_array().unwrap().iter().map(|r| r["url"].as_str().unwrap()).collect();
    assert_eq!(urls, ["https://a.org/x"]);
}

#[test]
fn brave_request_cookies() {
    let r = brave::request("rust", &Params::new("de-AT"));
    assert_eq!(r.url, "https://search.brave.com/search?q=rust&source=web");
    let c: Vec<(&str, &str)> = r.cookies.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    assert!(c.contains(&("country", "at")) && c.contains(&("ui_lang", "de-de")) && c.contains(&("safesearch", "off")));
}

#[test]
fn mojeek_results() {
    let items = mojeek::response(&fixture("mojeek_en.html")).unwrap();
    let m = mains(&items);
    assert!(m.len() >= 8, "{}", m.len());
    assert!(m.iter().all(|r| r.url.starts_with("http") && !r.title.is_empty()));
    // a page Mojeek has no snippet for (its first result here) comes without one
    assert!(m.iter().filter(|r| !r.content.is_empty()).count() >= m.len() - 2);
    assert_eq!(m[1].title, "python - Why asyncio.TimeoutError is raised? - Stack Overflow");
    // "Sorry, Mojeek doesn't currently search pages in this language": an answer with nothing in it
    let items = mojeek::response(&fixture("mojeek_uk.html")).unwrap();
    assert!(mains(&items).is_empty());
}

#[test]
fn mojeek_challenge_shape() {
    let v = fixture("mojeek_challenge.json");
    let j: serde_json::Value = serde_json::from_str(&v.text).unwrap();
    let p = &j["parameters"];
    // the solver reads these fields; the real search solved it on the phone
    for k in ["nonce", "salt", "keyPrefix", "cost", "keyLength", "algorithm"] {
        assert!(!p[k].is_null(), "{k}");
    }
    assert_eq!(p["algorithm"], "PBKDF2/SHA-256");
}

#[test]
fn wikipedia_infobox_and_missing_page() {
    let items = wikipedia::response(&fixture("wikipedia_kyiv.json")).unwrap();
    let Item::Infobox(b) = &items[0] else { panic!("{items:?}") };
    assert_eq!(b.title, "Kyiv");
    assert_eq!(b.id, "https://en.wikipedia.org/wiki/Kyiv");
    assert!(b.content.starts_with("Kyiv, also spelt Kiev, is the capital"));
    assert!(wikipedia::response(&fixture("wikipedia_404.json")).unwrap().is_empty());
    // a lower case query is title-cased, on the Wikipedia of the locale
    let r = wikipedia::request("київ", &Params::new("uk"));
    assert_eq!(r.url, "https://uk.wikipedia.org/api/rest_v1/page/summary/%D0%9A%D0%B8%D1%97%D0%B2");
}

#[test]
fn github_api() {
    let items = github::response(&fixture("github.json")).unwrap();
    let m = mains(&items);
    assert_eq!(m.len(), 30);
    assert_eq!(m[0].url, "https://github.com/deepseek-ai/deepseek-harness");
    assert_eq!(m[0].template, "packages.html");
    assert!(!m[0].thumbnail.is_empty() && m[0].published.is_some());
}

#[test]
fn stackoverflow_api() {
    let items = stackexchange::response(&fixture("stackoverflow.json"), "stackoverflow").unwrap();
    let m = mains(&items);
    assert_eq!(m.len(), 10);
    assert!(m[0].url.starts_with("https://stackoverflow.com/q/"));
    assert!(m[0].content.starts_with('[') && m[0].content.contains("// score: "));
}

#[test]
fn arxiv_feed() {
    let items = arxiv::response(&fixture("arxiv.xml")).unwrap();
    let m = mains(&items);
    assert_eq!(m.len(), 10);
    assert!(m[0].url.starts_with("http://arxiv.org/abs/"));
    assert_eq!(m[0].template, "paper.html");
    assert!(m[0].published.unwrap().offset.is_none());
    assert!(m[0].content.len() > 100);
}

#[test]
fn pypi_json() {
    let items = pypi::response(&fixture("pypi.json")).unwrap();
    let m = mains(&items);
    assert_eq!(m[0].title, "curl-cffi 0.17.0");
    assert_eq!(m[0].url, "https://pypi.org/project/curl-cffi/");
    assert_eq!(m[0].published.unwrap().isoformat(), "2026-10-26T04:12:42.896562+00:00");
    let missing = HttpResponse { status: 404, ..Default::default() };
    assert!(pypi::response(&missing).unwrap().is_empty());
}

#[test]
fn bing_mobile_markup() {
    let items = bing::response(&fixture("bing.html"), "python").unwrap();
    let m = mains(&items);
    assert!(m.len() >= 4, "{}", m.len());
    assert_eq!(m[0].url, "https://www.python.org/");
    assert_eq!(m[0].title, "Welcome to Python.org");
    assert!(m[0].content.starts_with("Experienced programmers"));
}

/// Bing on 2026-12-25 for one question: asked as now, and with setlang=en (the pages' results alone, cut to title and snippet).
#[test]
fn bing_junk_of_one_word_is_no_answer() {
    let q = "how far is the moon from earth";
    let m = bing::response(&fixture("bing_moon.html"), q).unwrap();
    assert_eq!(m.len(), 8);
    assert!(mains(&m)[0].url.contains("nasa.gov"), "{}", mains(&m)[0].url);
    let e = bing::response(&fixture("bing_one_word.html"), q).unwrap_err();
    assert_eq!((e.reason().as_str(), e.suspend_seconds(1)), ("SearxEngineResponseException", None));
    // the page of October for "python asyncio" was one of them too; a query of one word, or of another script, is not judged
    assert!(bing::response(&fixture("bing.html"), "python asyncio").is_err());
    assert_eq!(bing::response(&fixture("bing_one_word.html"), "far").unwrap().len(), 5);
    assert_eq!(bing::response(&fixture("bing_moon.html"), "відстань до Місяця").unwrap().len(), 8);
}

#[test]
fn duckduckgo_item_without_a_link() {
    let text = r#"<div id="links"><div class="result web-result"><h2></h2></div>
<div class="result web-result"><h2><a href="https://example.com/">Example</a></h2></div></div>"#;
    let (items, _) = duckduckgo::response(&HttpResponse { status: 200, text: text.into(), ..Default::default() }).unwrap();
    assert_eq!(mains(&items)[0].url, "https://example.com/");
}

#[test]
fn bing_snippet_leaves_its_icons_out() {
    let text = r#"<ol id="b_results"><li class="b_algo"><h2><a href="https://example.com/">Example</a></h2>
<p><span class="algoSlug_icon" data-priority="2">WEB</span>Some <b>snippet</b> text.</p></li></ol>"#;
    let items = bing::response(&HttpResponse { status: 200, text: text.into(), ..Default::default() }, "example").unwrap();
    assert_eq!(mains(&items)[0].content, "Some snippet text.");
}

/// The language of a Ukrainian, a Russian and an English search as Bing and DuckDuckGo are asked for it (bing is a
/// default engine since 0.10.12).
#[test]
fn bing_and_duckduckgo_languages() {
    for (lang, q, accept, kl) in [
        ("uk", "ГТА 6 новини", "uk-UA,uk;q=0.9,en;q=0.8", "ua-uk"),
        ("ru", "ГТА 6 новости", "ru-RU,ru;q=0.9,en;q=0.8", "ru-ru"),
        ("en", "GTA 6 news", "en-US,en;q=0.9", "us-en"),
    ] {
        let p = Params::new(lang);
        let b = bing::request(q, &p);
        // the query alone: with adlt=off or setlang Bing answers with nothing or junk
        assert!(b.url.starts_with("https://www.bing.com/search?q=") && !b.url.contains('&'), "{lang}: {}", b.url);
        assert_eq!(b.headers, [("Accept-Language".to_string(), accept.to_string())]);
        let d = duckduckgo::request(q, &p).unwrap();
        assert_eq!((b.browser, d.browser), (Browser::Chrome, Browser::Firefox));
        assert_eq!(d.form[0].1, q);
        assert_eq!(d.form[2].1, kl);
    }
}

#[test]
fn google_403_is_access_denied() {
    let e = raise_for_httperror(&fixture("google_403.html")).unwrap_err();
    assert_eq!(e.suspend_seconds(1), Some(86400));
    let sorry = HttpResponse { status: 302, url: "https://www.google.com/sorry/index".into(), ..Default::default() };
    assert!(matches!(google::response(&sorry), Err(EngineError::Captcha { .. })));
    let r = google::request("rust", &Params::new("de-AT"));
    assert_eq!(
        r.url,
        "https://www.google.com/search?q=rust&sca_esv=1&hl=de&lr=lang_de&cr=countryAT&ie=utf8&oe=utf8&adtest=on\
         &adtest-useragent=SAMSUNG-GT-S5230&adtest=preview"
    );
}

/// Google's cards for upstream's new address. On 2026-12-25 it gave a phone's browser every link as a token of its own
/// (`/url?q=CAES...`), which only Google can follow: such a page is no answer. (The markup of that day, the words made up.)
#[test]
fn google_cards() {
    let card = |href: &str| {
        format!(
            r#"<div class="muO3cf"><div class="zMzFAb"><a class="fuLhoc ZWRArf" href="{href}"><span class="CVA68e qXLe6d">Title</span></a>
<span class="qXLe6d FrIlee"><span class="fYyStc YVIcad">13 Mar 2025</span><span class="fYyStc">The text.</span></span></div></div>"#
        )
    };
    let page = |hrefs: &[&str]| {
        let text = hrefs.iter().map(|h| card(h)).collect();
        google::response(&HttpResponse { status: 200, url: "https://www.google.com/search?q=x".into(), text, ..Default::default() })
    };
    let hidden = "/url?q=CAESagAbCdEf&amp;sa=U";
    let items = page(&["/url?q=https://example.com/a%3Fb%3D1&amp;sa=U&amp;ved=x", hidden]).unwrap();
    let m = mains(&items);
    assert_eq!((m.len(), m[0].url.as_str(), m[0].title.as_str()), (1, "https://example.com/a?b=1", "Title"));
    assert_eq!(m[0].content, "The text.");
    let e = page(&[hidden, hidden]).unwrap_err();
    assert_eq!((e.reason().as_str(), e.suspend_seconds(1)), ("SearxEngineResponseException", None));
    assert!(page(&[]).unwrap().is_empty());
}

/// The search sent elsewhere (the Redmi, 2026-12-25: 302 and no body, the challenge passed) is a refusal, not a page to parse.
#[test]
fn startpage_redirect_is_a_refusal() {
    let resp = |to: &str| HttpResponse { status: 302, headers: vec![("location".into(), to.into())], ..Default::default() };
    let e = startpage::response(&resp("https://www.startpage.com/sp/captcha?x=secret")).unwrap_err();
    assert_eq!((e.reason().as_str(), e.suspend_seconds(1)), ("SearxEngineCaptchaException", Some(86400)));
    assert_eq!(e.message(), "sent to https://www.startpage.com/sp/captcha");
    assert!(matches!(startpage::response(&resp("/elsewhere")), Err(EngineError::Captcha { .. })));
}

#[test]
fn startpage_anubis_page() {
    let t = fixture("startpage_anubis.html").text;
    assert!(t.contains("id=\"anubis_challenge\""));
    let raw = startpage::extr(&t, "<script id=\"anubis_challenge\" type=\"application/json\">", "</script>");
    let v: serde_json::Value = serde_json::from_str(raw).unwrap();
    // difficulty 6 > 4: SearXNG gives up (Anubis difficulty too high)
    assert!(v["rules"]["difficulty"].as_u64().unwrap() > 4);
}

#[test]
fn a_general_search_merged() {
    // the four default engines' pages for "python asyncio timeout", merged as the search does
    let mut rc = ResultContainer::new();
    let (ddg, _) = duckduckgo::response(&fixture("ddg_en.html")).unwrap();
    rc.extend("brave", brave::response(&fixture("brave_en.html")).unwrap());
    rc.extend("duckduckgo", ddg);
    rc.extend("mojeek", mojeek::response(&fixture("mojeek_en.html")).unwrap());
    let out = geode_search::output::build("python asyncio timeout", &mut rc, 10);
    let results = out["results"].as_array().unwrap();
    assert_eq!(results.len(), 10);
    // the page two engines found comes first
    assert!(results[0]["engines"].as_array().unwrap().len() >= 2, "{}", results[0]);
    for r in results {
        assert!(r["content"].as_str().unwrap().chars().count() <= 300);
        assert!(r["title"].as_str().unwrap().chars().count() <= 200);
    }
}
