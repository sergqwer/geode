# geode-search — notice

geode-search is a port to Rust of parts of **SearXNG** (https://github.com/searxng/searxng, commit
`c360868e5b7c01e463a362a53518190d5a3b1097`), a free metasearch engine licensed under the GNU Affero General Public
License, version 3 or later. geode-search is licensed the same way: [LICENSE](LICENSE) is the AGPL-3.0 text taken
from that commit. Copyright of the ported code stays with the SearXNG authors; the port is © Geode's author.

## How it relates to Geode

geode-search is a program of its own. The Geode app ships it in its native library folder and runs it as a
separate process (`geode-search [options] QUERY`), reading one JSON object from its standard output — the same way
it would run any command-line tool. Geode's own code is not derived from it and is not covered by this license.
The complete corresponding source of geode-search is this folder of Geode's repository.

## What was ported (SearXNG → this crate)

| SearXNG (Python) | geode-search (Rust) |
|---|---|
| `searx/query.py` (RawTextQuery: `<timeout`, `:lang`, `!engine` / `!category`, `!!`) | `src/query.rs` |
| `searx/search/__init__.py` (Search: engine selection, timeouts, threads) | `src/search.rs` (one async task per engine) |
| `searx/search/processors/{abstract,online}.py` (request parameters, suspension, errors) | `src/engines/mod.rs`, `src/http.rs`, `src/cache.rs` |
| `searx/network/raise_for_httperror.py`, `searx/exceptions.py` | `src/http.rs` |
| `searx/network` (curl_cffi with browser impersonation) | `src/net.rs` (wreq + wreq-util: Chrome 149 on Android) |
| `searx/results.py`, `searx/result_types/_base.py` (merge, score, order, normalisation) | `src/results.rs`, `src/url.rs` |
| `searx/utils.py` (html_to_text, extract_text, JS object → JSON, solve_altcha, extr) | `src/html.rs`, `src/js.rs`, `src/engines/mojeek.rs`, `src/engines/startpage.rs` |
| `searx/enginelib/__init__.py` EngineCache, SuspendedStatus | `src/cache.rs` (a JSON file in `--cache DIR`) |
| `searx/enginelib/traits.py`, `searx/locales.py`, `data/engine_traits.json`, Babel | `src/locales.rs` + `src/data/locales.json` (see below) |
| `searx/engines/{duckduckgo,brave,mojeek,wikipedia,github,stackexchange,arxiv,bing,google,startpage}.py` | `src/engines/*.rs` |
| geode's `engines/pypi_json.py` (from the slim Python tree) | `src/engines/pypi.rs` |
| geode's `settings.yml` | `src/settings.rs` |

`src/data/locales.json` holds SearXNG's own answers, per locale, for what the engines derive from it (the
Accept-Language header, DuckDuckGo's region, Brave's country and UI language, Google's hl/lr/cr, Bing's market,
Startpage's region and language, Mojeek's lb/arc, the Wikipedia host), computed by running SearXNG's code
(`tools/search/gen_rust_data.py` over the slim tree of `tools/search/slim.py`), so the port needs no Babel.

## Differences from upstream

- One browser identity for the requests (Chrome 149 on Android, TLS/HTTP2/headers consistent): no Nokia
  User-Agent. DuckDuckGo alone is asked as Firefox 151 on Android, as upstream asks it as Firefox. Bing then serves its mobile markup, whose
  title link wraps the `<h2>`; both markups are read.
- Wikipedia's summary API answers a redirect page with a 302; up to two redirects are followed.
- External bangs (`!!g` …) are left out (they only redirect a browser); DuckDuckGo quotes every `!word`.
- Engine suspensions and engine state persist between runs in the `--cache` folder (SearXNG keeps them in memory
  for its server's lifetime).
- A category bang (`!general`, `!it`) leaves the engines disabled by default out, as SearXNG's preferences do.
- A result without a host in its address is left out: since 12-2026 Brave gives most of its results as
  `/go/v1/<token>`, which only its own page's script can follow. A page of nothing else counts as Brave's failure.
- Bing gets the query and Accept-Language only (no `adlt=off`, `setlang`, `cc`): with them it answered visitors without
  cookies with nothing or with junk. A page whose every result fits the same one word of the query is no answer.
- Accept-Language names the region of the language's market where the search names none (`uk-UA`, not `uk-UK`).
- Any redirect of a Startpage search is a refusal (12-2026: it accepts the challenge, then sends the search away).
- DuckDuckGo is left alone for two minutes after a captcha (upstream asks it again at once).
- No web server, UI, plugins, answerers, translations or metrics.

## Upstream since the port

Gone through on 2026-12-25: `c360868e5..9d6818d9a` (115 commits). What touches something that is ported here:

| Upstream | Here |
|---|---|
| 219b63b20 ddg: skip results without a link | taken |
| 2d500cb6b ddg: Firefox impersonation, vqd kept by it and not by the User-Agent | taken (Firefox on Android) |
| 8db8dcca1 Accept-Language in Chrome's form | taken (the region: see above) |
| a7163d091 duckduckgo_web: default headers | not needed: that engine is not ported; the browser's own headers are always sent |
| c9c5d1b9b startpage without HTTP/2 | taken |
| 1e9bbd32b, a71b0aacd Anubis solvers (preact, by kind) | not needed: Startpage's kind (`fast`) is solved here since the port, preact is asked by none of these engines |
| cf3c20177 google without the Nokia User-Agent | taken, by bang only: it answers, but hides its results' addresses (`/url?q=CAES...`), which then counts as its failure |
| 38929d148, deab13e21 wikipedia: a User-Agent with a contact | not taken: a phone's search is a browser's, and names nobody; it answers |
| e8c749a30, a3a114c84 brave off by default, its addresses are cloaked | not taken: such results are left out here, the others stay |
| 3aa24311a a text field that is None | not needed: a string here |
| bb5d8579f EngineCache's table names | not needed: no SQL here |
| 6438ff578 highlight_content, b867c56a5 image proxy, 9ded3bec1 Tor check, f37dc91c1 Sec-Fetch of visitors | not needed: the web server's |
| 57ff753ad a crash is logged in full | not needed: no log here |

The rest are engines that are not ported (qwant 10db664f1, yahoo, seznam, yandex, mwmbl, wttr, braveapi and new ones),
plugins, translations, the web client, dependencies and `searx/data` (engine traits of Wikipedia: b1870c87d).

## Checks

- `cargo test --no-default-features` (no network, on the PC): unit tests, the engines' parsers on pages saved
  from the phone (`tests/fixtures`, `geode-search --dump DIR`), and `tests/parity.rs`: the merged, scored and
  ordered results equal SearXNG's own for the same pages (`tools/search/parity.py` writes
  `tests/fixtures/parity.json`).
- Build for the phone: `CARGO_TARGET_DIR=D:/gst cargo build --release --target aarch64-linux-android`.
