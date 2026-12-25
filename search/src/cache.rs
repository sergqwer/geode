// SPDX-License-Identifier: AGPL-3.0-or-later
//! What an engine keeps between searches (searx.enginelib.EngineCache: DuckDuckGo's vqd tokens, Mojeek's captcha
//! cookie, Startpage's sc code and Anubis pass) and which engines are suspended (searx.search.processors.abstract
//! SuspendedStatus) — in one JSON file in the folder given by --cache (the app passes files/search), or only in
//! memory for one search without it.

use crate::util::unix_now;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// ExpireCacheCfg.MAXHOLD_TIME: a value set without an expiry is held 7 days
pub const MAXHOLD_TIME: u64 = 60 * 60 * 24 * 7;

#[derive(Default, Serialize, Deserialize)]
struct State {
    /// engine -> key -> (value, expires at, unix seconds)
    #[serde(default)]
    values: BTreeMap<String, BTreeMap<String, (String, u64)>>,
    /// engine -> suspension
    #[serde(default)]
    suspended: BTreeMap<String, Suspended>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Suspended {
    pub until: u64,
    pub reason: String,
    pub continuous_errors: u32,
}

pub struct Cache {
    path: Option<PathBuf>,
    state: RefCell<State>,
    dirty: RefCell<bool>,
}

impl Cache {
    pub fn memory() -> Cache {
        Cache { path: None, state: RefCell::new(State::default()), dirty: RefCell::new(false) }
    }

    /// The cache in `dir` (created if missing); a file that cannot be read, or is not whole JSON (cut short, another
    /// version's), is started afresh: the cache only saves work, it never stops a search.
    pub fn open(dir: impl Into<PathBuf>) -> Cache {
        let dir: PathBuf = dir.into();
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("geode-search.json");
        let mut state: State =
            std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        // drop what has expired
        let now = unix_now();
        for kv in state.values.values_mut() {
            kv.retain(|_, (_, exp)| *exp > now);
        }
        state.values.retain(|_, kv| !kv.is_empty());
        Cache { path: Some(path), state: RefCell::new(state), dirty: RefCell::new(false) }
    }

    pub fn get(&self, engine: &str, key: &str) -> Option<String> {
        let now = unix_now();
        let st = self.state.borrow();
        let (v, exp) = st.values.get(engine)?.get(key)?;
        (*exp > now).then(|| v.clone())
    }

    /// EngineCache.set: `expire` seconds (None: MAXHOLD_TIME)
    pub fn set(&self, engine: &str, key: &str, value: &str, expire: Option<u64>) {
        let exp = unix_now() + expire.unwrap_or(MAXHOLD_TIME).min(MAXHOLD_TIME);
        self.state
            .borrow_mut()
            .values
            .entry(engine.to_string())
            .or_default()
            .insert(key.to_string(), (value.to_string(), exp));
        *self.dirty.borrow_mut() = true;
    }

    /// The suspension still in force for an engine.
    pub fn suspended(&self, engine: &str) -> Option<Suspended> {
        let st = self.state.borrow();
        // whole seconds: a zero suspension (DuckDuckGo's captcha) is over at once
        st.suspended.get(engine).filter(|s| s.until > unix_now()).cloned()
    }

    /// The engine's errors in a row so far (SuspendedStatus.continuous_errors), the suspension over or not.
    pub fn continuous_errors(&self, engine: &str) -> u32 {
        self.state.borrow().suspended.get(engine).map_or(0, |s| s.continuous_errors)
    }

    /// SuspendedStatus.suspend
    pub fn suspend(&self, engine: &str, seconds: u64, reason: &str) {
        let mut st = self.state.borrow_mut();
        let s = st.suspended.entry(engine.to_string()).or_default();
        s.continuous_errors += 1;
        s.until = unix_now() + seconds;
        s.reason = reason.to_string();
        *self.dirty.borrow_mut() = true;
    }

    /// Which of the selected engines a search asks, and the suspended ones it leaves out (each with its
    /// suspension). A search is never left with nothing to ask: when every selected engine is suspended, all are
    /// asked anyway (a suspension saves the engines' patience, it must not empty the search).
    pub fn to_ask<'a>(&self, engines: &[&'a str]) -> (Vec<&'a str>, Vec<(&'a str, Suspended)>) {
        let mut ask = Vec::new();
        let mut left_out = Vec::new();
        for &e in engines {
            match self.suspended(e) {
                Some(s) => left_out.push((e, s)),
                None => ask.push(e),
            }
        }
        if ask.is_empty() {
            return (engines.to_vec(), Vec::new());
        }
        (ask, left_out)
    }

    /// SuspendedStatus.resume: after an answer
    pub fn resume(&self, engine: &str) {
        if self.state.borrow_mut().suspended.remove(engine).is_some() {
            *self.dirty.borrow_mut() = true;
        }
    }

    /// Written aside and renamed into place, only if something changed. The file aside is this save's own (the
    /// process and a counter): searches run at once (the agent's queries, the app's) never write into one
    /// another's, and a reader sees the old file or the new one whole, never a part (the last save wins).
    pub fn save(&self) {
        static SAVES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let Some(path) = &self.path else { return };
        if !*self.dirty.borrow() {
            return;
        }
        let n = SAVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = path.with_extension(format!("json.{}-{n}.tmp", std::process::id()));
        if let Ok(b) = serde_json::to_vec(&*self.state.borrow())
            && std::fs::write(&tmp, b).is_ok()
        {
            if std::fs::rename(&tmp, path).is_err() {
                let _ = std::fs::remove_file(&tmp);
            }
        } else {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_and_suspensions_survive_a_save() {
        let dir = std::env::temp_dir().join(format!("geode-search-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        {
            let c = Cache::open(&dir);
            c.set("duckduckgo", "vqd//q", "4-123", Some(3600));
            c.set("x", "gone", "v", Some(0));
            c.suspend("google", 86400, "SearxEngineAccessDeniedException");
            c.suspend("mojeek", 0, "x");
            c.save();
        }
        let c = Cache::open(&dir);
        assert_eq!(c.get("duckduckgo", "vqd//q").as_deref(), Some("4-123"));
        assert_eq!(c.get("x", "gone"), None);
        assert_eq!(c.suspended("google").unwrap().reason, "SearxEngineAccessDeniedException");
        // a zero suspension (DuckDuckGo's captcha) is over at once
        assert!(c.suspended("mojeek").is_none());
        c.resume("google");
        assert!(c.suspended("google").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_search_always_has_engines_to_ask() {
        let c = Cache::memory();
        let all = ["duckduckgo", "brave", "bing", "wikipedia"];
        assert_eq!(c.to_ask(&all), (all.to_vec(), vec![]));
        c.suspend("brave", 3600, "SearxEngineTooManyRequestsException");
        let (ask, out) = c.to_ask(&all);
        assert_eq!(ask, ["duckduckgo", "bing", "wikipedia"]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, "brave");
        assert_eq!(out[0].1.reason, "SearxEngineTooManyRequestsException");
        // every one suspended: all asked anyway, none reported as left out
        for e in all {
            c.suspend(e, 86400, "SearxEngineAccessDeniedException");
        }
        assert_eq!(c.to_ask(&all), (all.to_vec(), vec![]));
        assert_eq!(c.continuous_errors("brave"), 2);
        assert_eq!(c.continuous_errors("github"), 0);
    }

    fn test_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("geode-search-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn a_corrupt_or_partial_file_is_an_empty_cache() {
        let dir = test_dir("corrupt");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("geode-search.json");
        let whole = r#"{"values":{},"suspended":{"brave":{"until":99999999999,"reason":"x","continuous_errors":2}}}"#;
        for bad in [&whole[..whole.len() / 2], "", "\0\0\0", "[1,2]", r#"{"suspended":{"brave":7}}"#, "\u{feff}{"] {
            std::fs::write(&file, bad).unwrap();
            let c = Cache::open(&dir);
            assert!(c.suspended("brave").is_none(), "{bad:?}");
            c.set("duckduckgo", "k", "v", None);
            c.save();
            assert_eq!(Cache::open(&dir).get("duckduckgo", "k").as_deref(), Some("v"), "{bad:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_saves_leave_a_whole_file() {
        let dir = test_dir("concurrent");
        let writers: Vec<_> = (0..8)
            .map(|i| {
                let dir = dir.clone();
                std::thread::spawn(move || {
                    for j in 0..40 {
                        let c = Cache::open(&dir);
                        c.set("duckduckgo", &format!("k{i}-{j}"), &"v".repeat(4000), None);
                        c.suspend("brave", 60, "SearxEngineTooManyRequestsException");
                        c.save();
                    }
                })
            })
            .collect();
        // a reader meanwhile: every read is whole JSON (or no file yet / the file being replaced)
        for _ in 0..200 {
            if let Ok(b) = std::fs::read(dir.join("geode-search.json")) {
                assert!(serde_json::from_slice::<State>(&b).is_ok(), "a partial file was read");
            }
        }
        for w in writers {
            w.join().unwrap();
        }
        assert!(Cache::open(&dir).suspended("brave").is_some());
        let others: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n != "geode-search.json")
            .collect();
        assert!(others.is_empty(), "left behind: {others:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
