//! The solve as one HTML file that needs nothing else: `view.html` with the data of
//! [`everything`](super::viz::everything) in it.

use super::record::Record;

const PAGE: &str = include_str!("view.html");
const PLACE: &str = "\"DATA\"";

/// The page of a solve that has come to `t`.
pub(crate) fn page(record: &Record, t: f64) -> String {
    let data = super::viz::everything(record, t).to_string();
    // A name of the model must not end the script that holds the data.
    let data = data.replace('<', "\\u003c").replace('\u{2028}', "\\u2028");
    PAGE.replacen(PLACE, &data.replace('\u{2029}', "\\u2029"), 1)
}
