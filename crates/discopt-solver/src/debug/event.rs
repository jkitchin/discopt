//! What happens in a solve, as [`Record`](super::record::Record) takes it in and as a trace
//! file has it: one JSON object per line.
//!
//! A number that JSON has no word for (an infinite bound, a value that does not exist) is
//! left out or `null`. A column is a number: the variables of the search's model first, then
//! the search's own columns in their order.

use serde::{Deserialize, Serialize};

/// The first word of a trace.
pub(crate) const TRACE: &str = "discopt-trace/1";

/// `column <= at` or `column >= at`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Cut {
    pub(crate) column: Option<usize>,
    pub(crate) upper: bool,
    pub(crate) at: f64,
}

/// What the relaxation of a node gave.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Lp {
    pub(crate) status: String,
    /// What is proved with it.
    pub(crate) bound: Option<f64>,
    /// Its own optimal value.
    pub(crate) value: Option<f64>,
    pub(crate) iterations: usize,
}

/// One of the search's own columns.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Term {
    /// The function it stands for.
    pub(crate) text: String,
    pub(crate) reads: Vec<Option<usize>>,
}

/// How far a term is from its function at a relaxation's point.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Gap {
    pub(crate) column: usize,
    /// The values of what the term reads.
    #[serde(default)]
    pub(crate) at: Vec<Option<f64>>,
    pub(crate) value: f64,
    /// `None` where the function has no value there.
    pub(crate) truth: Option<f64>,
}

impl Gap {
    /// The distance; infinite where the function has no value.
    pub(crate) fn size(&self) -> f64 {
        self.truth.map_or(f64::INFINITY, |t| (t - self.value).abs())
    }
}

/// A part of the objective and the values it can take in the box of the root.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Part {
    pub(crate) text: String,
    pub(crate) low: Option<f64>,
    pub(crate) high: Option<f64>,
    pub(crate) reads: Vec<usize>,
}

/// A row of a model as a person writes it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Row {
    pub(crate) name: String,
    pub(crate) text: String,
}

/// The model a search was given.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Form {
    /// `minimize` or `maximize`.
    pub(crate) sense: String,
    pub(crate) objective: String,
    /// Names of its columns.
    pub(crate) names: Vec<String>,
    /// The columns that take whole numbers.
    pub(crate) integers: Vec<usize>,
    pub(crate) low: Vec<Option<f64>>,
    pub(crate) high: Vec<Option<f64>>,
    /// As many as [`ROWS`], and how many there are.
    pub(crate) rows: Vec<Row>,
    pub(crate) n_rows: usize,
}

/// Rows of a model that a trace writes out.
pub(crate) const ROWS: usize = 2000;

/// A node that is done with.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Node {
    /// From 1, in the order the search took them up.
    pub(crate) node: u64,
    pub(crate) parent: Option<u64>,
    pub(crate) depth: u32,
    pub(crate) split: Option<Cut>,
    /// The best bound proved for it. Its event has a bound too, that of the search.
    #[serde(rename = "own_bound")]
    pub(crate) bound: Option<f64>,
    pub(crate) lp: Option<Lp>,
    /// One of the words of [`Fate`](discopt_core::debug::Fate).
    pub(crate) fate: String,
    /// Where it was split.
    pub(crate) branch: Option<(Option<usize>, f64)>,
    /// Columns whose bounds are not those of the parent, or of the model for a root.
    #[serde(default)]
    pub(crate) moved: Vec<(usize, Option<f64>, Option<f64>)>,
    /// The terms furthest from their functions, the furthest first.
    #[serde(default)]
    pub(crate) gaps: Vec<Gap>,
    /// Integer columns with a fraction at the relaxation's point.
    pub(crate) fractional: Option<usize>,
    /// The first constraint that this point breaks.
    pub(crate) breaks: Option<usize>,
}

/// Where the search stands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Mark {
    /// Seconds, without the time that someone thought about a pause.
    pub(crate) t: f64,
    pub(crate) nodes: usize,
    pub(crate) open: usize,
    pub(crate) bound: Option<f64>,
    pub(crate) best: Option<f64>,
}

/// Something that happened.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub(crate) enum Event {
    /// The first line.
    Solve {
        trace: String,
        solver: String,
        file: Option<String>,
        settings: Vec<(String, String)>,
        form: Form,
    },
    /// A part of the solve begins.
    Enter { t: f64, part: String },
    /// It is over.
    Leave { t: f64, part: String },
    /// A search begins, inside of the last one that has not ended.
    Search {
        t: f64,
        method: String,
        /// The other forms of the model that it is one of.
        path: Vec<String>,
        form: Form,
    },
    /// The search has these columns behind its variables now.
    Terms { t: f64, terms: Vec<Term> },
    /// The parts of its objective, in the box of the root.
    Objective { parts: Vec<Part> },
    /// A node is done with.
    Node {
        #[serde(flatten)]
        at: Mark,
        #[serde(flatten)]
        node: Node,
    },
    /// An open node is closed without having been taken up.
    Drop {
        t: f64,
        parent: Option<u64>,
        split: Option<Cut>,
        bound: Option<f64>,
    },
    /// A better point: its columns that are not 0.
    Point {
        #[serde(flatten)]
        at: Mark,
        x: Vec<(usize, f64)>,
    },
    /// Someone changed the search.
    Steer {
        t: f64,
        node: Option<u64>,
        command: String,
        outcome: String,
    },
    /// The search is over.
    End {
        #[serde(flatten)]
        at: Mark,
        status: String,
    },
    /// The solve is over.
    Done {
        t: f64,
        status: String,
        objective: Option<f64>,
        bound: Option<f64>,
        nodes: usize,
        /// Its point in the variables of the model, if it has one.
        x: Vec<(usize, f64)>,
    },
}

impl Event {
    /// Its line in a trace.
    pub(crate) fn line(&self) -> String {
        serde_json::to_string(self).expect("nothing in it can fail")
    }
}
