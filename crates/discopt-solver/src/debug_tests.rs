//! One who listens to a solve hears of every node, and changes nothing in it (#2933).

use crate::{solve, solve_convex_once, solve_geometric, solve_lp, Expr, Model};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions};
use discopt_core::debug::{self, At, Column, Listener, Look, Node, Own, Search, Step};
use discopt_core::expr::{ModelRepr, ObjectiveSense, VarType};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

/// What was heard of one search, checked as it came.
pub(crate) struct Heard {
    pub(crate) method: &'static str,
    path: Vec<&'static str>,
    model: ModelRepr,
    pub(crate) own: Vec<Own>,
    pub(crate) steps: HashMap<At, usize>,
    pub(crate) nodes: HashMap<u64, Node>,
    boxes: HashMap<u64, (Vec<f64>, Vec<f64>)>,
    bound: Option<f64>,
    points: usize,
    ended: Option<String>,
    parts: usize,
}

struct Ears(Rc<RefCell<Vec<Heard>>>);

impl Ears {
    fn now(&self, f: impl FnOnce(&mut Heard)) {
        let mut all = self.0.borrow_mut();
        // Those inside of it have ended.
        f(all
            .iter_mut()
            .rfind(|h| h.ended.is_none())
            .expect("one began"));
    }
}

impl Listener for Ears {
    fn looks(&self) -> bool {
        true
    }

    fn begins(&mut self, search: &Search<'_>) {
        self.0.borrow_mut().push(Heard {
            method: search.method,
            path: search.path.clone(),
            model: search.model.clone(),
            own: Vec::new(),
            steps: HashMap::new(),
            nodes: HashMap::new(),
            boxes: HashMap::new(),
            bound: None,
            points: 0,
            ended: None,
            parts: 0,
        });
    }

    fn columns(&mut self, own: Vec<Own>) {
        self.now(|h| h.own = own);
    }

    fn step(&mut self, step: &Step<'_>) {
        self.now(|h| h.step(step));
    }

    fn drops(&mut self, node: &Node) {
        assert!(node.id == 0 && node.parent.is_some());
    }

    fn enters(&mut self, _: &'static str) {
        let mut all = self.0.borrow_mut();
        all.last_mut().into_iter().for_each(|h| h.parts += 1);
    }
}

fn near(a: f64, b: f64) -> bool {
    a == b || (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0)
}

impl Heard {
    fn step(&mut self, step: &Step<'_>) {
        *self.steps.entry(step.at).or_default() += 1;
        let sign = match self.model.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        // The bound only gets better and stays on its side of the best value.
        let better = |b: f64, a: f64| near(a, b) || sign * b > sign * a;
        if let Some(b) = step.bound {
            assert!(
                self.bound.is_none_or(|a| better(b, a)),
                "{b} after {:?}",
                self.bound
            );
            assert!(
                step.best.is_none_or(|v| better(v, b)),
                "{b} past {:?}",
                step.best
            );
            self.bound = step.bound;
        }
        match step.at {
            At::IncumbentFound => {
                let mut check = PointCheck::new(&self.model).unwrap();
                let p = check.check(step.found.expect("a point"));
                let p = p.unwrap_or_else(|e| panic!("{}: not a point: {e:?}", self.method));
                assert!(near(p.objective, step.best.unwrap()), "{:?}", step.best);
                self.points += 1;
            }
            At::Terminated => self.ended = step.ended.map(str::to_string),
            _ => {}
        }
        if let Some(node) = &step.node {
            self.node(step.at, node, step.look);
        }
    }

    fn node(&mut self, at: At, node: &Node, look: &dyn Look) {
        let number = node.id;
        assert!(number > 0);
        if let Some(before) = self.nodes.insert(number, *node) {
            assert_eq!((before.parent, before.depth), (node.parent, node.depth));
        }
        assert_eq!(node.parent.is_none(), node.split.is_none(), "{node:?}");
        assert_eq!(node.fate.is_some(), at == At::AfterProcess, "{node:?}");
        if let Some(up) = node.parent {
            assert_eq!(self.nodes[&up].depth + 1, node.depth);
        }
        if at != At::AfterSelect {
            return;
        }
        let n = self.model.n_vars;
        let (lo, hi) = look.domain().expect("a box");
        assert!(lo.len() == hi.len() && lo.len() >= n);
        if let Some(s) = node.split {
            let j = match s.col {
                Column::Var(j) => j,
                Column::Own(k) => n + k,
                Column::Unknown => panic!("node {number} splits no column we know"),
            };
            let held = if s.upper {
                hi[j] <= s.at || near(hi[j], s.at)
            } else {
                lo[j] >= s.at || near(lo[j], s.at)
            };
            assert!(held, "node {number}: {s:?} but [{}, {}]", lo[j], hi[j]);
        }
        if let Some((l, u)) = node.parent.and_then(|p| self.boxes.get(&p)) {
            for j in 0..n {
                let low = lo[j] >= l[j] || near(lo[j], l[j]);
                let high = hi[j] <= u[j] || near(hi[j], u[j]);
                assert!(
                    low && high || lo[j].is_nan(),
                    "node {number} has more of column {j} than its parent"
                );
            }
        }
        self.boxes.insert(number, (lo, hi));
    }
}

/// `f`, and what was heard of it.
pub(crate) fn hear<T>(f: impl FnOnce() -> T) -> (T, Vec<Heard>) {
    let all = Rc::new(RefCell::new(Vec::new()));
    let out = {
        let _listening = debug::listen(Box::new(Ears(all.clone())));
        f()
    };
    (out, all.take())
}

pub(crate) fn load(name: &str) -> ModelRepr {
    let dir = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../python/tests/data/minlplib_nl"
    );
    discopt_core::nl_parser::parse_nl_file(&format!("{dir}/{name}.nl")).unwrap()
}

/// All of an answer but its times.
fn answer(s: &Solution) -> String {
    format!(
        "{:?} {:?} {:?} {:?} {:?} {} {:?}",
        s.method, s.status, s.objective, s.bound, s.root_bound, s.nodes, s.x
    )
}

/// Solve `m` with and without one who listens; what was heard. The solver's time stands still:
/// some of its searches begin after so many seconds, and a machine that pauses in one of the
/// two solves would make them differ.
fn same(name: &str, m: &ModelRepr) -> Vec<Heard> {
    let _still = discopt_core::clock::hasten(0.0);
    let opts = SolveOptions {
        max_nodes: 300,
        ..SolveOptions::default()
    };
    let plain = solve(m, &opts).unwrap();
    let (told, heard) = hear(|| solve(m, &opts).unwrap());
    assert_eq!(answer(&plain), answer(&told), "{name}");
    assert!(!heard.is_empty(), "{name}");
    for h in &heard {
        assert!(h.ended.is_some(), "{name}: {} never ended", h.method);
        let left = h.nodes.values().filter(|n| n.fate.is_none()).count();
        assert_eq!(left, 0, "{name}: {} nodes", h.nodes.len());
        let own = h
            .own
            .iter()
            .find(|o| o.text.is_empty() || o.text == "auxiliary");
        assert!(own.is_none(), "{name}: {own:?}");
    }
    // The one that gave the answer has its last word.
    let last = heard
        .iter()
        .find(|h| h.bound == plain.bound && h.ended.as_deref() == Some(plain.status.name()));
    assert!(
        last.is_some(),
        "{name}: {:?}",
        heard
            .iter()
            .map(|h| (h.method, &h.path, h.bound))
            .collect::<Vec<_>>()
    );
    if plain.x.is_some() {
        assert!(heard.iter().any(|h| h.points > 0), "{name}");
    }
    heard
}

#[test]
fn one_who_listens_hears_of_every_node_and_changes_nothing() {
    let (mut nodes, mut methods) = (0, HashMap::new());
    for name in [
        "flay03m",
        "m3",
        "st_testgr3",
        "nvs12",
        "syn05hfsg",
        "gbd",
        "alan", // convex
        "ex1224",
        "gkocis",
        "haverly",
        "nvs09",
        "nvs13",
        "nvs21",
        "st_e29",
        "st_e36",
        "ex14_1_7",
        "ex8_5_3",
        "ex4_1_5",
        "st_e38",
        "ex7_3_1", // not
    ] {
        for h in same(name, &load(name)) {
            nodes += h.nodes.len();
            *methods.entry(h.method).or_insert(0) += h.nodes.len();
            let steps = |at| h.steps.get(&at).copied().unwrap_or(0);
            assert!(steps(At::AfterSelect) == steps(At::AfterProcess), "{name}");
            assert_eq!(steps(At::Terminated), 1, "{name}");
        }
    }
    assert!(
        nodes > 500 && methods["convex"] > 100 && methods["spatial"] > 300,
        "{methods:?}"
    );
}

/// Offers a point, and wishes for a split at each of the first nodes.
struct Steers {
    point: Vec<f64>,
    at: Column,
    taken: Rc<RefCell<Vec<Column>>>,
}

impl Listener for Steers {
    fn step(&mut self, step: &Step<'_>) {
        if step.at == At::IterStart && step.nodes == 1 {
            assert!(debug::offer(self.point.clone()));
        }
        // For ever, it would not come to a proof.
        if step.at == At::BeforeImport && step.nodes < 30 {
            assert!(debug::split_at(self.at));
        }
        if let Some(debug::Fate::Branched(col, _)) = step.node.and_then(|n| n.fate) {
            self.taken.borrow_mut().push(col);
        }
    }
}

/// What a listener asks for is done, where it is sound: a point that breaks a constraint is
/// not taken, and a column of one value is not split.
#[test]
fn a_listener_may_offer_points_and_wish_for_splits() {
    let model = load("nvs05");
    let opts = SolveOptions {
        max_nodes: 2000,
        ..SolveOptions::default()
    };
    let plain = solve(&model, &opts).unwrap();
    let best = plain.x.clone().unwrap();
    let broken: Vec<f64> = best.iter().map(|v| 0.9 * v).collect();
    for (point, at) in [(best, Column::Var(1)), (broken, Column::Var(0))] {
        let taken: Rc<RefCell<Vec<_>>> = Rc::default();
        let steers = Steers {
            point,
            at,
            taken: taken.clone(),
        };
        let listening = debug::listen(Box::new(steers));
        let s = solve(&model, &opts).unwrap();
        drop(listening);
        let taken = taken.take();
        let there = taken.iter().take(15).filter(|&&t| t == at).count();
        assert!(there > 10, "{there} {taken:?}");
        let (a, b) = (s.objective.unwrap(), plain.objective.unwrap());
        assert_eq!(s.status, plain.status);
        assert!((a - b).abs() <= 1e-4 * b.abs(), "{a} {b}");
        assert!(s.bound.unwrap() <= b + 1e-6);
    }
    // Nobody listens: nothing is taken.
    assert!(!debug::offer(vec![0.0]) && !debug::split_at(Column::Var(0)) && !debug::is_steered());
}

/// A model whose presolve takes out, turns round and scales columns, and that needs a tree.
fn lots(seed: &mut u64) -> ModelRepr {
    let mut int = |lo: i64, hi: i64| {
        *seed = (seed.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
        (lo + ((*seed >> 33) % (hi - lo + 1) as u64) as i64) as f64
    };
    let mut m = Model::new();
    let zero = || Expr::from(0.0);
    let (mut cost, mut all) = (zero(), zero());
    let mut used: Vec<Expr> = (0..4).map(|_| zero()).collect();
    for _ in 0..14 {
        let on = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
        let units = m.add_var(VarType::Integer, 0.0, 15.0).unwrap();
        let lots = m.add_var(VarType::Continuous, 0.0, 10.0).unwrap();
        m.add_constraint(f64::NEG_INFINITY, units - int(7, 15) * on, 0.0)
            .unwrap();
        m.add_constraint(4.0, 3.0 * lots + 2.0 * on - units, 4.0)
            .unwrap();
        cost = cost + int(20, 60) * on + int(2, 9) * units + int(1, 3) * lots;
        all += units;
        for u in &mut used {
            *u = u.clone() + int(1, 9) * units;
        }
    }
    m.add_constraint(int(40, 60), all, f64::INFINITY).unwrap();
    for u in used {
        m.add_constraint(f64::NEG_INFINITY, u, int(250, 330))
            .unwrap();
    }
    m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
    crate::kept::Kept::of(&m, None).split().0
}

/// A method without a tree is told of once, with its answer, and only if there is one: another
/// method takes the rest up.
#[test]
fn a_method_without_a_tree_is_told_of_at_its_end() {
    let inf = f64::INFINITY;
    let opts = SolveOptions::default();
    let own = |m: &Model| crate::kept::Kept::of(m, None).split().0;
    let once = |heard: &[Heard], method, path: &[&str], s: &Solution| {
        assert_eq!(heard.len(), 1, "{method}");
        let h = &heard[0];
        assert_eq!((h.method, &h.path[..]), (method, path));
        assert_eq!(h.ended.as_deref(), Some(s.status.name()));
        assert_eq!((h.bound, h.nodes.len()), (s.bound, 0));
        assert_eq!(h.points, usize::from(s.x.is_some()), "{method}");
    };

    let lp = |least: f64| {
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, 0.0, 10.0).unwrap();
        let y = m.add_var(VarType::Continuous, 0.0, 10.0).unwrap();
        m.set_objective(ObjectiveSense::Maximize, 3.0 * x + 2.0 * y + 1.0)
            .unwrap();
        m.add_constraint(-inf, x + y, 12.0).unwrap();
        m.add_constraint(least, x + 2.0 * y, inf).unwrap();
        own(&m)
    };
    for (least, value) in [(0.0, Some(35.0)), (16.0, Some(33.0)), (25.0, None)] {
        let m = lp(least);
        let plain = solve_lp(&m, &opts).unwrap().unwrap().solution;
        let (told, heard) = hear(|| solve_lp(&m, &opts).unwrap().unwrap().solution);
        assert_eq!(answer(&plain), answer(&told));
        assert_eq!(plain.objective.map(|v| v.round()), value);
        once(&heard, "linear", &[], &told);
    }

    // `x^2 + exp(y)`, whose multipliers prove it, and with a gap that no bound closes.
    let mut m = Model::new();
    let x = m.add_var(VarType::Continuous, -5.0, 5.0).unwrap();
    let y = m.add_var(VarType::Continuous, -5.0, 4.0).unwrap();
    m.set_objective(ObjectiveSense::Minimize, x.pow(2.0) + y.exp())
        .unwrap();
    m.add_constraint(1.0, x + y, inf).unwrap();
    let m = own(&m);
    let solved = |opts: &SolveOptions| solve_convex_once(&m, opts, None, None).unwrap();
    let plain = solved(&opts).unwrap().solution;
    let (told, heard) = hear(|| solved(&opts).unwrap().solution);
    assert_eq!(answer(&plain), answer(&told));
    once(&heard, "convex", &[], &told);
    let open = SolveOptions {
        rel_gap: 0.0,
        abs_gap: 0.0,
        ..SolveOptions::default()
    };
    let (told, heard) = hear(|| solved(&open).unwrap().solution);
    assert_eq!(told.status, crate::SolveStatus::Unresolved);
    assert!(heard.is_empty());

    // One term alone is linear in the logarithms.
    let mut m = Model::new();
    let x = m.add_var(VarType::Continuous, 0.5, 4.0).unwrap();
    let y = m.add_var(VarType::Continuous, 0.5, 4.0).unwrap();
    m.set_objective(ObjectiveSense::Minimize, x * y.pow(2.0))
        .unwrap();
    m.add_constraint(1.0, x * y, inf).unwrap();
    let m = own(&m);
    let plain = solve_geometric(&m, &opts).unwrap().unwrap();
    let (told, heard) = hear(|| solve_geometric(&m, &opts).unwrap().unwrap());
    assert_eq!(answer(&plain), answer(&told));
    let last = heard.last().unwrap();
    assert_eq!(last.path, [crate::IN_LOGS]);
    assert_eq!(last.ended.as_deref(), Some("optimal"));
}

#[test]
fn a_linear_model_is_told_of_in_its_own_columns() {
    let (mut seed, mut nodes, mut points) = (2933u64, 0, 0);
    for k in 0..8 {
        for h in same(&format!("lots {k}"), &lots(&mut seed)) {
            assert_eq!(h.method, "linear");
            nodes += h.nodes.len();
            points += h.points;
        }
    }
    assert!(nodes > 100 && points >= 8, "{nodes} nodes, {points} points");
}
