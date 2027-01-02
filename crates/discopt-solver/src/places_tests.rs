use super::*;
use crate::{Expr, Model, Var};
use discopt_core::bnb::spatial_solve::Extra;
use std::time::Duration;
use VarType::{Binary, Continuous};

const INF: f64 = f64::INFINITY;

struct Rng(u64);

impl Rng {
    fn int(&mut self, lo: i64, hi: i64) -> f64 {
        self.0 = (self.0.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
        (lo + ((self.0 >> 33) % (hi - lo + 1) as u64) as i64) as f64
    }
}

/// Two alike facilities for some customers, and 0/1 variables that each add to the demand of one of
/// them: at least `need` of them are 1.
struct Case {
    at: Vec<[f64; 2]>,
    /// What a unit to the right and one to the left of a customer cost, along each axis.
    slope: [[f64; 2]; 2],
    weight: Vec<f64>,
    more: Vec<f64>,
    need: f64,
    room: f64,
}

impl Case {
    fn new(rng: &mut Rng, n: usize, even: bool) -> Case {
        let mut slope = [[1.0; 2]; 2];
        if !even {
            slope = slope.map(|s| s.map(|_| rng.int(1, 3)));
        }
        Case {
            at: (0..n).map(|_| [rng.int(0, 9), rng.int(0, 9)]).collect(),
            slope,
            weight: (0..n).map(|_| rng.int(1, 5)).collect(),
            more: (0..n)
                .map(|_| rng.int(-1, 6))
                .map(|v| v.max(-0.5))
                .collect(),
            need: rng.int(0, n as i64),
            room: 0.1 * rng.int(5, 8) * n as f64,
        }
    }

    fn far(&self, i: usize, place: [f64; 2]) -> f64 {
        let along = |k: usize| {
            let d = place[k] - self.at[i][k];
            (self.slope[k][0] * d).max(-self.slope[k][1] * d)
        };
        along(0) + along(1)
    }

    /// The least cost for places and decisions: who gains the most from a facility is served there.
    fn cost(&self, a: [f64; 2], b: [f64; 2], on: usize) -> f64 {
        let n = self.at.len();
        let (mut sum, mut gain) = (0.0, Vec::new());
        for i in 0..n {
            let w = self.weight[i] + if on >> i & 1 == 1 { self.more[i] } else { 0.0 };
            let (p, q) = (w * self.far(i, a), w * self.far(i, b));
            sum += q;
            gain.push(p - q);
        }
        gain.sort_by(f64::total_cmp);
        // Between what has to be at the first, and what can be.
        let (least, most) = (n as f64 - self.room, self.room);
        let mut left = most;
        for (k, g) in gain.iter().enumerate() {
            let forced = (least - k as f64).clamp(0.0, 1.0);
            let part = if *g < 0.0 {
                left.clamp(0.0, 1.0)
            } else {
                forced
            };
            sum += part * g;
            left -= part;
        }
        sum
    }

    fn best(&self) -> f64 {
        let n = self.at.len();
        let grid: Vec<[f64; 2]> = (self.at.iter())
            .flat_map(|a| self.at.iter().map(move |b| [a[0], b[1]]))
            .collect();
        let mut best = INF;
        for on in (0..1usize << n).filter(|on| on.count_ones() as f64 >= self.need) {
            for a in &grid {
                for b in &grid {
                    best = best.min(self.cost(*a, *b, on));
                }
            }
        }
        best
    }

    /// The model, with distances in columns of their own or added up in one, and with an order.
    fn model(&self, summed: bool, rooms: [f64; 2], up: bool) -> Model {
        let n = self.at.len();
        let mut m = Model::new();
        let on: Vec<Var> = (0..n)
            .map(|_| m.add_var(Binary, 0.0, 1.0).unwrap())
            .collect();
        let all: Expr = on.iter().map(|&b| 1.0 * b).sum();
        m.add_constraint(self.need, all, INF).unwrap();
        let (mut goal, mut served, mut first) = (Expr::from(3.0), vec![Vec::new(); n], Vec::new());
        for room in rooms {
            let place: Vec<Var> = (0..2)
                .map(|_| m.add_var(Continuous, 0.0, 9.0).unwrap())
                .collect();
            first.push(place[0]);
            let mut total = Expr::from(0.0);
            for i in 0..n {
                let y = m.add_var(Continuous, 0.0, 1.0).unwrap();
                served[i].push(y);
                total += 1.0 * y;
                let mut far = Expr::from(0.0);
                for k in 0..2 {
                    let t = m.add_var(Continuous, 0.0, 60.0).unwrap();
                    let (a, [r, l]) = (self.at[i][k], self.slope[k]);
                    m.add_constraint(-r * a, t - r * place[k], INF).unwrap();
                    m.add_constraint(l * a, t + l * place[k], INF).unwrap();
                    far += 1.0 * t;
                }
                if summed {
                    let d = m.add_var(Continuous, 0.0, 120.0).unwrap();
                    m.add_constraint(0.0, d - far, 0.0).unwrap();
                    far = 1.0 * d;
                }
                goal += (self.weight[i] + self.more[i] * on[i]) * (y * far);
            }
            m.add_constraint(-INF, total, room).unwrap();
        }
        for y in served {
            m.add_constraint(1.0, y.into_iter().map(|y| 1.0 * y).sum::<Expr>(), 1.0)
                .unwrap();
        }
        m.add_constraint(-INF, first[0] - first[1], 0.0).unwrap();
        let sense = if up {
            (ObjectiveSense::Maximize, -goal)
        } else {
            (ObjectiveSense::Minimize, goal)
        };
        m.set_objective(sense.0, sense.1).unwrap();
        m
    }
}

fn repr(m: &Model) -> ModelRepr {
    crate::kept::Kept::of(m, None).split().0
}

fn options() -> SolveOptions {
    SolveOptions {
        time_limit: Some(Duration::from_secs(60)),
        extra: Extra::default(),
        ..Default::default()
    }
}

/// The program has the value of the best pair of places, decisions and shares, and its point is one
/// of the model.
#[test]
fn the_grid_has_the_optimum() {
    let mut rng = Rng(11);
    let mut checked = 0;
    for k in 0..12 {
        let case = Case::new(&mut rng, 3 + k % 2, k % 3 == 0);
        let up = k % 4 == 1;
        let model = repr(&case.model(k % 2 == 0, [case.room; 2], up));
        let found = solve(&model, &options()).unwrap_or_else(|| panic!("case {k} is not read"));
        let sign = if up { -1.0 } else { 1.0 };
        let (v, b) = (found.objective.unwrap() * sign, found.bound.unwrap() * sign);
        let best = case.best() + 3.0;
        assert!(
            (v - best).abs() < 1e-5 * best.max(1.0),
            "case {k}: {v}, not {best}"
        );
        assert!(
            b <= best + 1e-5 * best.max(1.0),
            "case {k}: bound {b} above {best}"
        );
        assert_eq!(found.status, SolveStatus::Optimal, "case {k}");
        checked += 1;
    }
    assert_eq!(checked, 12);
}

/// No place of a finer grid is better than the kinks.
#[test]
fn nothing_between_the_kinks_is_better() {
    let mut rng = Rng(5);
    let case = Case::new(&mut rng, 3, false);
    let on = (0..8usize).find(|on| on.count_ones() as f64 >= case.need);
    let fine = |k: f64| [[0.37 * k, 0.53 * k], [9.0 - 0.41 * k, 0.29 * k + 2.0]];
    let best = case.best();
    let mut checked = 0;
    for a in 0..17 {
        for b in 0..17 {
            for (p, q) in [(0, 0), (0, 1), (1, 1)] {
                let c = case.cost(fine(a as f64)[p], fine(b as f64)[q], on.unwrap());
                assert!(c >= best - 1e-9);
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 867);
}

/// Facilities that differ cannot be counted, and a distance that is to be great is not at a kink.
#[test]
fn other_models_are_left_alone() {
    let mut rng = Rng(3);
    let mut case = Case::new(&mut rng, 3, true);
    let of = |c: &Case, rooms| solve(&repr(&c.model(true, rooms, false)), &options());
    assert!(of(&case, [2.0, 2.0]).is_some());
    assert!(of(&case, [2.0, 2.5]).is_none());
    case.more[1] = -case.weight[1] - 1.0;
    assert!(of(&case, [2.0, 2.0]).is_none());
}

/// A coordinate that has to stay left of all customers is at its end.
#[test]
fn an_end_of_a_coordinate_is_a_place() {
    let roof = Roof(vec![
        (exact(-1.0).unwrap(), exact(4.0).unwrap()),
        (exact(1.0).unwrap(), exact(-4.0).unwrap()),
    ]);
    let axis = |lo: f64, hi: f64| Axis {
        low: exact(lo),
        high: exact(hi),
        of: vec![(roof.clone(), Factor::default())],
    };
    let of = |lo: f64, hi: f64| -> Option<Vec<f64>> {
        let all = axis(lo, hi).candidates()?;
        Some(all.iter().map(|q| q.to_f64().unwrap()).collect())
    };
    assert_eq!(of(0.0, 9.0), Some(vec![4.0]));
    assert_eq!(of(0.0, 3.0), Some(vec![3.0]));
    assert_eq!(of(5.5, INF), Some(vec![5.5]));
    assert_eq!(of(-INF, INF), Some(vec![4.0]));
}
