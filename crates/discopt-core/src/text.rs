//! Formulas as a person writes them, in the names of the model (#2933).

use crate::bnb::mccormick_patch::Univariate;
use crate::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode, IndexSpec, MathFunc,
    ModelRepr, ObjectiveSense, UnOp,
};

/// How tightly a piece of text binds: what needs brackets where.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Binds {
    Sum,
    Product,
    Power,
    Atom,
}

/// A formula.
#[derive(Clone, Debug, PartialEq)]
pub struct Text {
    text: String,
    binds: Binds,
}

/// What stands for a part that is left out.
const MORE: &str = "...";

impl Text {
    /// A name, or anything else that needs no brackets.
    pub fn atom(text: impl Into<String>) -> Text {
        Text {
            text: text.into(),
            binds: Binds::Atom,
        }
    }

    /// A number.
    pub fn number(v: f64) -> Text {
        Text {
            text: number(v),
            binds: if v < 0.0 { Binds::Sum } else { Binds::Atom },
        }
    }

    /// `name(of)`.
    pub fn call(name: &str, of: &[Text]) -> Text {
        let of: Vec<&str> = of.iter().map(|t| t.text.as_str()).collect();
        Text::atom(format!("{name}({})", of.join(", ")))
    }

    fn within(&self, least: Binds) -> String {
        match self.binds < least {
            true => format!("({})", self.text),
            false => self.text.clone(),
        }
    }

    /// `self ^ p`.
    pub fn to(&self, p: &Text) -> Text {
        if self.text == MORE {
            return self.clone();
        }
        Text {
            text: format!("{}^{}", self.within(Binds::Atom), p.within(Binds::Atom)),
            binds: Binds::Power,
        }
    }

    /// The product of the first over that of the second.
    pub fn product(over: &[Text], under: &[Text]) -> Text {
        let join = |of: &[Text], least| {
            let of: Vec<String> = of.iter().map(|t| t.within(least)).collect();
            of.join("*")
        };
        let text = match (over, under) {
            ([], []) => return Text::number(1.0),
            ([one], []) => return one.clone(),
            (_, []) => join(over, Binds::Product),
            _ => {
                let top = match over {
                    [] => "1".into(),
                    _ => join(over, Binds::Product),
                };
                match under {
                    [one] => format!("{top}/{}", one.within(Binds::Power)),
                    _ => format!("{top}/({})", join(under, Binds::Product)),
                }
            }
        };
        Text {
            text,
            binds: Binds::Product,
        }
    }

    /// `constant + sum factor * text`.
    pub fn sum(terms: impl IntoIterator<Item = (f64, Text)>, constant: f64) -> Text {
        let mut pieces: Vec<(bool, String, Binds)> = Vec::new();
        for (a, t) in terms {
            match a.abs() {
                0.0 => {}
                1.0 => {
                    let least = if a < 0.0 { Binds::Product } else { Binds::Sum };
                    pieces.push((a < 0.0, t.within(least), t.binds));
                }
                size => {
                    let piece = format!("{}*{}", number(size), t.within(Binds::Product));
                    pieces.push((a < 0.0, piece, Binds::Product));
                }
            }
        }
        if constant != 0.0 || pieces.is_empty() {
            pieces.push((constant < 0.0, number(constant.abs()), Binds::Atom));
        }
        let mut text = String::new();
        for (k, (minus, piece, _)) in pieces.iter().enumerate() {
            text += match (k, minus) {
                (0, true) => "-",
                (0, false) => "",
                (_, true) => " - ",
                (_, false) => " + ",
            };
            text += piece;
        }
        let binds = match &pieces[..] {
            [(false, _, binds)] => *binds,
            _ => Binds::Sum,
        };
        // A sum inside of a sum reads the same without its brackets.
        let text = text.replace("+ -", "- ");
        Text { text, binds }
    }

    /// The formula, or its beginning if it is longer than `most` characters.
    pub fn cut(self, most: usize) -> Text {
        match self.text.chars().count() <= most {
            true => self,
            false => Text::atom(cut(&self.text, most)),
        }
    }
}

impl std::fmt::Display for Text {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

/// `text`, or its beginning if it has more than `most` characters.
pub fn cut(text: &str, most: usize) -> String {
    if text.chars().count() <= most {
        return text.into();
    }
    let keep = most.saturating_sub(MORE.len());
    text.chars().take(keep).chain(MORE.chars()).collect()
}

/// `text` with the characters that act on a terminal, or that hide what stands there, as
/// escapes. A name of a model can hold any: one with a line break would forge a line, and
/// one with an escape sequence would take over the terminal that shows it.
pub fn visible(text: &str) -> std::borrow::Cow<'_, str> {
    let acts = |c: char| {
        c.is_control()
            || matches!(c, '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}'
                | '\u{2060}'..='\u{2069}' | '\u{feff}')
    };
    if !text.contains(acts) {
        return text.into();
    }
    let mut out = String::new();
    for c in text.chars() {
        match acts(c) {
            true => out.extend(c.escape_debug()),
            false => out.push(c),
        }
    }
    out.into()
}

/// A number with at most six significant digits, short.
pub fn number(v: f64) -> String {
    digits(v, 6)
}

/// A number with at most `n` significant digits.
pub fn digits(v: f64, n: usize) -> String {
    if v == 0.0 {
        return "0".into();
    }
    if !v.is_finite() {
        return if v.is_nan() {
            "nan".into()
        } else if v > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    let round = format!("{v:.*e}", n.saturating_sub(1));
    let (mantissa, power) = round.split_once('e').expect("a power of ten");
    let power: i32 = power.parse().expect("a whole power");
    let trim = |s: &str| match s.contains('.') {
        true => s.trim_end_matches('0').trim_end_matches('.').to_owned(),
        false => s.to_owned(),
    };
    if (-4..n.max(6) as i32).contains(&power) {
        let places = (n as i32 - 1 - power).max(0) as usize;
        trim(&format!("{v:.places$}"))
    } else {
        format!("{}e{power}", trim(mantissa))
    }
}

/// The name of a function.
pub fn function(f: MathFunc) -> String {
    match f {
        MathFunc::Log => "log".into(),
        MathFunc::Custom(_) => "custom".into(),
        MathFunc::NormP(p) => format!("norm{p}"),
        MathFunc::SignedPower(_) => "signpow".into(),
        f => format!("{f:?}").to_lowercase(),
    }
}

/// `f(of)`.
pub(crate) fn univariate(f: Univariate, of: &Text) -> Text {
    let call = |name: &str| Text::call(name, std::slice::from_ref(of));
    match f {
        Univariate::Pow(-1.0) => Text::product(&[], std::slice::from_ref(of)),
        Univariate::Pow(p) => of.to(&Text::number(p)),
        Univariate::ScaledExp(c) => Text::sum([(c, call("exp"))], 0.0),
        Univariate::Custom(_) => call("custom"),
        Univariate::Elementary(e) => call(&format!("{e:?}").to_lowercase()),
        Univariate::SignedPower(f) => {
            Text::call("signpow", &[of.clone(), Text::number(f.exponent())])
        }
        f => call(&format!("{f:?}").to_lowercase()),
    }
}

/// Reads an expression, up to so many parts of it.
struct Reader<'a> {
    arena: &'a ExprArena,
    left: usize,
}

/// How deep a formula is followed.
const DEEPEST: usize = 60;

impl Reader<'_> {
    fn read(&mut self, id: ExprId, depth: usize) -> Text {
        if self.left == 0 || depth > DEEPEST {
            return Text::atom(MORE);
        }
        self.left -= 1;
        let deeper = depth + 1;
        match self.arena.get(id) {
            ExprNode::Constant(v) => Text::number(*v),
            ExprNode::ConstantArray(v, _) => match v[..] {
                [v] => Text::number(v),
                _ => Text::atom(format!("[{} numbers]", v.len())),
            },
            ExprNode::Variable { name, .. } => Text::atom(name.clone()),
            ExprNode::Parameter { name, .. } => Text::atom(name.clone()),
            ExprNode::BinaryOp {
                op: BinOp::Add | BinOp::Sub,
                ..
            }
            | ExprNode::UnaryOp { op: UnOp::Neg, .. }
            | ExprNode::SumOver { .. } => {
                let (mut terms, mut constant) = (Vec::new(), 0.0);
                self.add(id, 1.0, deeper, &mut terms, &mut constant);
                Text::sum(terms, constant)
            }
            ExprNode::BinaryOp {
                op: BinOp::Pow,
                left,
                right,
            } => {
                let base = self.read(*left, deeper);
                let p = self.read(*right, deeper);
                base.to(&p)
            }
            ExprNode::BinaryOp { .. } => {
                let (mut over, mut under, mut factor) = (Vec::new(), Vec::new(), 1.0);
                self.times(id, false, deeper, (&mut over, &mut under, &mut factor));
                match over.is_empty() && !under.is_empty() {
                    true => Text::product(&[Text::number(factor)], &under),
                    false => Text::sum([(factor, Text::product(&over, &under))], 0.0),
                }
            }
            ExprNode::UnaryOp {
                op: UnOp::Abs,
                operand,
            } => Text::call("abs", &[self.read(*operand, deeper)]),
            ExprNode::FunctionCall { func, args } => {
                let mut args: Vec<Text> = args.iter().map(|&a| self.read(a, deeper)).collect();
                if let MathFunc::SignedPower(f) = func {
                    args.push(Text::number(f.exponent()));
                }
                Text::call(&function(*func), &args)
            }
            ExprNode::Index { base, index } => {
                let base = self.read(*base, deeper).within(Binds::Atom);
                let index = match index {
                    IndexSpec::Scalar(i) => i.to_string(),
                    IndexSpec::Tuple(all) => {
                        let all: Vec<String> = all.iter().map(usize::to_string).collect();
                        all.join(",")
                    }
                    IndexSpec::Multi(_) | IndexSpec::Gather { .. } => MORE.into(),
                };
                Text::atom(format!("{base}[{index}]"))
            }
            ExprNode::MatMul { left, right } => {
                let left = self.read(*left, deeper).within(Binds::Power);
                let right = self.read(*right, deeper).within(Binds::Power);
                Text {
                    text: format!("{left} @ {right}"),
                    binds: Binds::Product,
                }
            }
            ExprNode::Sum { operand, .. } => Text::call("sum", &[self.read(*operand, deeper)]),
        }
    }

    /// The terms of `factor * id`.
    fn add(
        &mut self,
        id: ExprId,
        factor: f64,
        depth: usize,
        terms: &mut Vec<(f64, Text)>,
        constant: &mut f64,
    ) {
        // A long sum is a chain of additions.
        let mut open = vec![(id, factor)];
        while let Some((id, factor)) = open.pop() {
            match self.arena.get(id) {
                ExprNode::BinaryOp {
                    op: op @ (BinOp::Add | BinOp::Sub),
                    left,
                    right,
                } => {
                    let other = if *op == BinOp::Sub { -factor } else { factor };
                    open.extend([(*right, other), (*left, factor)]);
                }
                ExprNode::UnaryOp {
                    op: UnOp::Neg,
                    operand,
                } => open.push((*operand, -factor)),
                ExprNode::SumOver { terms } => {
                    open.extend(terms.iter().rev().map(|&t| (t, factor)));
                }
                ExprNode::Constant(v) => *constant += factor * v,
                ExprNode::BinaryOp {
                    op: BinOp::Mul | BinOp::Div,
                    ..
                } if self.left > 0 => {
                    let (mut over, mut under, mut own) = (Vec::new(), Vec::new(), 1.0);
                    self.times(id, false, depth, (&mut over, &mut under, &mut own));
                    match (&over[..], &under[..]) {
                        ([], []) => *constant += factor * own,
                        ([], _) => {
                            let size = Text::number((factor * own).abs());
                            let sign = (factor * own).signum();
                            terms.push((sign, Text::product(&[size], &under)));
                        }
                        _ => terms.push((factor * own, Text::product(&over, &under))),
                    }
                }
                _ => {
                    let text = self.read(id, depth);
                    let rest = text.text == MORE;
                    terms.push((if rest { 1.0 } else { factor }, text));
                    if rest {
                        return;
                    }
                }
            }
        }
    }

    /// The factors of `id`, or of `1 / id`.
    fn times(
        &mut self,
        id: ExprId,
        below: bool,
        depth: usize,
        (over, under, factor): (&mut Vec<Text>, &mut Vec<Text>, &mut f64),
    ) {
        let mut open = vec![(id, below)];
        while let Some((id, below)) = open.pop() {
            match self.arena.get(id) {
                ExprNode::BinaryOp {
                    op: op @ (BinOp::Mul | BinOp::Div),
                    left,
                    right,
                } => open.extend([(*right, below != (*op == BinOp::Div)), (*left, below)]),
                ExprNode::UnaryOp {
                    op: UnOp::Neg,
                    operand,
                } => {
                    *factor = -*factor;
                    open.push((*operand, below));
                }
                ExprNode::Constant(v) if !below => *factor *= v,
                _ => {
                    let text = self.read(id, depth);
                    let rest = text.text == MORE;
                    if below { &mut *under } else { &mut *over }.push(text);
                    if rest {
                        return;
                    }
                }
            }
        }
    }
}

/// An expression with at most about `parts` names and numbers.
pub fn expression(arena: &ExprArena, id: ExprId, parts: usize) -> Text {
    Reader { arena, left: parts }.read(id, 0)
}

/// `body <= side`.
pub fn constraint(model: &ModelRepr, row: &ConstraintRepr, parts: usize) -> String {
    let sense = match row.sense {
        ConstraintSense::Le => "<=",
        ConstraintSense::Eq => "=",
        ConstraintSense::Ge => ">=",
    };
    let body = expression(&model.arena, row.body, parts);
    format!("{body} {sense} {}", number(row.rhs))
}

/// `minimize ...`.
pub fn objective(model: &ModelRepr, parts: usize) -> String {
    let sense = match model.objective_sense {
        ObjectiveSense::Minimize => "minimize",
        ObjectiveSense::Maximize => "maximize",
    };
    let body = expression(&model.arena, model.objective, parts);
    format!("{sense} {body}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_short() {
        let cases = [
            (0.0, "0"),
            (-0.0, "0"),
            (1.0, "1"),
            (-2.5, "-2.5"),
            (100.0, "100"),
            (123456.0, "123456"),
            (1234567.0, "1.23457e6"),
            (0.1 + 0.2, "0.3"),
            (1e-9, "1e-9"),
            (4.1e-5, "4.1e-5"),
            (0.00041, "0.00041"),
            (999999.6, "1e6"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
            (f64::NAN, "nan"),
        ];
        for (v, text) in cases {
            assert_eq!(number(v), text);
        }
        assert_eq!(digits(1.0 / 3.0, 3), "0.333");
    }

    #[test]
    fn brackets_only_where_needed() {
        let (x, y) = (Text::atom("x"), Text::atom("y"));
        let sum = Text::sum([(1.0, x.clone()), (-2.0, y.clone())], 3.0);
        assert_eq!(sum.to_string(), "x - 2*y + 3");
        assert_eq!(sum.to(&Text::number(2.0)).to_string(), "(x - 2*y + 3)^2");
        assert_eq!(x.to(&Text::number(-1.5)).to_string(), "x^(-1.5)");
        let product = Text::product(&[sum.clone(), y.clone()], &[]);
        assert_eq!(product.to_string(), "(x - 2*y + 3)*y");
        let over = Text::product(std::slice::from_ref(&x), &[product.clone()]);
        assert_eq!(over.to_string(), "x/((x - 2*y + 3)*y)");
        let two = Text::product(&[], &[x.clone(), y.clone()]);
        assert_eq!(two.to_string(), "1/(x*y)");
        assert_eq!(Text::sum([(-1.0, sum)], 0.0).to_string(), "-(x - 2*y + 3)");
        assert_eq!(
            Text::sum([(-4.0, product)], -1.0).to_string(),
            "-4*(x - 2*y + 3)*y - 1"
        );
        assert_eq!(Text::sum([], 0.0).to_string(), "0");
        assert_eq!(
            univariate(Univariate::ScaledExp(-2.0), &x).to_string(),
            "-2*exp(x)"
        );
        assert_eq!(univariate(Univariate::Log, &y).to_string(), "log(y)");
        assert_eq!(cut("abcdefgh", 6), "abc...");
    }

    #[test]
    fn a_model_reads_as_it_was_written() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/tests/data/minlplib_nl"
        );
        let read = |name: &str| crate::nl_parser::parse_nl_file(&format!("{dir}/{name}.nl"));
        let written = |name: &str| {
            let m = read(name).unwrap();
            let rows = m.constraints.iter().map(|row| constraint(&m, row, 100));
            [vec![objective(&m, 100)], rows.collect()].concat()
        };
        let ex8_5_3 = [
            "minimize log(x0)*x0 + log(x1)*x1 - log(x2 - x4) + x2 - log(x4/x2 + 1)*x3/x4 \
             + 5.04643*x0 + 0.366877*x1 - 1",
            "x2^3 - x2^2 + (-x4^2 - x4 + x3)*x2 - x3*x4 = 0",
            "-1.04633*x0*x0 - 0.579822*x0*x1 - 0.579822*x1*x0 - 0.379615*x1*x1 + x3 = 0",
            "-0.0771517*x0 - 0.0765784*x1 + x4 = 0",
            "x0 + x1 = 1",
        ];
        assert_eq!(written("ex8_5_3"), ex8_5_3);
        let nvs01 = [
            "minimize 0.0471239*sqrt(x0^2 + 900)*x1",
            "420.169*sqrt(x0^2 + 900) - x2*x0*x1 = 0",
            "(18505.5*x1^2 + 2960.88)/(x0^2 + 7200) - x2 >= 0",
            "-x2 >= -100",
        ];
        assert_eq!(written("nvs01"), nvs01);
        assert_eq!(written("st_e11")[0], "minimize 35*x0^0.6 + 35*x2^0.6");
    }
}
