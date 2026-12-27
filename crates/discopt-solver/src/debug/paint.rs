//! Color for a terminal that wants it. Every color says something: a [`Tone`] is a meaning,
//! and only this file knows what it looks like.
//!
//! Output that goes to a file or a pipe has none, nor does one with `NO_COLOR` set
//! (<https://no-color.org>); `CLICOLOR_FORCE` turns it on everywhere.

use std::fmt::Write as _;

/// What a piece of text is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tone {
    /// Text.
    Plain,
    /// A label, or what did not change.
    Dim,
    /// The title of something.
    Title,
    /// What to type.
    Key,
    /// A name of the model: a variable, a constraint, a term.
    Name,
    /// Done, or as it should be.
    Good,
    /// A new best point.
    Best,
    /// Worth a look.
    Warn,
    /// Wrong, or missing.
    Bad,
    /// A relative gap: from closed to wide open.
    Gap(f64),
    /// A share between 0 and 1: from nothing to much.
    Heat(f64),
    /// The name of the debugger, from its left end at 0 to its right end at 1.
    Logo(f64),
}

/// How many colors a terminal has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Depth {
    /// None are to be used.
    None,
    /// The 256 of xterm.
    Indexed,
    /// All.
    True,
}

/// What the user asked for on the command line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Choice {
    /// As the terminal and the environment say.
    #[default]
    Auto,
    /// Color wherever it goes.
    Always,
    /// None.
    Never,
}

impl Depth {
    /// For output that goes to a terminal or not.
    pub fn of(choice: Choice, terminal: bool) -> Depth {
        // Read by name, so that the audit of the environment variables finds them.
        let vars = [
            ("NO_COLOR", std::env::var("NO_COLOR").ok()),
            ("CLICOLOR_FORCE", std::env::var("CLICOLOR_FORCE").ok()),
            ("TERM", std::env::var("TERM").ok()),
            ("COLORTERM", std::env::var("COLORTERM").ok()),
        ];
        Depth::by(choice, terminal, |name| {
            vars.iter().find(|v| v.0 == name).and_then(|v| v.1.clone())
        })
    }

    fn by(choice: Choice, terminal: bool, env: impl Fn(&str) -> Option<String>) -> Depth {
        let set = |name| env(name).filter(|v| !v.is_empty());
        let on = match choice {
            Choice::Always => true,
            Choice::Never => false,
            Choice::Auto if set("NO_COLOR").is_some() => false,
            Choice::Auto if set("CLICOLOR_FORCE").is_some_and(|v| v != "0") => true,
            Choice::Auto => terminal && set("TERM").is_none_or(|t| t != "dumb"),
        };
        let all = |v: &String| v == "truecolor" || v == "24bit";
        match (on, set("COLORTERM").as_ref().is_some_and(all)) {
            (false, _) => Depth::None,
            (true, true) => Depth::True,
            (true, false) => Depth::Indexed,
        }
    }
}

type Rgb = [u8; 3];
// Middle tones, to be read on a dark ground and on a light one.
const DIM: Rgb = [122, 128, 138];
const TITLE: Rgb = [232, 160, 32];
const KEY: Rgb = [228, 118, 40];
const NAME: Rgb = [64, 156, 214];
const GOOD: Rgb = [70, 168, 98];
const WARN: Rgb = [214, 158, 38];
const BAD: Rgb = [220, 80, 70];

fn between(a: Rgb, b: Rgb, t: f64) -> Rgb {
    std::array::from_fn(|k| (f64::from(a[k]) * (1.0 - t) + f64::from(b[k]) * t).round() as u8)
}

/// Green at 0, amber halfway, red at 1.
fn ramp(t: f64) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    match t < 0.5 {
        true => between(GOOD, WARN, 2.0 * t),
        false => between(WARN, BAD, 2.0 * t - 1.0),
    }
}

impl Tone {
    /// Its color, and whether it is bold.
    fn look(self) -> (Option<Rgb>, bool) {
        match self {
            Tone::Plain => (None, false),
            Tone::Dim => (Some(DIM), false),
            Tone::Title => (Some(TITLE), true),
            Tone::Key => (Some(KEY), true),
            Tone::Name => (Some(NAME), false),
            Tone::Good => (Some(GOOD), false),
            Tone::Best => (Some(GOOD), true),
            Tone::Warn => (Some(WARN), false),
            Tone::Bad => (Some(BAD), true),
            // By its order of magnitude: 0.01% is closed, 100% open.
            Tone::Gap(g) if g.is_nan() => (Some(BAD), false),
            Tone::Gap(g) => (Some(ramp(1.0 + g.abs().max(1e-9).log10() / 4.0)), false),
            Tone::Logo(t) => (Some(between(NAME, TITLE, t.clamp(0.0, 1.0))), true),
            Tone::Heat(h) => (Some(between(DIM, BAD, h.clamp(0.0, 1.0))), false),
        }
    }

    fn open(self, depth: Depth) -> String {
        let (color, bold) = self.look();
        let mut out = String::new();
        if bold {
            out += "\x1b[1m";
        }
        let written = match (color, depth) {
            (_, Depth::None) => return String::new(),
            (None, _) => Ok(()),
            (Some([r, g, b]), Depth::True) => write!(out, "\x1b[38;2;{r};{g};{b}m"),
            (Some(c), Depth::Indexed) => write!(out, "\x1b[38;5;{}m", indexed(c)),
        };
        written.expect("a String takes all");
        out
    }
}

/// The nearest color of the 6x6x6 cube of xterm or of its greys.
fn indexed(c: Rgb) -> u8 {
    let level = |v: u8| match v {
        0..=47 => 0,
        48..=114 => 1,
        v => (v - 35) / 40,
    };
    let value = |l: u8| if l == 0 { 0 } else { 55 + 40 * l };
    let far = |a: Rgb| -> i32 {
        let square = |(a, b): (u8, u8)| (i32::from(a) - i32::from(b)).pow(2);
        a.into_iter().zip(c).map(square).sum()
    };
    let cube = c.map(level);
    let mean = (c.iter().map(|&v| u32::from(v)).sum::<u32>() / 3) as u8;
    let grey = (mean.saturating_sub(3) / 10).min(23);
    match far([8 + 10 * grey; 3]) < far(cube.map(value)) {
        true => 232 + grey,
        false => 16 + 36 * cube[0] + 6 * cube[1] + cube[2],
    }
}

/// A line of pieces that each have a [`Tone`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Line(Vec<(Tone, String)>);

impl Line {
    /// An empty one.
    pub fn new() -> Line {
        Line::default()
    }

    /// With `text` behind it, [`visible`](discopt_core::text::visible) in all it holds.
    pub fn put(mut self, tone: Tone, text: impl Into<String>) -> Line {
        let text = text.into();
        let text = discopt_core::text::visible(&text);
        match self.0.last_mut() {
            Some((last, own)) if *last == tone => *own += &text,
            _ => self.0.push((tone, text.into_owned())),
        }
        self
    }

    /// With plain `text` behind it.
    pub fn text(self, text: impl Into<String>) -> Line {
        self.put(Tone::Plain, text)
    }

    /// With a label behind it.
    pub fn dim(self, text: impl Into<String>) -> Line {
        self.put(Tone::Dim, text)
    }

    /// With a name of the model behind it.
    pub fn name(self, text: impl Into<String>) -> Line {
        self.put(Tone::Name, text)
    }

    /// With the pieces of `other` behind it.
    pub fn and(mut self, other: Line) -> Line {
        for (tone, text) in other.0 {
            self = self.put(tone, text);
        }
        self
    }

    /// Its characters.
    pub fn width(&self) -> usize {
        self.0.iter().map(|p| p.1.chars().count()).sum()
    }

    /// Without color.
    pub fn plain(&self) -> String {
        self.0.iter().map(|p| p.1.as_str()).collect()
    }

    /// For a terminal with these colors.
    pub fn painted(&self, depth: Depth) -> String {
        let piece = |(tone, text): &(Tone, String)| match tone.open(depth) {
            open if open.is_empty() || text.trim().is_empty() => text.clone(),
            open => format!("{open}{text}\x1b[0m"),
        };
        self.0.iter().map(piece).collect()
    }
}

impl From<&str> for Line {
    fn from(text: &str) -> Line {
        Line::new().text(text)
    }
}

impl From<String> for Line {
    fn from(text: String) -> Line {
        Line::new().text(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_is_for_a_terminal_that_wants_it() {
        let of = |choice, terminal, vars: &[(&str, &str)]| {
            Depth::by(choice, terminal, |name| {
                vars.iter().find(|v| v.0 == name).map(|v| v.1.into())
            })
        };
        let all = [("COLORTERM", "truecolor")];
        assert_eq!(of(Choice::Auto, true, &all), Depth::True);
        assert_eq!(of(Choice::Auto, true, &[]), Depth::Indexed);
        assert_eq!(of(Choice::Auto, false, &all), Depth::None);
        assert_eq!(of(Choice::Auto, true, &[("TERM", "dumb")]), Depth::None);
        assert_eq!(of(Choice::Auto, true, &[("NO_COLOR", "1")]), Depth::None);
        assert_eq!(of(Choice::Auto, true, &[("NO_COLOR", "")]), Depth::Indexed);
        assert_eq!(
            of(Choice::Auto, false, &[("CLICOLOR_FORCE", "1")]),
            Depth::Indexed
        );
        assert_eq!(
            of(Choice::Always, false, &[("NO_COLOR", "1")]),
            Depth::Indexed
        );
        assert_eq!(of(Choice::Never, true, &all), Depth::None);
    }

    #[test]
    fn a_line_reads_the_same_with_and_without_color() {
        let line = (Line::new().dim("bound ").text("1.5"))
            .text(" ")
            .put(Tone::Gap(0.5), "50%");
        assert_eq!(line.plain(), "bound 1.5 50%");
        assert_eq!(line.painted(Depth::None), line.plain());
        assert_eq!(line.width(), 13);
        let seen = line.painted(Depth::True);
        assert!(
            seen.contains("\x1b[38;2;122;128;138mbound \x1b[0m1.5 "),
            "{seen:?}"
        );
        assert!(line.painted(Depth::Indexed).contains("\x1b[38;5;"));
    }

    /// The names of a model are data: none can clear the screen, set its title or write a
    /// line of its own.
    #[test]
    fn a_name_cannot_act_on_the_terminal() {
        let name = "x\x1b[2J\x1b]0;mine\x07\n\u{9b}31m\u{202e}é 1";
        let line = Line::from("  ").name(name);
        let want = "  x\\u{1b}[2J\\u{1b}]0;mine\\u{7}\\n\\u{9b}31m\\u{202e}é 1";
        assert_eq!(line.plain(), want);
        let seen = line.painted(Depth::True);
        assert_eq!(
            seen.matches('\x1b').count(),
            2,
            "its own color, and the end of it"
        );
    }

    #[test]
    fn a_gap_goes_from_green_to_red() {
        let color = |g| Tone::Gap(g).look().0.unwrap();
        assert_eq!(color(1e-5), GOOD);
        assert_eq!(color(1e-2), WARN);
        assert_eq!(color(1.0), BAD);
        assert_eq!(color(f64::INFINITY), BAD);
        assert_eq!(color(f64::NAN), BAD);
        // A middle grey stays grey, a red red.
        assert_eq!(indexed([128, 128, 128]), 244);
        assert_eq!(indexed([255, 0, 0]), 196);
    }
}
