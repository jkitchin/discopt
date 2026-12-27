//! The terminal of a person: a colored transcript, and a line editor with history and
//! completion where the terminal allows one.

use super::front::{Command, Front, Screen};
use super::paint::{Depth, Line, Tone};
use super::session::Reply;
use discopt_core::text::visible;
use serde_json::Value;
use std::io::{IsTerminal, Write};

const PROMPT: &str = "discopt-dbg> ";

/// The debugger's name, three rows high.
const LOGO: [&str; 3] = [
    "█▀▄ █ █▀▀ █▀▀ █▀█ █▀█ ▀█▀",
    "█ █ █ ▀▀█ █   █ █ █▀▀  █ ",
    "▀▀  ▀ ▀▀▀ ▀▀▀ ▀▀▀ ▀    ▀ ",
];

/// What a person needs first.
const CRIB: [(&str, &str); 6] = [
    ("step", "to the next node; Enter does it again"),
    ("continue", "to a breakpoint or the end"),
    ("print node", "or point, terms, objective, box, time ..."),
    ("diagnose", "what holds the solve back"),
    ("viz tree", "or progress, terms, branching, open ..."),
    ("help", "all commands; Tab completes"),
];

/// See the module.
pub(crate) struct Terminal {
    depth: Depth,
    /// Whether lines are read from a person, or only those of a script are shown.
    reads: bool,
    /// Whether they can be edited.
    edits: bool,
    history: Vec<String>,
    /// Where the person is, if not at this process's own terminal.
    screen: Option<Box<dyn Screen>>,
}

impl Terminal {
    pub(crate) fn new(depth: Depth, reads: bool) -> Terminal {
        let edits = reads && std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
        Terminal {
            depth,
            reads,
            edits,
            history: Vec::new(),
            screen: None,
        }
    }

    /// Someone at `screen`.
    pub(crate) fn on(screen: Box<dyn Screen>, depth: Depth) -> Terminal {
        Terminal {
            depth,
            reads: true,
            edits: false,
            history: Vec::new(),
            screen: Some(screen),
        }
    }

    fn show(&mut self, line: &Line) {
        let text = line.painted(self.depth);
        match &mut self.screen {
            Some(screen) => screen.show(&text),
            None => {
                // A closed pipe is found by the next read.
                let _ = writeln!(std::io::stdout().lock(), "{text}");
            }
        }
    }

    fn all(&mut self, lines: &[Line]) {
        lines.iter().for_each(|l| self.show(l));
        if self.screen.is_none() {
            let _ = std::io::stdout().flush();
        }
    }

    fn prompt(&self) -> String {
        Line::new().put(Tone::Title, PROMPT).painted(self.depth)
    }
}

impl Front for Terminal {
    fn hello(&mut self, hello: &Value) {
        if !self.reads {
            return;
        }
        let text = |v: &Value| v.as_str().unwrap_or_default().to_string();
        self.show(&Line::new());
        if self.depth != Depth::None {
            for row in LOGO {
                let n = row.chars().count() as f64;
                let row = row
                    .chars()
                    .enumerate()
                    .fold(Line::from("  "), |line, (k, c)| {
                        line.put(Tone::Logo(k as f64 / n), c.to_string())
                    });
                self.show(&row);
            }
            self.show(&Line::new());
        }
        let line = Line::from("  ").put(Tone::Title, "discopt-dbg");
        let line = line.dim(", the debugger of discopt-solver ");
        self.show(&line.dim(text(&hello["version"])));
        for (key, what) in CRIB {
            let line = Line::from("  ").put(Tone::Key, format!("{key:14}"));
            self.show(&line.dim(what));
        }
        if hello["steering"]["allowed"] == true {
            let line = Line::from("  ").put(Tone::Key, format!("{:14}", "inject, hint"));
            let what = "steer the search; that can cost time and the proof (help inject)";
            self.show(&line.put(Tone::Warn, what));
        }
    }

    fn paused(&mut self, _: &Value, lines: &[Line]) {
        self.all(lines);
    }

    fn read(&mut self, complete: &dyn Fn(&str) -> Vec<String>) -> Option<Command> {
        if !self.reads {
            return None;
        }
        let line = if let Some(screen) = &mut self.screen {
            // Its own way of asking may not know colors.
            screen.ask(PROMPT)
        } else if self.edits {
            edit(&self.prompt(), &self.history, complete)
        } else {
            print!("{}", self.prompt());
            let _ = std::io::stdout().flush();
            let line = super::front::next_line(&mut std::io::stdin().lock());
            // The transcript of a script has the commands in it too.
            let shown = line.as_deref().unwrap_or_default().trim_end();
            println!("{}", visible(shown));
            line
        };
        let line = line?.trim().to_string();
        if !line.is_empty() {
            if self.history.last() != Some(&line) {
                self.history.push(line.clone());
            }
            return Some(Command::own(line));
        }
        // Enter alone: once more, for what goes on by a step.
        let last = self.history.last().filter(|l| {
            let word = l.split_whitespace().next().unwrap_or_default();
            ["step", "s", "n", "stepi", "si"].contains(&word)
        });
        Some(Command::own(last.cloned().unwrap_or_default()))
    }

    fn answer(&mut self, _: &Command, reply: &Reply) {
        self.all(&reply.lines);
    }

    fn tell(&mut self, event: &Value) {
        if event["event"] != "progress" {
            return;
        }
        let show = |k: &str| match event[k].as_f64() {
            Some(v) => super::num(v),
            None => "none".into(),
        };
        let part = event["part"].as_str().unwrap_or_default();
        self.show(&Line::new().dim(format!(
            "   {:.1} s  nodes {}  open {}  bound {}  best {}  {part}",
            event["elapsed"].as_f64().unwrap_or(0.0),
            event["nodes"],
            event["open_nodes"],
            show("bound"),
            show("incumbent"),
        )));
    }

    fn echo(&mut self, command: &Command) {
        let line = Line::new().put(Tone::Title, PROMPT);
        self.show(&line.put(Tone::Key, &command.text));
    }

    fn meanwhile(&mut self) -> Option<Command> {
        None
    }

    fn draws(&self) -> bool {
        true
    }
}

/// A line being typed.
#[cfg(any(unix, test))]
#[derive(Debug, Default, PartialEq)]
struct Typed {
    text: Vec<char>,
    at: usize,
}

/// A key.
#[cfg(any(unix, test))]
#[derive(Clone, Copy, Debug, PartialEq)]
enum Key {
    Char(char),
    Enter,
    Tab,
    Back,
    Delete,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    WordLeft,
    WordRight,
    /// Delete to the start, to the end, or the word before.
    CutStart,
    CutEnd,
    CutWord,
    Clear,
    Cancel,
    Quit,
    Unknown,
}

/// The key that begins with `first`, read on from `next`.
#[cfg(any(unix, test))]
fn key(first: u8, mut next: impl FnMut() -> Option<u8>) -> Key {
    match first {
        b'\r' | b'\n' => Key::Enter,
        b'\t' => Key::Tab,
        8 | 127 => Key::Back,
        1 => Key::Home,
        2 => Key::Left,
        3 => Key::Cancel,
        4 => Key::Quit,
        5 => Key::End,
        6 => Key::Right,
        11 => Key::CutEnd,
        12 => Key::Clear,
        14 => Key::Down,
        16 => Key::Up,
        21 => Key::CutStart,
        23 => Key::CutWord,
        27 => match next() {
            Some(b'[' | b'O') => {
                let mut code = Vec::new();
                while let Some(b) = next() {
                    code.push(b);
                    if (0x40..0x7f).contains(&b) {
                        break;
                    }
                }
                match &code[..] {
                    b"A" => Key::Up,
                    b"B" => Key::Down,
                    b"C" => Key::Right,
                    b"D" => Key::Left,
                    b"H" | b"1~" | b"7~" => Key::Home,
                    b"F" | b"4~" | b"8~" => Key::End,
                    b"3~" => Key::Delete,
                    b"1;5C" | b"1;3C" => Key::WordRight,
                    b"1;5D" | b"1;3D" => Key::WordLeft,
                    _ => Key::Unknown,
                }
            }
            Some(b'b') => Key::WordLeft,
            Some(b'f') => Key::WordRight,
            _ => Key::Unknown,
        },
        b if b < 32 => Key::Unknown,
        b if b < 128 => Key::Char(char::from(b)),
        b => {
            let n = b.leading_ones().clamp(1, 4) as usize;
            let rest = std::iter::from_fn(next).take(n - 1);
            let all: Vec<u8> = std::iter::once(b).chain(rest).collect();
            let c = std::str::from_utf8(&all)
                .ok()
                .and_then(|s| s.chars().next());
            c.map_or(Key::Unknown, Key::Char)
        }
    }
}

#[cfg(any(unix, test))]
impl Typed {
    fn of(text: &str) -> Typed {
        let text: Vec<char> = text.chars().collect();
        Typed {
            at: text.len(),
            text,
        }
    }

    fn insert(&mut self, text: &str) {
        for c in text.chars() {
            self.text.insert(self.at, c);
            self.at += 1;
        }
    }

    fn before(&self) -> String {
        self.text[..self.at].iter().collect()
    }

    /// The start of the word before, and the end of the one behind.
    fn words(&self) -> (usize, usize) {
        let space = |&k: &usize| self.text[k].is_whitespace();
        let mut left = self.at;
        left -= (0..left).rev().take_while(space).count();
        left -= (0..left).rev().take_while(|k| !space(k)).count();
        let mut right = self.at;
        right += (right..self.text.len()).take_while(space).count();
        right += (right..self.text.len()).take_while(|k| !space(k)).count();
        (left, right)
    }

    fn take(&mut self, key: Key) {
        let end = self.text.len();
        match key {
            Key::Char(c) => self.insert(c.encode_utf8(&mut [0; 4])),
            Key::Back if self.at > 0 => {
                self.at -= 1;
                self.text.remove(self.at);
            }
            Key::Delete if self.at < end => {
                self.text.remove(self.at);
            }
            Key::Left => self.at = self.at.saturating_sub(1),
            Key::Right => self.at = (self.at + 1).min(end),
            Key::Home => self.at = 0,
            Key::End => self.at = end,
            Key::WordLeft => self.at = self.words().0,
            Key::WordRight => self.at = self.words().1,
            Key::CutStart => {
                self.text.drain(..self.at);
                self.at = 0;
            }
            Key::CutEnd => self.text.truncate(self.at),
            Key::CutWord => {
                let left = self.words().0;
                self.text.drain(left..self.at);
                self.at = left;
            }
            _ => {}
        }
    }

    /// Complete the word before the cursor as far as all of `all` agree; whether there is a
    /// choice left to show.
    fn complete(&mut self, all: &[String]) -> bool {
        let Some(first) = all.first() else {
            return false;
        };
        let word = self.before();
        let word = word.rsplit(' ').next().unwrap_or_default();
        let same = |a: &str, b: &str| -> usize {
            let equal = a.chars().zip(b.chars()).take_while(|(x, y)| x == y);
            equal.map(|(c, _)| c.len_utf8()).sum()
        };
        let common = all.iter().fold(first.len(), |n, w| n.min(same(first, w)));
        let more = first[..common].get(word.len()..).unwrap_or_default();
        let more = more.to_string();
        self.insert(&more);
        if all.len() == 1 && !first.ends_with('=') {
            self.insert(" ");
        }
        all.len() > 1 && more.is_empty()
    }
}

#[cfg(unix)]
mod raw {
    /// Standard input without lines and echo, while it lives.
    pub(super) struct Raw(libc::termios);

    impl Raw {
        pub(super) fn new() -> Option<Raw> {
            // SAFETY: both calls get a valid pointer, and `before` is used once it is filled.
            unsafe {
                let mut before = std::mem::MaybeUninit::uninit();
                if libc::tcgetattr(0, before.as_mut_ptr()) != 0 {
                    return None;
                }
                let before = before.assume_init();
                let mut raw = before;
                raw.c_lflag &= !(libc::ECHO | libc::ICANON | libc::ISIG | libc::IEXTEN);
                raw.c_iflag &= !(libc::IXON | libc::ICRNL);
                raw.c_cc[libc::VMIN] = 1;
                raw.c_cc[libc::VTIME] = 0;
                (libc::tcsetattr(0, libc::TCSADRAIN, &raw) == 0).then_some(Raw(before))
            }
        }
    }

    impl Drop for Raw {
        fn drop(&mut self) {
            // SAFETY: the settings are those the terminal had.
            unsafe { libc::tcsetattr(0, libc::TCSADRAIN, &self.0) };
        }
    }

    /// The columns of the terminal.
    pub(super) fn width() -> usize {
        // SAFETY: the call fills `size` or fails.
        let columns = unsafe {
            let mut size: libc::winsize = std::mem::zeroed();
            match libc::ioctl(1, libc::TIOCGWINSZ, &mut size) {
                0 => usize::from(size.ws_col),
                _ => 0,
            }
        };
        if columns < 20 {
            80
        } else {
            columns
        }
    }

    pub(super) fn byte() -> Option<u8> {
        let mut b = [0u8];
        loop {
            // SAFETY: one byte is read into a buffer of one.
            let n = unsafe { libc::read(0, b.as_mut_ptr().cast(), 1) };
            match n {
                1 => return Some(b[0]),
                0 => return None,
                _ if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted => {}
                _ => return None,
            }
        }
    }
}

/// `c` in one place of the screen. Completion can put a name of the model into the line that
/// holds more than text.
#[cfg(any(unix, test))]
fn shown(c: char) -> char {
    match visible(c.encode_utf8(&mut [0; 4])) {
        std::borrow::Cow::Borrowed(_) => c,
        std::borrow::Cow::Owned(_) => '·',
    }
}

/// Read a line; `None` at the end of the input or for Ctrl-D.
#[cfg(unix)]
fn edit(
    prompt: &str,
    history: &[String],
    complete: &dyn Fn(&str) -> Vec<String>,
) -> Option<String> {
    let Some(raw) = raw::Raw::new() else {
        print!("{prompt}");
        let _ = std::io::stdout().flush();
        return super::front::next_line(&mut std::io::stdin().lock());
    };
    let mut typed = Typed::default();
    // The place in the history, and the line that was being typed.
    let (mut place, mut own) = (history.len(), String::new());
    let show = |typed: &Typed| {
        let room = raw::width().saturating_sub(PROMPT.len() + 1).max(10);
        // A long line moves under the cursor.
        let from = (typed.at + 1).saturating_sub(room);
        let seen = typed.text[from..].iter().take(room).copied().map(shown);
        let seen: String = seen.collect();
        let column = PROMPT.len() + typed.at - from;
        print!("\r{prompt}{seen}\x1b[K\r\x1b[{column}C");
        let _ = std::io::stdout().flush();
    };
    loop {
        show(&typed);
        match key(raw::byte()?, raw::byte) {
            Key::Enter => {
                typed.at = typed.text.len();
                show(&typed);
                println!("\r");
                drop(raw);
                return Some(typed.text.iter().collect());
            }
            Key::Quit if typed.text.is_empty() => {
                println!("\r");
                return None;
            }
            Key::Quit => typed.take(Key::Delete),
            Key::Cancel => {
                println!("^C\r");
                typed = Typed::default();
                place = history.len();
            }
            Key::Clear => print!("\x1b[2J\x1b[H"),
            Key::Tab => {
                let all = complete(&typed.before());
                if typed.complete(&all) {
                    println!("\r");
                    let all: Vec<_> = all.iter().map(|w| visible(w)).collect();
                    let wide = all.iter().map(|w| w.chars().count()).max().unwrap_or(1) + 2;
                    let columns = (raw::width() / wide).max(1);
                    for row in all.chunks(columns) {
                        let row: String = row.iter().map(|w| format!("{w:wide$}")).collect();
                        println!("{}\r", row.trim_end());
                    }
                }
            }
            up @ (Key::Up | Key::Down) => {
                if place == history.len() {
                    own = typed.text.iter().collect();
                }
                place = match up {
                    Key::Up => place.saturating_sub(1),
                    _ => (place + 1).min(history.len()),
                };
                typed = Typed::of(history.get(place).unwrap_or(&own));
            }
            other => typed.take(other),
        }
    }
}

#[cfg(not(unix))]
fn edit(prompt: &str, _: &[String], _: &dyn Fn(&str) -> Vec<String>) -> Option<String> {
    print!("{prompt}");
    let _ = std::io::stdout().flush();
    super::front::next_line(&mut std::io::stdin().lock())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(keys: &str) -> Typed {
        let mut bytes = keys.bytes();
        let mut out = Typed::default();
        while let Some(b) = bytes.next() {
            out.take(key(b, || bytes.next()));
        }
        out
    }

    #[test]
    fn a_line_is_edited_as_in_a_shell() {
        let text = |keys| typed(keys).text.iter().collect::<String>();
        assert_eq!(text("print gap"), "print gap");
        assert_eq!(text("prnt\x1b[D\x1b[Di"), "print");
        assert_eq!(text("xstep\x01\x1b[3~"), "step");
        assert_eq!(text("print node\x17box"), "print box");
        assert_eq!(text("abc def\x1bb\x15"), "def");
        assert_eq!(text("abc def\x01\x1b[1;5C\x0b"), "abc");
        assert_eq!(text("é\x7f€x"), "€x");
        assert_eq!(typed("abc\x1b[Hx").at, 1);
    }

    #[test]
    fn tab_completes_what_is_common() {
        let all = |w: &[&str]| w.iter().map(|w| w.to_string()).collect::<Vec<_>>();
        let mut line = Typed::of("print no");
        assert!(!line.complete(&all(&["node", "nodes"])));
        assert_eq!(line.before(), "print node");
        assert!(line.complete(&all(&["node", "nodes"])));
        let mut line = Typed::of("dia");
        assert!(!line.complete(&all(&["diagnose"])));
        assert_eq!(line.before(), "diagnose ");
        assert!(!line.complete(&[]));
    }

    #[test]
    fn a_completed_name_is_shown_and_does_not_act() {
        let seen: String = "x\x1b[2J é".chars().map(shown).collect();
        assert_eq!(seen, "x·[2J é");
    }
}
